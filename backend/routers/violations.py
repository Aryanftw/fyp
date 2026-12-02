"""Violation + ingest endpoints (ROADMAP 3.2 + D24 live publish + D25 fuzzy/notify)."""
import datetime as dt
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from .. import cache
from ..auth import require
from ..database import get_db
from ..models import Violation
from ..schemas import VerifyIn, ViolationIn, ViolationOut
from .. import live as livehub
from ..notify import notify
from ..pdfutil import fuzzy_match

r = APIRouter(prefix="/api", tags=["violations"])
PLATE_RE = r"^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$"
import re as _re


def _plate_status(plate: str) -> str:
    try:
        from utils.ocr_utils import validate_plate
        return validate_plate(plate or "")
    except Exception:
        return "confirmed" if _re.match(PLATE_RE, (plate or "").replace(" ", "")) else "unreadable"


@r.post("/ingest/frame", response_model=ViolationOut, dependencies=[Depends(require("officer"))])
def ingest(body: ViolationIn, db: Session = Depends(get_db)):
    """Pipeline (detect.py) posts one row per confirmed violation (3.1 K-of-N
    should call this once per track_id, not once per frame)."""
    v = Violation(**body.model_dump(), plate_status=_plate_status(body.plate_text))
    db.add(v)
    db.commit()
    db.refresh(v)
    cache.invalidate_prefix("viol:")  # new row → drop cached searches (no-op if Redis off)
    cache.invalidate_prefix("analytics:")
    try:
        from ..models import Watchlist
        hit = db.query(Watchlist).filter(Watchlist.plate_text == (v.plate_text or "").upper().replace(" ", "")).first()
        if hit:
            notify(f"STOLEN/WATCHLIST hit: {v.plate_text} cam {v.camera_id} viol #{v.id}", "watchlist")
    except Exception:
        pass
    livehub.publish(v.camera_id or 0, {"event": "violation", "id": v.id,
                                       "type": v.violation_type, "plate": v.plate_text,
                                       "camera_id": v.camera_id, "ts": str(v.ts)})
    return v


@r.get("/violations", response_model=list[ViolationOut])
def search(plate: str | None = None, vtype: str | None = Query(None, alias="type"),
           camera: int | None = None, since: dt.datetime | None = None,
           until: dt.datetime | None = None, limit: int = 50,
           fuzzy: bool = False, max_dist: int = 2,
           db: Session = Depends(get_db)):
    key = f"viol:{plate}:{vtype}:{camera}:{since}:{until}:{limit}:{fuzzy}:{max_dist}"
    if cache.enabled():
        hit = cache.get_json(key)
        if hit is not None:
            return hit
    q = db.query(Violation)
    if plate and not fuzzy:
        q = q.filter(Violation.plate_text.contains(plate))
    if vtype:
        q = q.filter(Violation.violation_type == vtype)
    if camera:
        q = q.filter(Violation.camera_id == camera)
    if since:
        q = q.filter(Violation.ts >= since)
    if until:
        q = q.filter(Violation.ts <= until)
    rows = q.order_by(Violation.id.desc()).limit(min(limit, 500) if not fuzzy else 500).all()
    if plate and fuzzy:
        rows = [r for r in rows if fuzzy_match(plate, r.plate_text or "", max_dist=max_dist)]
        rows = rows[:min(limit, 500)]
    if cache.enabled():
        cache.set_json(key, [ViolationOut.model_validate(x, from_attributes=True).model_dump(mode="json") for x in rows])
    return rows


@r.get("/violations/{vid}", response_model=ViolationOut)
def one(vid: int, db: Session = Depends(get_db)):
    v = db.get(Violation, vid)
    from fastapi import HTTPException
    if not v:
        raise HTTPException(404, "not found")
    return v


@r.delete("/violations/{vid}", dependencies=[Depends(require("officer"))])
def delete(vid: int, db: Session = Depends(get_db)):
    """Delete a violation (officer+): row + evidence files + dependent challans."""
    import os as _os
    from fastapi import HTTPException
    from ..models import Challan
    v = db.get(Violation, vid)
    if not v:
        raise HTTPException(404, "not found")
    for path in (v.evidence_image, v.plate_image):
        try:
            if path and _os.path.exists(path):
                _os.remove(path)
        except Exception:
            pass  # fail-open: DB row is the source of truth
    db.query(Challan).filter(Challan.violation_id == vid).delete()
    db.delete(v)
    db.commit()
    cache.invalidate_prefix("viol:")
    cache.invalidate_prefix("analytics:")
    livehub.publish(v.camera_id or 0, {"event": "delete", "id": vid})
    return {"ok": True, "id": vid}


@r.patch("/violations/{vid}/verify", response_model=ViolationOut,
         dependencies=[Depends(require("officer"))])
def verify(vid: int, body: VerifyIn, db: Session = Depends(get_db)):
    from fastapi import HTTPException
    v = db.get(Violation, vid)
    if not v:
        raise HTTPException(404, "not found")
    v.status = body.status
    if body.plate_text is not None:  # officer OCR correction
        v.plate_text = body.plate_text
        v.plate_status = _plate_status(body.plate_text)
    db.commit()
    db.refresh(v)
    cache.invalidate_prefix("viol:")
    cache.invalidate_prefix("analytics:")
    notify(f"Violation #{v.id} → {v.status} (plate {v.plate_text})", "verify")
    livehub.publish(v.camera_id or 0, {"event": "verify", "id": v.id,
                                       "status": v.status, "plate": v.plate_text})
    return v
