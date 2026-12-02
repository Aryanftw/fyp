"""P2 extensions (D26): citizen reports, watchlist, ReID trail, summary, i18n, research.

All fail-open, SQLite-friendly, no extra deps.
"""
import os
import datetime as dt
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session
from ..auth import current_user, require
from ..database import get_db
from ..models import CitizenReport, Violation, Watchlist
from ..notify import notify

r = APIRouter(prefix="/api", tags=["p2"])

I18N = {
    "en": {"live": "Live", "violations": "Violations", "search": "Search",
           "challans": "Challans", "analytics": "Analytics",
           "citizen": "Citizen", "watchlist": "Watchlist",
           "verify": "Verify", "issue_challan": "Issue challan"},
    "hi": {"live": "लाइव", "violations": "उल्लंघन", "search": "खोजें",
           "challans": "चालान", "analytics": "विश्लेषण",
           "citizen": "नागरिक", "watchlist": "निगरानी सूची",
           "verify": "सत्यापित करें", "issue_challan": "चालान जारी करें"},
    "gu": {"live": "લાઇવ", "violations": "ઉલ્લંઘન", "search": "શોધો",
           "challans": "ચલણ", "analytics": "વિશ્લેષણ",
           "citizen": "નાગરિક", "watchlist": "વોચલિસ્ટ",
           "verify": "ચકાસો", "issue_challan": "ચલણ ઇશ્યૂ કરો"},
}


@r.get("/i18n")
def i18n(lang: str = "en"):
    return I18N.get(lang, I18N["en"])


# ── Watchlist ──
@r.get("/watchlist")
def watch_list(db: Session = Depends(get_db), _u=Depends(current_user)):
    return db.query(Watchlist).order_by(Watchlist.id.desc()).limit(500).all()


@r.post("/watchlist", dependencies=[Depends(require("officer"))])
def watch_add(plate_text: str, note: str = "", db: Session = Depends(get_db)):
    plate = (plate_text or "").upper().replace(" ", "")
    if len(plate) < 4:
        raise HTTPException(400, "bad plate")
    if db.query(Watchlist).filter_by(plate_text=plate).first():
        raise HTTPException(400, "exists")
    w = Watchlist(plate_text=plate, note=note)
    db.add(w)
    db.commit()
    db.refresh(w)
    return w


@r.delete("/watchlist/{wid}", dependencies=[Depends(require("officer"))])
def watch_del(wid: int, db: Session = Depends(get_db)):
    w = db.get(Watchlist, wid)
    if not w:
        raise HTTPException(404, "not found")
    db.delete(w)
    db.commit()
    return {"ok": True}


@r.get("/watchlist/check")
def watch_check(plate: str, db: Session = Depends(get_db), _u=Depends(current_user)):
    plate = (plate or "").upper().replace(" ", "")
    hit = db.query(Watchlist).filter_by(plate_text=plate).first()
    return {"plate": plate, "hit": bool(hit), "note": hit.note if hit else ""}


# ── Citizen reports ──
@r.post("/citizen/report")
async def citizen_report(plate_text: str = Form(""), location: str = Form(""),
                         file: UploadFile | None = File(None),
                         db: Session = Depends(get_db)):
    """Open endpoint (no login) so citizens can report. Officer reviews later."""
    plate = (plate_text or "").upper().replace(" ", "")
    img_path = ""
    try:
        if file is not None:
            os.makedirs("output/citizen", exist_ok=True)
            safe = "".join(c for c in (file.filename or "upload.jpg") if c.isalnum() or c in "._-")[-60:]
            img_path = os.path.join("output/citizen",
                                    f"{dt.datetime.utcnow():%Y%m%d_%H%M%S}_{safe or 'upload.jpg'}")
            with open(img_path, "wb") as f:
                f.write(await file.read())
    except Exception:
        img_path = ""
    rep = CitizenReport(plate_text=plate, location=location, image_path=img_path)
    db.add(rep)
    db.commit()
    db.refresh(rep)
    hit = db.query(Watchlist).filter_by(plate_text=plate).first() if plate else None
    if hit:
        notify(f"Citizen report matches watchlist: {plate} @ {location}", "watchlist")
    return {"ok": True, "id": rep.id, "watchlist_hit": bool(hit)}


@r.get("/citizen/reports")
def citizen_list(db: Session = Depends(get_db), _u=Depends(current_user)):
    return db.query(CitizenReport).order_by(CitizenReport.id.desc()).limit(200).all()


@r.patch("/citizen/reports/{rid}", dependencies=[Depends(require("officer"))])
def citizen_review(rid: int, status: str, db: Session = Depends(get_db)):
    if status not in ("accepted", "rejected"):
        raise HTTPException(400, "bad status")
    rep = db.get(CitizenReport, rid)
    if not rep:
        raise HTTPException(404, "not found")
    rep.status = status
    db.commit()
    return {"ok": True, "status": status}


# ── Cross-camera ReID (plate trail) ──
@r.get("/reid/trail")
def reid_trail(plate: str, db: Session = Depends(get_db), _u=Depends(current_user)):
    plate = (plate or "").upper().replace(" ", "")
    rows = db.query(Violation).filter(Violation.plate_text == plate).order_by(Violation.ts.asc()).limit(200).all()
    trail = [{"id": v.id, "camera_id": v.camera_id, "ts": v.ts,
              "violation_type": v.violation_type, "status": v.status} for v in rows]
    cams = sorted({t["camera_id"] for t in trail if t["camera_id"] is not None})
    return {"plate": plate, "sightings": len(trail), "cameras": cams, "trail": trail}


# ── Video summarization: violation timeline per camera ──
@r.get("/summary/timeline")
def summary_timeline(camera: int | None = None, limit: int = 200,
                     db: Session = Depends(get_db), _u=Depends(current_user)):
    q = db.query(Violation).order_by(Violation.ts.desc())
    if camera:
        q = q.filter(Violation.camera_id == camera)
    rows = q.limit(min(limit, 1000)).all()
    return [{"id": v.id, "ts": v.ts, "camera_id": v.camera_id,
             "type": v.violation_type, "plate": v.plate_text,
             "status": v.status} for v in rows]


# ── Research: officer-agreement vs model version (D15 metric) ──
@r.get("/research/agreement")
def research_agreement(db: Session = Depends(get_db), _u=Depends(current_user)):
    rows = db.query(Violation).all()
    by_ver: dict[str, dict] = {}
    for v in rows:
        d = by_ver.setdefault(v.model_version or "unknown",
                              {"n": 0, "verified": 0, "fp": 0, "conf_sum": 0.0})
        d["n"] += 1
        d["conf_sum"] += (v.confidence or 0.0)
        if v.status == "verified":
            d["verified"] += 1
        if v.status == "false_positive":
            d["fp"] += 1
    out = {k: {"n": x["n"], "verified": x["verified"], "false_positive": x["fp"],
               "agreement_rate": round(x["verified"] / max(1, x["n"]), 3),
               "avg_conf": round(x["conf_sum"] / max(1, x["n"]), 3)} for k, x in by_ver.items()}
    return out
