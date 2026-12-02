"""Challan + camera + auth + live-socket (D24 real WS hub, D25 PDF/notify)."""
import asyncio
from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session
from ..auth import current_user, hash_pw, make_token, require, verify_pw
from ..database import get_db
from ..models import Camera, Challan, User, Violation
from ..schemas import ChallanIn, TokenOut, UserCreate
from .. import live as livehub
from ..notify import notify
from ..pdfutil import challan_pdf_bytes
from fastapi.security import OAuth2PasswordRequestForm

r = APIRouter(prefix="/api", tags=["ops"])


@r.post("/auth/register", dependencies=[Depends(require("admin"))])
def register(body: UserCreate, db: Session = Depends(get_db)):
    if body.role not in ("admin", "officer", "viewer"):
        raise HTTPException(400, "bad role")
    if db.query(User).filter_by(username=body.username).first():
        raise HTTPException(400, "exists")
    db.add(User(username=body.username, password_hash=hash_pw(body.password), role=body.role))
    db.commit()
    return {"ok": True}


@r.post("/auth/login", response_model=TokenOut)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    u = db.query(User).filter_by(username=form.username).first()
    if not u or not verify_pw(form.password, u.password_hash):
        raise HTTPException(401, "bad credentials")
    return TokenOut(access_token=make_token(u.username, u.role))


@r.get("/cameras")
def cameras(db: Session = Depends(get_db), _u=Depends(current_user)):
    return db.query(Camera).all()


@r.post("/cameras", dependencies=[Depends(require("admin"))])
def add_camera(name: str, source: str = "0", location: str = "",
               db: Session = Depends(get_db)):
    c = Camera(name=name, source=source, location=location)
    db.add(c)
    db.commit()
    db.refresh(c)
    return c


FINES = {"No Helmet": 1000, "Triple Riding": 2000}  # Mobile Use out of scope (D27)


@r.post("/challans", dependencies=[Depends(require("officer"))])
def make_challan(body: ChallanIn, db: Session = Depends(get_db)):
    v = db.get(Violation, body.violation_id)
    if not v:
        raise HTTPException(404, "violation not found")
    if v.status != "verified":
        raise HTTPException(400, "verify violation first")
    amount = body.amount or FINES.get(v.violation_type, 1000)
    c = Challan(violation_id=v.id, amount=amount)
    db.add(c)
    db.commit()
    db.refresh(c)
    notify(f"Challan #{c.id} issued: {v.violation_type} {v.plate_text} Rs.{amount}", "challan")
    livehub.publish(v.camera_id or 0, {"event": "challan", "challan_id": c.id,
                                       "violation_id": v.id, "plate": v.plate_text})
    return c


@r.get("/challans", dependencies=[Depends(current_user)])
def challan_list(db: Session = Depends(get_db)):
    rows = db.query(Challan).order_by(Challan.id.desc()).limit(200).all()
    out = []
    for c in rows:
        v = db.get(Violation, c.violation_id)
        out.append({"id": c.id, "violation_id": c.violation_id, "amount": c.amount,
                    "status": c.status, "created": c.created,
                    "plate_text": v.plate_text if v else "",
                    "violation_type": v.violation_type if v else ""})
    return out


@r.patch("/challans/{cid}", dependencies=[Depends(require("officer"))])
def challan_status(cid: int, status: str, db: Session = Depends(get_db)):
    if status not in ("paid", "contested", "closed"):
        raise HTTPException(400, "bad status")
    c = db.get(Challan, cid)
    if not c:
        raise HTTPException(404, "not found")
    c.status = status
    db.commit()
    return {"ok": True, "status": c.status}


@r.get("/analytics/summary", dependencies=[Depends(current_user)])
def analytics(db: Session = Depends(get_db)):
    """Counts for dashboard charts: by type, by hour, by camera, by status."""
    from .. import cache as _cache
    hit = _cache.get_json("analytics:summary") if _cache.enabled() else None
    if hit is not None:
        return hit
    rows = db.query(Violation).all()
    by_type: dict[str, int] = {}
    by_hour: dict[str, int] = {}
    by_camera: dict[str, int] = {}
    by_status: dict[str, int] = {}
    for v in rows:
        by_type[v.violation_type or "Unknown"] = by_type.get(v.violation_type or "Unknown", 0) + 1
        h = v.ts.strftime("%H:00") if v.ts else "??:00"
        by_hour[h] = by_hour.get(h, 0) + 1
        ck = str(v.camera_id or "—")
        by_camera[ck] = by_camera.get(ck, 0) + 1
        by_status[v.status or "detected"] = by_status.get(v.status or "detected", 0) + 1
    out = {"total": len(rows), "by_type": by_type,
           "by_hour": dict(sorted(by_hour.items())), "by_camera": by_camera, "by_status": by_status}
    if _cache.enabled():
        _cache.set_json("analytics:summary", out, ttl=60)
    return out


@r.get("/challans/{cid}/pdf")
def challan_pdf(cid: int, request: Request, token: str | None = None,
                db: Session = Depends(get_db)):
    """Serve challan PDF. Accepts JWT via Authorization header OR ?token= query param
    (needed when the browser opens the URL directly and can't send headers)."""
    from fastapi.responses import Response
    import jwt as _jwt
    from ..config import JWT_ALG, JWT_SECRET

    # Resolve token: prefer Authorization header, fall back to ?token= query param
    raw = ""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        raw = auth_header[7:]
    if not raw and token:
        raw = token
    if not raw:
        raise HTTPException(401, "Not authenticated")
    try:
        data = _jwt.decode(raw, JWT_SECRET, algorithms=[JWT_ALG])
    except _jwt.PyJWTError:
        raise HTTPException(401, "Invalid token")
    u = db.query(User).filter_by(username=data.get("sub")).first()
    if not u:
        raise HTTPException(401, "Unknown user")

    c = db.get(Challan, cid)
    if not c:
        raise HTTPException(404, "not found")
    v = db.get(Violation, c.violation_id)

    def _load(path: str | None, limit: int = 6_000_000) -> bytes | None:
        """Read a stored evidence image, fail-open (None → text-only PDF)."""
        try:
            import os
            if not path or not os.path.exists(path):
                return None
            if os.path.getsize(path) > limit:
                return None
            with open(path, "rb") as f:
                return f.read()
        except Exception:
            return None

    pdf = challan_pdf_bytes(
        cid=c.id, violation_id=c.violation_id,
        vtype=v.violation_type if v else "-", plate=v.plate_text if v else "",
        amount=c.amount, status=c.status,
        ts=str(v.ts) if v and v.ts else str(c.created),
        camera_id=v.camera_id if v else None,
        plate_status=v.plate_status if v else "",
        model_version=v.model_version if v else "",
        evidence_jpeg=_load(v.evidence_image) if v else None,
        plate_jpeg=_load(v.plate_image) if v else None)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f"inline; filename=challan_{cid}.pdf"})


@r.post("/live/publish/{camera_id}", dependencies=[Depends(require("officer"))])
def live_publish(camera_id: int, payload: dict):
    """Inference publishers POST overlays here; WS clients receive them."""
    n = livehub.publish(camera_id, payload)
    return {"ok": True, "delivered": n}


@r.get("/live/status/{camera_id}")
def live_status(camera_id: int, _u=Depends(current_user)):
    h = livehub.history(camera_id)
    return {"camera_id": camera_id, "buffered": len(h), "latest": h[-1] if h else None}


@r.websocket("/ws/live/{camera_id}")
async def live(ws: WebSocket, camera_id: int):
    """Real live socket (D24): replays history, then streams publishes.

    Dashboard: new WebSocket(`ws://${host}/api/ws/live/${id}`) with 8s-poll
    fallback. Inference: POST /api/live/publish/{camera_id} per frame/violation.
    """
    await ws.accept()
    q = livehub.subscribe(camera_id)
    try:
        await ws.send_json({"camera_id": camera_id, "status": "live",
                            "history": livehub.history(camera_id)})
        while True:
            try:
                msg = await asyncio.wait_for(q.get(), timeout=25.0)
                await ws.send_json(msg)
            except asyncio.TimeoutError:
                await ws.send_json({"ping": True, "camera_id": camera_id})
    except WebSocketDisconnect:
        pass
    finally:
        livehub.unsubscribe(camera_id, q)
