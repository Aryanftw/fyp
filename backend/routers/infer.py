"""Video-upload inference endpoint: file in, violations + annotated video out."""
import datetime as _dt
import os as _os

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from ..auth import require
from ..database import get_db
from ..models import Camera

r = APIRouter(prefix="/api", tags=["infer"])

_ALLOWED_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")
_MAX_BYTES = 500 * 1024 * 1024


@r.post("/infer/video", dependencies=[Depends(require("officer"))])
def infer_video(file: UploadFile = File(...),
                camera_id: int = Form(1),
                model_version: str = Form("indian-1"),
                frame_skip: int = Form(2),
                max_frames: int = Form(1500),
                conf: float = Form(0.35),
                low_merge: bool = Form(False),
                no_orphans: bool = Form(False),
                ocr_every: int = Form(10),
                crop_imgsz: int = Form(640),
                dedup: bool = Form(True),
                defer_logging: bool = Form(True),
                plate_log_conf: float = Form(0.50),
                pending_ocr_every: int = Form(2),
                max_snapshots: int = Form(12),
                drop_no_plate: bool = Form(False),
                db: Session = Depends(get_db)):
    """Upload a video, run the Indian-traffic model, ingest rows, return summary.

    Synchronous (demo-scale): the request stays open while the video processes.
    Keep clips short or raise frame_skip. Response includes violation row ids,
    per-type counts, and the annotated video URL (served under /output/).
    """
    name = (file.filename or "upload.mp4").lower()
    if not name.endswith(_ALLOWED_EXT):
        raise HTTPException(400, f"need one of {_ALLOWED_EXT}")
    data = file.file.read()
    if not data:
        raise HTTPException(400, "empty file")
    if len(data) > _MAX_BYTES:
        raise HTTPException(400, "file over 500MB")
    _os.makedirs("output/uploads", exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in name.rsplit("/", 1)[-1])
    src = f"output/uploads/{stamp}_{safe}"
    with open(src, "wb") as f:
        f.write(data)

    if db.get(Camera, camera_id) is None:  # FK safety: auto-register upload cam
        db.add(Camera(id=camera_id, name=f"Upload cam {camera_id}", source=src))
        db.commit()

    from backend.infer import run_video
    try:
        summary = run_video(
            src, camera_id=camera_id, model_version=model_version,
            conf=conf, frame_skip=max(1, frame_skip),
            max_frames=max(50, min(max_frames, 20000)), low_merge=low_merge,
            no_orphans=no_orphans, ocr_every=max(0, ocr_every),
            crop_imgsz=(crop_imgsz or None), dedup=dedup,
            defer_logging=defer_logging, plate_log_conf=plate_log_conf,
            pending_ocr_every=max(1, pending_ocr_every),
            max_snapshots=max(1, max_snapshots),
            drop_no_plate=drop_no_plate)
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    summary["source"] = src
    if summary.get("annotated_video"):
        summary["annotated_url"] = "/" + summary["annotated_video"].replace("\\", "/")
    return summary
