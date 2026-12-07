"""DBLogger — drop-in replacement for utils/logger.py ViolationLogger.

Stores metadata in Postgres/SQLite + evidence via storage.py (local now,
MinIO/S3 when configured). Keeps CSV export for offline analysis.
"""
import csv
import datetime as dt
import os
import cv2
import numpy as np
from .config import EVIDENCE_DIR
from .database import SessionLocal
from .models import Violation
from .storage import save_bytes
from .routers.violations import _plate_status
from utils.logger import CSV_FIELDS, ensure_csv_header


class DBLogger:
    def __init__(self, camera_id: int | None = None, model_version: str = "",
                 csv_path: str = "output/violations_log.csv"):
        self.camera_id = camera_id
        self.model_version = model_version
        self.csv_path = csv_path
        self.run_ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = self.run_ts
        # Same canonical schema as ViolationLogger — prevents column-shift
        # corruption when both writers append to the same CSV.
        if csv_path:
            ensure_csv_header(csv_path, CSV_FIELDS)

    def save(self, frame_id: int, violations: list[str], helmet_count: int,
             face_count: int, moto_crop: np.ndarray,
             plate_crop: np.ndarray | None, plate_text: str, moto_idx: int = 0,
             track_id: int | None = None, valid_helmet_count: int = 0,
             unhelmeted_count: int = 0, confidence: float = 0.0,
             plate_conf: float = 0.0, plate_status: str | None = None,
             **legacy) -> int:
        slug = f"{self.run_ts}_f{frame_id:06d}_m{moto_idx}"
        ev_key, pl_key = "", ""
        if moto_crop is not None and moto_crop.size > 0:
            _, buf = cv2.imencode(".jpg", moto_crop)
            ev_key = save_bytes(f"{slug}_violation.jpg", buf.tobytes())
        if plate_crop is not None and plate_crop.size > 0:
            _, buf = cv2.imencode(".jpg", plate_crop)
            pl_key = save_bytes(f"{slug}_plate.jpg", buf.tobytes())
        if plate_status is None:
            plate_status = _plate_status(plate_text)
        db = SessionLocal()
        try:
            v = Violation(
                camera_id=self.camera_id, track_id=track_id if track_id is not None else moto_idx,
                violation_type=" | ".join(violations), plate_text=plate_text,
                plate_status=plate_status,
                helmet_count=helmet_count, face_count=face_count,
                valid_helmet_count=valid_helmet_count, unhelmeted_count=unhelmeted_count,
                confidence=confidence, model_version=self.model_version,
                evidence_image=ev_key, plate_image=pl_key)
            db.add(v)
            db.commit()
            db.refresh(v)
            vid = v.id
        finally:
            db.close()
        if self.csv_path:  # compat export (canonical schema, same as CLI)
            with open(self.csv_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow({
                    "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                    "run_id": self.run_id,
                    "frame_id": frame_id,
                    "track_id": track_id if track_id is not None else moto_idx,
                    "violations": " | ".join(violations),
                    "plate_text": plate_text,
                    "plate_status": plate_status,
                    "plate_conf": round(float(plate_conf or 0.0), 4),
                    "helmet_count": helmet_count, "face_count": face_count,
                    "valid_helmet_count": valid_helmet_count,
                    "unhelmeted_count": unhelmeted_count,
                    "confidence": round(float(confidence or 0.0), 4),
                    "model_version": self.model_version,
                    "camera_id": self.camera_id if self.camera_id is not None else "",
                    "violation_image": ev_key, "plate_image": pl_key})
        print(f"  [DBLOG] id={vid} frame={frame_id} track={track_id} {' + '.join(violations)} plate='{plate_text}'")
        return vid

    def update_plate(self, row_id, plate_text="", plate_conf=0.0,
                     plate_status=None, frame_id=None, track_id=None,
                     violations=None, **legacy):
        """Patch the plate of an already-inserted violation row."""
        if row_id is None:
            return False
        if plate_status is None:
            plate_status = _plate_status(plate_text)
        db = SessionLocal()
        try:
            v = db.get(Violation, row_id)
            if v is None:
                return False
            target = (" | ".join(violations) if violations
                      else v.violation_type)
            v.plate_text = plate_text
            v.plate_status = plate_status
            db.commit()
        finally:
            db.close()
        if self.csv_path:
            try:
                rows, changed = [], False
                with open(self.csv_path, newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    fields = reader.fieldnames or CSV_FIELDS
                    for row in reader:
                        if (row.get("run_id") == self.run_id
                                and row.get("violations") == target
                                and (frame_id is None
                                     or str(row.get("frame_id")) == str(frame_id))
                                and (track_id is None
                                     or str(row.get("track_id")) == str(track_id))
                                and row.get("plate_text", "") != plate_text):
                            row["plate_text"] = plate_text
                            row["plate_status"] = plate_status
                            row["plate_conf"] = round(float(plate_conf or 0.0), 4)
                            changed = True
                        rows.append(row)
                if changed:
                    tmp = self.csv_path + ".tmp"
                    with open(tmp, "w", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=fields)
                        w.writeheader()
                        w.writerows(rows)
                    os.replace(tmp, self.csv_path)
            except Exception:
                pass
        return True
