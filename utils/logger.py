"""
utils/logger.py
===============
Handles all file I/O for violation records:
  - CSV log  (one row per motorcycle per frame)
  - Saving annotated motorcycle crop images
  - Saving license plate crop images
"""

import csv
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# One canonical CSV schema shared by ViolationLogger (CLI) and DBLogger
# (backend). Previously the two wrote 10- and 11-column rows into the SAME
# file, so reading with one header shifted every field (plate_text showed
# 'No Helmet'). Keep this list in sync with backend/dblogger.py.
CSV_FIELDS = [
    "timestamp",
    "run_id",
    "frame_id",
    "track_id",
    "violations",
    "plate_text",
    "plate_status",
    "plate_conf",
    "helmet_count",
    "face_count",
    "valid_helmet_count",
    "unhelmeted_count",
    "confidence",
    "model_version",
    "camera_id",
    "violation_image",
    "plate_image",
]


def ensure_csv_header(path, fields=None):
    """Create the CSV header, or migrate an incompatible old one safely.

    If an existing file has a different header, it is renamed to
    ``<path>.legacy_<timestamp>`` (never deleted) and a fresh file is started
    with the canonical schema. This prevents ``DictWriter`` ValueError crashes
    and the column-shift corruption seen with the old mixed 10/11-column log.
    """
    fields = list(fields or CSV_FIELDS)
    path = str(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    if os.path.exists(path) and os.path.getsize(path) > 0:
        header = []
        try:
            with open(path, newline="") as f:
                header = next(csv.reader(f), [])
        except Exception:
            header = []
        if header != fields:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup = f"{path}.legacy_{stamp}"
            try:
                os.replace(path, backup)
                print(f"[LOG] CSV schema changed — old log preserved at {backup}")
            except Exception:
                try:
                    open(path, "w").close()
                except Exception:
                    pass

    if not os.path.exists(path) or os.path.getsize(path) == 0:
        with open(path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()


class ViolationLogger:
    """
    Writes violation data to disk.

    Directory layout created under `output_dir`:
      output_dir/
      ├── violations_log.csv
      ├── violations/          ← annotated motorcycle crop images
      └── plates/              ← extracted license plate images
    """

    CSV_FIELDS = CSV_FIELDS  # canonical schema (module-level, shared with DBLogger)

    def __init__(self, output_dir: str = "output"):
        self.out_dir        = Path(output_dir)
        self.violations_dir = self.out_dir / "violations"
        self.plates_dir     = self.out_dir / "plates"

        for d in (self.out_dir, self.violations_dir, self.plates_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.log_path = self.out_dir / "violations_log.csv"
        # Shared timestamp prefix for this run (keeps filenames grouped)
        self.run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = self.run_ts
        self._init_csv()

    # ── CSV ──────────────────────────────────────────────────────────────────

    def _init_csv(self):
        """Create/migrate the CSV header to the canonical schema."""
        ensure_csv_header(self.log_path, self.CSV_FIELDS)

    def _append_csv(self, row: dict):
        with open(self.log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.CSV_FIELDS)
            writer.writerow(row)

    # ── Public API ────────────────────────────────────────────────────────────

    def save(
        self,
        frame_id:      int,
        violations:    list[str],
        helmet_count:  int,
        face_count:    int,
        moto_crop:     np.ndarray,
        plate_crop:    np.ndarray | None,
        plate_text:    str,
        moto_idx:      int = 0,
        valid_helmet_count: int = -1,
        unhelmeted_count:   int = -1,
        track_id:      int | None = None,
        plate_status:  str | None = None,
        plate_conf:    float = 0.0,
        confidence:    float = 0.0,
        model_version: str = "",
        camera_id:     int | None = None,
    ):
        """
        Save images and write one log row for a single motorcycle violation.

        Args:
            frame_id:     frame number in the source video
            violations:   list of violation labels, e.g. ["No Helmet"]
            helmet_count: helmets detected on this motorcycle (raw)
            face_count:   faces detected on this motorcycle (raw)
            moto_crop:    annotated motorcycle region (BGR numpy array)
            plate_crop:   plate region crop, or None if no plate found
            plate_text:   OCR result string
            moto_idx:     index of this motorcycle within the frame (0-based)
            valid_helmet_count: filtered helmets (rider region), -1 if unknown
            unhelmeted_count:   bare faces, -1 if unknown
        """
        slug = f"{self.run_ts}_f{frame_id:06d}_m{moto_idx}"

        # ── Save motorcycle violation image ───────────────────────────────
        moto_path = ""
        if moto_crop is not None and moto_crop.size > 0:
            moto_path = (self.violations_dir / f"{slug}_violation.jpg").as_posix()
            cv2.imwrite(moto_path, moto_crop)

        # ── Save plate image ──────────────────────────────────────────────
        plate_path = ""
        if plate_crop is not None and plate_crop.size > 0:
            plate_path = (self.plates_dir / f"{slug}_plate.jpg").as_posix()
            cv2.imwrite(plate_path, plate_crop)

        # ── CSV row ───────────────────────────────────────────────────────
        if plate_status is None:
            try:
                from utils.plate_utils import is_valid_plate
                plate_status = "confirmed" if is_valid_plate(plate_text) else "unreadable"
            except Exception:
                plate_status = "unreadable"
        self._append_csv({
            "timestamp":       datetime.now().isoformat(timespec="seconds"),
            "run_id":          self.run_id,
            "frame_id":        frame_id,
            "track_id":        track_id if track_id is not None else moto_idx,
            "violations":      " | ".join(violations),
            "plate_text":      plate_text,
            "plate_status":    plate_status,
            "plate_conf":      round(float(plate_conf or 0.0), 4),
            "helmet_count":    helmet_count,
            "face_count":      face_count,
            "valid_helmet_count": valid_helmet_count,
            "unhelmeted_count":   unhelmeted_count,
            "confidence":      round(float(confidence or 0.0), 4),
            "model_version":   model_version,
            "camera_id":       camera_id if camera_id is not None else "",
            "violation_image": moto_path,
            "plate_image":     plate_path,
        })

        print(
            f"  [LOG] Frame {frame_id} | Moto {moto_idx} | "
            f"{' + '.join(violations)} | "
            f"Helmets={helmet_count}(valid={valid_helmet_count}) "
            f"Faces={face_count}(bare={unhelmeted_count}) | "
            f"Plate='{plate_text}'"
        )
    def update_plate(self, row_id=None, *, frame_id=None, track_id=None,
                     violations=None, plate_text="", plate_conf=0.0,
                     plate_status=None):
        """Patch the plate fields of an already-written row (dedup updates).

        ``row_id`` is accepted for parity with :class:`DBLogger`; CSV rows are
        located by run/frame/track/violation. Rewrites the file in place.
        """
        if frame_id is None or track_id is None:
            return False
        if plate_status is None:
            try:
                from utils.plate_utils import is_valid_plate
                plate_status = "confirmed" if is_valid_plate(plate_text) else "unreadable"
            except Exception:
                plate_status = "unreadable"
        target = " | ".join(violations or [])
        rows, changed = [], False
        try:
            with open(self.log_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames or self.CSV_FIELDS
                for row in reader:
                    if (row.get("run_id") == self.run_id
                            and str(row.get("frame_id")) == str(frame_id)
                            and str(row.get("track_id")) == str(track_id)
                            and (row.get("violations") or "") == target):
                        row["plate_text"] = plate_text
                        row["plate_conf"] = round(float(plate_conf or 0.0), 4)
                        row["plate_status"] = plate_status
                        changed = True
                    rows.append(row)
            if changed:
                tmp = str(self.log_path) + ".tmp"
                with open(tmp, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(rows)
                os.replace(tmp, self.log_path)
        except Exception:
            return False
        return changed
