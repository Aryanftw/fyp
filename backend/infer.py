"""Video inference service for the dashboard upload feature.

Runs the same shared pipeline as ``detect.py`` (single-model detect_all
cascade-breaker, orphan recovery, ByteTrack + smoothed verdicts, carry-forward
heads, best-plate voting, once-per-track dedup) and ingests rows via DBLogger,
so upload results show up on the dashboard exactly like CLI runs.

Heavy: model loads once per process (lazy singleton); concurrent uploads are
serialized with a lock. Callers should bound work with frame_skip/max_frames.
"""
import datetime as _dt
import os as _os
import sys as _sys
import threading as _threading
import time as _time

_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)
_sys.path.insert(0, _os.path.join(_REPO, "training"))
from arch.custom_modules import register_custom_modules  # noqa: E402
register_custom_modules()

from detection.model_inference import Models as _Models  # noqa: E402
from detection.runner import RunnerConfig as _RunnerConfig  # noqa: E402
from detection.runner import run_video as _run_engine  # noqa: E402
from backend.dblogger import DBLogger as _DBLogger  # noqa: E402
from backend.config import EVIDENCE_DIR as _EVIDENCE_DIR  # noqa: E402  (ensures output/ layout)

_MODELS: dict = {}
_LOCK = _threading.Lock()


def _default_model() -> str:
    """Prefer the documented active weights; fall back to the legacy path."""
    for p in ("training/runs/detect/indian-model-2v640/best.pt",
              "training/runs/detect/indian_model/weights/best.pt"):
        if _os.path.exists(p):
            return p
    return "training/runs/detect/indian-model-2v640/best.pt"


DEFAULT_MODEL = _default_model()


def get_model(model_path: str = DEFAULT_MODEL) -> _Models:
    """Lazy singleton YOLO wrapper (defaults mirror detect.py CLI)."""
    key = _os.path.abspath(model_path)
    if key not in _MODELS:
        _MODELS[key] = _Models(
            model_path=model_path,
            conf=0.35, conf_helmet=0.30, conf_nohelmet=0.28,
            conf_triple=0.30, conf_mobile=1.0, conf_plate=0.34,
            imgsz=832,
        )
    return _MODELS[key]


def warmup():
    """Pre-load the YOLO model + OCR engines (background, fail-open).

    The first upload otherwise pays model construction, Paddle/PARSeq init and
    (on a cold cache) weights download. Called from the server startup hook.
    """
    try:
        m = get_model()
        import numpy as _np
        m.detect_all(_np.zeros((720, 1280, 3), _np.uint8))
        print("[infer] model warmup done.")
    except Exception as e:
        print(f"[infer] model warmup skipped ({type(e).__name__}).")
    try:
        from utils.ocr_utils import (
            ensure_ocr_engines, get_paddle_rec, get_paddle_reader,
        )
        ensure_ocr_engines()
        get_paddle_rec()      # primary fast path (recognition only)
        get_paddle_reader()   # full pipeline fallback; fail-open
    except Exception:
        pass


def run_video(source_path: str, *, model_path: str = DEFAULT_MODEL,
              camera_id: int = 1, model_version: str = "indian-1",
              conf: float = 0.35, conf_helmet: float = 0.30,
              conf_nohelmet: float = 0.28, conf_triple: float = 0.30,
              conf_plate: float = 0.34, imgsz: int = 832,
              frame_skip: int = 1, max_frames: int = 1500,
              smooth_window: int = 5, smooth_iou: float = 0.30,
              smooth_missed: int = 5, no_orphans: bool = False,
              orphan_conf: float = 0.45, low_merge: bool = False,
              conf_low: float | None = None, ocr_gpu: bool = False,
              ocr_every: int = 10, crop_imgsz: int | None = None,
              tracker: str = "bytetrack", dedup: bool = True,
              defer_logging: bool = True, plate_log_conf: float = 0.50,
              pending_ocr_every: int = 2, max_snapshots: int = 12,
              drop_no_plate: bool = False,
              out_name: str | None = None) -> dict:
    """Process a video file end-to-end. Returns a JSON-serializable summary.

    Writes the annotated video under output/ (served at /output/...) and
    ingests violation rows via DBLogger (same as `detect.py --use_db`).
    """
    t0 = _time.time()
    models = get_model(model_path)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_name = out_name or f"upload_{stamp}_cam{camera_id}.mp4"
    out_rel = f"output/{out_name}"

    with _LOCK:
        # Per-request thresholds ride on the shared model object temporarily.
        saved = (models.conf, models.conf_helmet, models.conf_nohelmet,
                 models.conf_triple, models.conf_plate, models.imgsz)
        models.conf, models.conf_helmet, models.conf_nohelmet = conf, conf_helmet, conf_nohelmet
        models.conf_triple, models.conf_plate, models.imgsz = conf_triple, conf_plate, imgsz
        try:
            logger = _DBLogger(camera_id=camera_id, model_version=model_version)
            cfg = _RunnerConfig(
                frame_skip=frame_skip, max_frames=max_frames,
                conf_low=conf_low, low_merge=low_merge,
                no_orphans=no_orphans, orphan_conf=orphan_conf,
                smooth_window=smooth_window, smooth_iou=smooth_iou,
                smooth_missed=smooth_missed, tracker=tracker,
                ocr_gpu=ocr_gpu, ocr_every=ocr_every,
                crop_imgsz=crop_imgsz, plate_gate=True,
                night="auto", night_thresh=60.0, dehaze=False,
                dedup=dedup,
                defer_logging=defer_logging and dedup,
                plate_log_conf=plate_log_conf,
                pending_ocr_every=max(1, pending_ocr_every),
                max_snapshots=max(1, max_snapshots),
                drop_no_plate=drop_no_plate,
                show=False,
                model_version=model_version, camera_id=camera_id,
            )
            summary = _run_engine(
                source_path, models, logger=logger,
                config=cfg, output_path=out_rel)
        finally:
            (models.conf, models.conf_helmet, models.conf_nohelmet,
             models.conf_triple, models.conf_plate, models.imgsz) = saved

    rows = summary["rows"]
    return {
        "camera_id": camera_id,
        "model_version": model_version,
        "frames_processed": summary["frames_processed"],
        "bikes_seen": summary["tracks_seen"],
        "violation_rows": len(rows),
        "rows_with_plate": summary.get("rows_with_plate", 0),
        "rows_blank": summary.get("rows_blank", 0),
        "by_type": summary["by_type"],
        "violations": rows[:500],
        "annotated_video": summary["annotated_video"],
        "tracker": summary["tracker_mode"],
        "dedup": dedup,
        "defer_logging": summary.get("deferred_logging", False),
        "elapsed_s": round(_time.time() - t0, 1),
    }
