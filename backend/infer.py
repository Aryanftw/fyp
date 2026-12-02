"""Video inference service for the dashboard upload feature.

Runs the same single-model pipeline as detect.py (detect_all cascade-breaker,
orphan recovery, IoU tracker + smoothed verdicts, carry-forward heads,
best-plate voting) and ingests rows via DBLogger, so upload results show up
on the dashboard exactly like CLI runs.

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

import cv2 as _cv2  # noqa: E402

import detect as _detect  # noqa: E402 (reuses find_orphans/BikeTrack/match_tracks)
from detection.model_inference import Models as _Models  # noqa: E402
from detection.motorcycle_pipeline import process_motorcycle as _process  # noqa: E402
from utils.draw_utils import draw_frame_counter as _counter  # noqa: E402
from utils.night import enhance_frame as _enhance, dehaze_lite as _dehaze, is_night as _is_night  # noqa: E402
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
              out_name: str | None = None) -> dict:
    """Process a video file end-to-end. Returns a JSON-serializable summary.

    Writes the annotated video under output/ (served at /output/...) and
    ingests violation rows via DBLogger (same as `detect.py --use_db`).
    """
    t0 = _time.time()
    models = get_model(model_path)
    # Per-request thresholds ride on the shared model object temporarily.
    saved = (models.conf, models.conf_helmet, models.conf_nohelmet,
             models.conf_triple, models.conf_plate, models.imgsz)
    models.conf, models.conf_helmet, models.conf_nohelmet = conf, conf_helmet, conf_nohelmet
    models.conf_triple, models.conf_plate, models.imgsz = conf_triple, conf_plate, imgsz
    try:
        return _run_locked(
            models, source_path, camera_id=camera_id, model_version=model_version,
            frame_skip=frame_skip, max_frames=max_frames,
            smooth_window=smooth_window, smooth_iou=smooth_iou,
            smooth_missed=smooth_missed, no_orphans=no_orphans,
            orphan_conf=orphan_conf, low_merge=low_merge,
            conf_low=conf_low, ocr_gpu=ocr_gpu, ocr_every=ocr_every,
            crop_imgsz=crop_imgsz, out_name=out_name,
            base_conf=conf, elapsed0=t0)
    finally:
        (models.conf, models.conf_helmet, models.conf_nohelmet,
         models.conf_triple, models.conf_plate, models.imgsz) = saved


def _run_locked(models, source_path, *, camera_id, model_version,
                frame_skip, max_frames, smooth_window, smooth_iou,
                smooth_missed, no_orphans, orphan_conf, low_merge,
                conf_low, ocr_gpu, ocr_every, crop_imgsz, out_name,
                base_conf, elapsed0) -> dict:
    with _LOCK:
        cap = _cv2.VideoCapture(source_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {source_path}")
        fps = cap.get(_cv2.CAP_PROP_FPS) or 25.0
        fw = int(cap.get(_cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(_cv2.CAP_PROP_FRAME_HEIGHT))

        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_name = out_name or f"upload_{stamp}_cam{camera_id}.mp4"
        out_rel = f"output/{out_name}"
        _os.makedirs("output", exist_ok=True)
        writer = None
        if fw > 0 and fh > 0:
            writer = _cv2.VideoWriter(out_rel,
                                      _cv2.VideoWriter_fourcc(*"mp4v"),
                                      fps / max(1, frame_skip), (fw, fh))
            if writer is not None and not writer.isOpened():
                writer = None

        logger = _DBLogger(camera_id=camera_id, model_version=model_version)
        tracks: list = []
        smooth_on = smooth_window and smooth_window > 0
        fallback_conf = conf_low if conf_low is not None else max(0.05, base_conf * 0.4)
        frame_id, processed, rows = 0, 0, []
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_id += 1
                if frame_id % frame_skip != 0:
                    continue
                processed += 1
                if processed > max_frames:
                    break
                frame = _enhance(frame, mode="auto", thresh=60.0)

                full = models.detect_all(frame)
                moto_dets = full["bikes"]
                if not moto_dets:
                    full_low = models.detect_all(frame, bike_conf=fallback_conf)
                    moto_dets = full_low["bikes"]
                    if moto_dets:
                        for k in ("helmets", "nohelmets", "triples", "mobiles", "plates"):
                            if not full_low.get(k) and full.get(k):
                                full_low[k] = full[k]
                        full = full_low
                elif low_merge:
                    extra = models.detect_all(frame, bike_conf=fallback_conf)["bikes"]
                    mine = [d.box for d in moto_dets]
                    for d in extra:
                        try:
                            ov = max((_detect._box_iou(d.box, b) for b in mine), default=0.0)
                        except Exception:
                            ov = 0.0
                        if ov < 0.30:
                            moto_dets.append(d)
                            mine.append(d.box)

                orphan_boxes = [] if no_orphans else _detect.find_orphans(
                    full, moto_dets, fw, fh, conf_min=orphan_conf)
                all_bikes = [(d.box, False) for d in moto_dets] + [
                    (b, True) for b in orphan_boxes]

                matched = {}
                if smooth_on:
                    boxes_only = [b for b, _ in all_bikes]
                    matched, unmatched = _detect.match_tracks(tracks, boxes_only, smooth_iou)
                    hit = set(matched.values())
                    for t in tracks:
                        t.missed = 0 if t in hit else t.missed + 1
                    tracks = [t for t in tracks if t.missed <= smooth_missed]
                    for i, t in matched.items():
                        if t.missed > smooth_missed:
                            continue
                        t.box = boxes_only[i]
                    for i in unmatched:
                        t = _detect.BikeTrack(boxes_only[i], smooth_window)
                        tracks.append(t)
                        matched[i] = t
                    for i in [i for i, t in matched.items() if t not in tracks]:
                        t = _detect.BikeTrack(boxes_only[i], smooth_window)
                        tracks.append(t)
                        matched[i] = t

                annotated = frame.copy()
                for moto_idx, (moto_box, _orphan) in enumerate(all_bikes):
                    track = matched.get(moto_idx) if smooth_on else None
                    smoothed = track.verdict() if track is not None else None
                    carry = track.get_carry() if track is not None else None
                    skip_ocr = (track is not None and ocr_every > 1
                                and (frame_id - track.last_ocr_frame) < ocr_every)
                    output = _process(
                        frame=frame, moto_box=moto_box, models=models,
                        frame_id=frame_id, moto_idx=moto_idx, ocr_gpu=ocr_gpu,
                        annotated_frame=annotated, full_frame=full,
                        smoothed_violations=smoothed, carry_dets=carry,
                        skip_ocr=skip_ocr, crop_imgsz=crop_imgsz)
                    if track is not None:
                        track.history.append(output.get("raw_violations", output["violations"]))
                        track.refresh_carry(output.get("frame_heads", {}))
                        track.update_plate(output.get("plate_text", ""),
                                           output.get("plate_conf", 0.0),
                                           output.get("plate_sharpness", 0.0))
                        if not skip_ocr:
                            track.last_ocr_frame = frame_id
                    annotated = output["annotated_frame"]
                    if output["has_violation"]:
                        use_track = track is not None and bool(track.best_plate[0])
                        log_plate = (track.best_plate[0] if use_track
                                     else output["plate_text"])
                        log_conf = (track.best_plate[1] if use_track
                                    else output.get("plate_conf", 0.0))
                        vid = logger.save(
                            frame_id=frame_id, violations=output["violations"],
                            helmet_count=output["result"].helmet_count,
                            face_count=output["result"].face_count,
                            moto_crop=output["moto_crop"], plate_crop=output["plate_crop"],
                            plate_text=log_plate, moto_idx=moto_idx,
                            valid_helmet_count=output["result"].valid_helmet_count,
                            unhelmeted_count=output["result"].unhelmeted_count,
                            plate_conf=log_conf)
                        rows.append({"id": vid, "frame": frame_id,
                                     "violations": output["violations"],
                                     "plate": log_plate})
                _counter(annotated, frame_id)
                if writer is not None:
                    writer.write(annotated)
        finally:
            cap.release()
            if writer is not None:
                writer.release()
        counts: dict = {}
        for r in rows:
            for v in r["violations"]:
                counts[v] = counts.get(v, 0) + 1
        return {"camera_id": camera_id, "model_version": model_version,
                "frames_processed": processed,
                "bikes_seen": sum(1 for _ in tracks),
                "violation_rows": len(rows), "by_type": counts,
                "violations": rows[:500],
                "annotated_video": out_rel if writer is not None or _os.path.exists(out_rel) else None,
                "elapsed_s": round(_time.time() - elapsed0, 1)}
