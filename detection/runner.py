"""Shared video-inference loop for the CLI and the backend upload endpoint.

Both ``detect.py`` and ``backend/infer.py`` used to carry near-identical copies
of this loop. Keeping one implementation means tracker, OCR-throttling and
dedup changes land everywhere at once.

The runner owns frame decoding, night enhancement, detection, orphan recovery,
tracking, per-bike pipeline calls, once-per-track dedup and optional video
writing. Callers supply the model + logger and receive a JSON-safe summary.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import cv2

from detection.model_inference import Models
from detection.motorcycle_pipeline import process_motorcycle
from detection.orphans import find_orphans
from detection.tracker import TrackManager
from utils.box_utils import iou as _box_iou, pad_box
from utils.draw_utils import draw_frame_counter
from utils.night import dehaze_lite, enhance_frame, is_night
from utils.ocr_utils import OCR_STATS, read_plate_checked
from utils.plate_utils import pick_associated_plate, plate_geometry_ok


@dataclass
class RunnerConfig:
    """Options shared by the CLI and backend upload paths."""

    frame_skip: int = 1
    max_frames: int | None = None
    conf_low: float | None = None
    low_merge: bool = False
    no_orphans: bool = False
    orphan_conf: float = 0.45
    smooth_window: int = 5
    smooth_iou: float = 0.30
    smooth_missed: int = 5
    tracker: str = "bytetrack"          # bytetrack | iou | none
    ocr_gpu: bool = False
    ocr_every: int = 10
    ocr_lock: bool = True
    crop_imgsz: int | None = None
    crop_skip_frac: float = 0.18
    plate_gate: bool = True
    night: str = "auto"                 # auto | on | off
    night_thresh: float = 60.0
    dehaze: bool = False
    debug: bool = False
    dedup: bool = True
    # Hold tracked evidence until the bike leaves or the source ends.
    defer_logging: bool = True
    plate_log_conf: float = 0.50
    pending_ocr_every: int = 2
    max_snapshots: int = 12
    drop_no_plate: bool = False
    show: bool = False
    model_version: str = "indian-1"
    camera_id: int | None = 1


def probe_source(source):
    """Read basic video metadata without starting the pipeline."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")
    try:
        return {
            "fps": cap.get(cv2.CAP_PROP_FPS) or 25.0,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
    finally:
        cap.release()


def _make_snapshot(frame_id, moto_idx, output):
    """Capture everything needed to emit a deferred violation row later."""
    result = output["result"]
    crop = output.get("moto_crop")
    jpeg = None
    if crop is not None and crop.size:
        ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 97])
        if ok:
            jpeg = encoded
    return {
        "frame": frame_id,
        "moto_idx": moto_idx,
        "violations": list(output["violations"]),
        "helmet_count": result.helmet_count,
        "face_count": result.face_count,
        "valid_helmet_count": result.valid_helmet_count,
        "unhelmeted_count": result.unhelmeted_count,
        # Keeping decoded crops for several tracks can exhaust RAM on 4K clips.
        "moto_jpeg": jpeg,
        "moto_crop": crop if jpeg is None else None,
        "plate_crop": output.get("plate_crop"),
        "plate_text": output.get("plate_text", ""),
        "plate_conf": output.get("plate_conf", 0.0),
    }


def _read_tracked_plate(frame, moto_box, plates, cfg):
    """Read an associated plate after a violation is no longer visible."""
    candidates = [d for d in plates if not cfg.plate_gate or plate_geometry_ok(d.box)[0]]
    idx, _ = pick_associated_plate([(d.box, d.conf) for d in candidates],
                                   moto_box, min_containment=0.35)
    if idx < 0:
        return None
    plate = candidates[idx]
    x1, y1, x2, y2 = pad_box(plate.box, *frame.shape[:2], pad=0.05)
    crop = frame[y1:y2, x1:x2].copy()
    if not crop.size:
        return None
    text, conf, _, reason = read_plate_checked(crop, gpu=cfg.ocr_gpu, gate=cfg.plate_gate)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return (text if reason == "ok" or not cfg.plate_gate else "", conf, sharpness, crop)


def _save_snapshot(logger, cfg, snapshot, violations, plate_text, plate_conf,
                   plate_crop, track_id, rows, track_rows):
    """Write one deferred row from a stored violating snapshot."""
    moto_crop = snapshot["moto_crop"]
    if snapshot.get("moto_jpeg") is not None:
        moto_crop = cv2.imdecode(snapshot["moto_jpeg"], cv2.IMREAD_COLOR)
    vid = logger.save(
        frame_id=snapshot["frame"],
        violations=violations,
        helmet_count=snapshot["helmet_count"],
        face_count=snapshot["face_count"],
        moto_crop=moto_crop,
        plate_crop=plate_crop if plate_text else snapshot.get("plate_crop"),
        plate_text=plate_text,
        moto_idx=snapshot.get("moto_idx", 0),
        track_id=track_id,
        valid_helmet_count=snapshot["valid_helmet_count"],
        unhelmeted_count=snapshot["unhelmeted_count"],
        plate_conf=plate_conf,
        model_version=cfg.model_version,
        camera_id=cfg.camera_id,
    )
    row = {
        "id": vid,
        "frame": snapshot["frame"],
        "track_id": track_id,
        "violations": list(violations),
        "plate": plate_text,
    }
    rows.append(row)
    if track_id is not None:
        track_rows.setdefault(track_id, []).append(row)
    return row


def _emit_track(track, cfg, logger, rows, track_rows, track_plate,
                allow_blank: bool, final: bool = False) -> int:
    """Emit pending violations once a plate exists (or at track end)."""
    if track is None or track.flushed:
        return 0
    if final and track.observations <= 2:
        track.pending_types.update(track.observed_types)
    pending = track.pending()
    if not pending:
        if final:
            track.flushed = True
        return 0

    text, conf, plate_frame, plate_crop = track.loggable_plate(
        cfg.plate_log_conf)
    if not text and not allow_blank:
        if final:
            track.flushed = True
        return 0

    # Group each violation type with the violating frame closest to the
    # plate read. Types that occur on the same frame share one row.
    groups = {}
    for violation in sorted(pending):
        snap = track.nearest_snapshot(violation, plate_frame)
        if snap is None:
            continue
        bucket = groups.setdefault(
            int(snap["frame"]), {"snap": snap, "violations": []})
        bucket["violations"].append(violation)

    emitted = 0
    for bucket in groups.values():
        viols = [v for v in bucket["violations"] if v not in track.logged]
        if not viols:
            continue
        _save_snapshot(
            logger, cfg, bucket["snap"], viols, text, conf, plate_crop,
            track.track_id, rows, track_rows)
        track.mark_logged(viols)
        if text and track.track_id is not None:
            track_plate[track.track_id] = text
        emitted += len(viols)

    if final:
        track.flushed = True
    return emitted


def _open_writer(output_path, fps, frame_skip, fw, fh):
    if not output_path or fw <= 0 or fh <= 0:
        return None
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    writer = cv2.VideoWriter(
        output_path, cv2.VideoWriter_fourcc(*"mp4v"),
        fps / max(1, frame_skip), (fw, fh))
    if not writer.isOpened():
        return None
    return writer


def run_video(source, models: Models, *, logger, config: RunnerConfig | None = None,
              output_path: str | None = None, frame_callback=None) -> dict:
    """Process a video source through the full violation pipeline.

    Args:
        source: video path or webcam index.
        models: configured :class:`Models` (thresholds are read as-is).
        logger: ``ViolationLogger`` or ``DBLogger`` with ``save(...)``.
        config: :class:`RunnerConfig`; defaults are the CLI defaults.
        output_path: annotated-video path (``None`` disables writing).
        frame_callback: optional ``fn(frame_id, annotated, processed)``.

    Returns a JSON-serializable summary (rows, counts, profile, timings).
    """
    cfg = config or RunnerConfig()
    # Per-frame diagnostics (--no_dedup) must stay immediate; deferring them
    # would silently turn the diagnostic mode back into one row per type.
    if not cfg.dedup:
        cfg.defer_logging = False
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = _open_writer(output_path, fps, cfg.frame_skip, fw, fh)

    tracker = TrackManager(
        mode=cfg.tracker, window=cfg.smooth_window,
        iou_thresh=cfg.smooth_iou, missed=cfg.smooth_missed,
        max_snapshots=cfg.max_snapshots, retain_byte_tracks=cfg.defer_logging)

    frame_id = 0
    processed = 0
    night_frames = 0
    rows: list = []
    emitted: set = set()      # (track_id, violation) already written
    track_rows: dict = {}     # track_id -> emitted row dicts (plate updates)
    track_plate: dict = {}    # track_id -> last plate written
    t0 = time.time()
    prof = {"frames": 0, "detect_all": 0.0, "orphans": 0.0,
            "process": 0.0, "write": 0.0}
    fallback_conf = (cfg.conf_low if cfg.conf_low is not None
                     else max(0.05, models.conf * 0.4))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_id += 1
            if frame_id % max(1, cfg.frame_skip) != 0:
                continue
            processed += 1
            if cfg.max_frames and processed > cfg.max_frames:
                break

            # ── Night/adverse-weather enhance (D23): gated, fail-open ───────
            if is_night(frame, cfg.night_thresh):
                night_frames += 1
            frame = enhance_frame(frame, mode=cfg.night, thresh=cfg.night_thresh)
            if cfg.dehaze:
                frame = dehaze_lite(frame)

            # ── Step 1: ONE full-frame pass for every class ────────────────
            _t = time.perf_counter()
            prof["frames"] += 1
            full = models.detect_all(frame)
            moto_dets = full["bikes"]
            if not moto_dets:
                full_low = models.detect_all(frame, bike_conf=fallback_conf)
                moto_dets = full_low["bikes"]
                if moto_dets:
                    # Keep the low-conf bikes but retain the cleaner
                    # head/plate sets where available (fewer ghosts).
                    for k in ("helmets", "nohelmets", "triples", "mobiles", "plates"):
                        if not full_low.get(k) and full.get(k):
                            full_low[k] = full[k]
                    full = full_low
            elif cfg.low_merge:
                # Front-view bikes often fire weakly: merge extra low-conf
                # bikes that don't overlap normal ones.
                extra = models.detect_all(frame, bike_conf=fallback_conf)["bikes"]
                mine = [d.box for d in moto_dets]
                for d in extra:
                    try:
                        ov = max((_box_iou(d.box, b) for b in mine), default=0.0)
                    except Exception:
                        ov = 0.0
                    if ov < 0.30:
                        moto_dets.append(d)
                        mine.append(d.box)
            prof["detect_all"] += time.perf_counter() - _t

            # ── Orphan recovery ────────────────────────────────────────────
            _t = time.perf_counter()
            if cfg.no_orphans:
                orphan_boxes = []
            else:
                orphan_boxes = find_orphans(
                    full, moto_dets, fw, fh, conf_min=cfg.orphan_conf)
            prof["orphans"] += time.perf_counter() - _t
            all_bikes = [(d.box, False) for d in moto_dets] + [
                (b, True) for b in orphan_boxes]

            # ── Tracking (ByteTrack / IoU fallback) ────────────────────────
            boxes_only = [b for b, _ in all_bikes]
            confs = [getattr(d, "conf", 0.5) for d in moto_dets] + [
                0.50 for _ in orphan_boxes]
            matched = tracker.update(boxes_only, confs, frame_id)

            # Tracks that just expired may still hold an unplated violation.
            if cfg.defer_logging:
                for retired in tracker.pop_retired():
                    _emit_track(retired, cfg, logger, rows, track_rows,
                                track_plate, allow_blank=not cfg.drop_no_plate,
                                final=True)

            annotated = frame.copy()
            for moto_idx, (moto_box, _is_orphan) in enumerate(all_bikes):
                track = matched.get(moto_idx)
                deferred_track = cfg.defer_logging and track is not None
                legacy_track = track is not None and not deferred_track
                smoothed = track.verdict() if legacy_track else None
                carry = track.get_carry() if legacy_track else None
                # A pending violation gets a faster OCR cadence so a bike
                # that crosses in only a few frames can still be plated.
                ocr_every = cfg.ocr_every
                if deferred_track and track.needs_plate(cfg.plate_log_conf):
                    ocr_every = max(1, min(cfg.ocr_every or 1,
                                           cfg.pending_ocr_every))
                elif deferred_track and cfg.ocr_lock and ocr_every > 1 and track.plate_locked():
                    # Stable tracks still get a chance at a sharper crop.
                    ocr_every *= 3
                skip_ocr = (
                    track is not None and ocr_every > 1
                    and ((frame_id - track.last_ocr_frame) < ocr_every
                         or (legacy_track and cfg.ocr_lock and track.plate_locked())))
                if cfg.debug and track is not None:
                    print(f"[track f{frame_id} b{moto_idx} id={track.track_id}] "
                          f"hist={list(track.history)} smoothed={smoothed} "
                          f"carry_h={len(track.carry_h)} carry_n={len(track.carry_n)} "
                          f"bestplate={track.best_plate!r}")
                _t = time.perf_counter()
                output = process_motorcycle(
                    frame=frame,
                    moto_box=moto_box,
                    models=models,
                    frame_id=frame_id,
                    moto_idx=moto_idx,
                    ocr_gpu=cfg.ocr_gpu,
                    annotated_frame=annotated,
                    full_frame=full,
                    debug=cfg.debug,
                    smoothed_violations=smoothed,
                    carry_dets=carry,
                    plate_gate=cfg.plate_gate,
                    skip_ocr=skip_ocr,
                    crop_imgsz=cfg.crop_imgsz or None,
                    crop_skip_frac=cfg.crop_skip_frac,
                )
                prof["process"] += time.perf_counter() - _t

                if deferred_track:
                    raw = output["raw_violations"]
                    heads = output.get("frame_heads", {})
                    strong = set()
                    if any(d.conf >= 0.65 for d in heads.get("nohelmets", ())):
                        strong.add("No Helmet")
                    if output["result"].valid_helmet_count + output["result"].valid_nohelmet_count >= 3:
                        strong.add("Triple Riding")
                    track.observe_violations(raw, strong)
                    if raw:
                        track.add_snapshot(_make_snapshot(frame_id, moto_idx, output),
                                           confirmed=False)
                    reason = output.get("plate_reason")
                    if not skip_ocr and reason not in (None, "no_plate", "no_associated_plate", "ocr_skipped"):
                        track.last_ocr_frame = frame_id
                        track.update_plate(output["plate_text"], output["plate_conf"],
                                           output["plate_sharpness"], frame_id=frame_id,
                                           crop=output["plate_crop"])
                    elif not skip_ocr and not raw and track.pending():
                        later = _read_tracked_plate(frame, moto_box, full.get("plates", ()), cfg)
                        if later is not None:
                            text, conf, sharpness, crop = later
                            track.last_ocr_frame = frame_id
                            track.update_plate(text, conf, sharpness, frame_id=frame_id, crop=crop)
                elif legacy_track:
                    track.history.append(
                        output.get("raw_violations", output["violations"]))
                    track.refresh_carry(output.get("frame_heads", {}))
                    track.update_plate(output.get("plate_text", ""),
                                       output.get("plate_conf", 0.0),
                                       output.get("plate_sharpness", 0.0),
                                       frame_id=frame_id)
                    if not skip_ocr:
                        track.last_ocr_frame = frame_id
                    # A late sharp read should patch rows already emitted on
                    # this track (dedup logs the first violating frame).
                    best_text, best_conf = track.best_plate
                    if best_text and best_text != track_plate.get(track.track_id):
                        for ref in track_rows.get(track.track_id, []):
                            try:
                                logger.update_plate(
                                    row_id=ref.get("id"),
                                    frame_id=ref["frame"],
                                    track_id=ref["track_id"],
                                    violations=ref["violations"],
                                    plate_text=best_text,
                                    plate_conf=best_conf)
                            except Exception:
                                pass
                        track_plate[track.track_id] = best_text

                annotated = output["annotated_frame"]

                # Finalize tracked evidence on retirement or end-of-source.
                if not deferred_track and output["has_violation"]:
                    # Immediate mode (--no_dedup / old behaviour / no track).
                    log_viols = list(output["violations"])
                    tid = track.track_id if track is not None else None
                    if cfg.dedup and tid is not None:
                        log_viols = [v for v in log_viols
                                     if (tid, v) not in emitted]
                        if not log_viols:
                            continue
                    use_track = track is not None and bool(track.best_plate[0])
                    log_plate = (track.best_plate[0] if use_track
                                 else output["plate_text"])
                    log_conf = (track.best_plate[1] if use_track
                                else output.get("plate_conf", 0.0))
                    vid = logger.save(
                        frame_id=frame_id,
                        violations=log_viols,
                        helmet_count=output["result"].helmet_count,
                        face_count=output["result"].face_count,
                        moto_crop=output["moto_crop"],
                        plate_crop=output["plate_crop"],
                        plate_text=log_plate,
                        moto_idx=moto_idx,
                        track_id=tid,
                        valid_helmet_count=output["result"].valid_helmet_count,
                        unhelmeted_count=output["result"].unhelmeted_count,
                        plate_conf=log_conf,
                        model_version=cfg.model_version,
                        camera_id=cfg.camera_id,
                    )
                    if tid is not None:
                        emitted.update((tid, v) for v in log_viols)
                    if track is not None:
                        track.logged.update(log_viols)
                    row = {
                        "id": vid,
                        "frame": frame_id,
                        "track_id": tid,
                        "violations": log_viols,
                        "plate": log_plate,
                    }
                    rows.append(row)
                    if tid is not None:
                        track_rows.setdefault(tid, []).append(row)

            draw_frame_counter(annotated, frame_id)
            if writer is not None:
                _t = time.perf_counter()
                writer.write(annotated)
                prof["write"] += time.perf_counter() - _t
            if frame_callback is not None:
                frame_callback(frame_id, annotated, processed)
            if cfg.show:
                cv2.imshow("Traffic Violation Detector", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if cfg.defer_logging:
        for track in tracker.all_tracks():
            _emit_track(track, cfg, logger, rows, track_rows, track_plate,
                        allow_blank=not cfg.drop_no_plate, final=True)

    elapsed = time.time() - t0
    counts: dict = {}
    for r in rows:
        for v in r["violations"]:
            counts[v] = counts.get(v, 0) + 1
    return {
        "source": source,
        "total_frames": total,
        "fps_in": fps,
        "frames_processed": processed,
        "night_frames": night_frames,
        "elapsed_s": elapsed,
        "fps": processed / elapsed if elapsed > 0 and processed > 0 else 0.0,
        "prof": prof,
        "ocr": dict(OCR_STATS),
        "rows": rows,
        "by_type": counts,
        "rows_with_plate": sum(1 for r in rows if r.get("plate")),
        "rows_blank": sum(1 for r in rows if not r.get("plate")),
        "deferred_logging": cfg.defer_logging,
        "tracks_seen": tracker.tracks_seen(),
        "annotated_video": output_path if writer is not None else None,
        "tracker_mode": tracker.mode,
    }
