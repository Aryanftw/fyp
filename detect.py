"""
detect.py
=========
Entry point for the Two-Wheeler Traffic Violation Detector
(single Indian-traffic model: bike | numberplate | triple riding |
 using mobile | with helmet | without helmet).

This script is intentionally thin. It only:
  1. Parses CLI arguments
  2. Loads the model
  3. Drives the frame loop
  4. Delegates all real work to detection/ and utils/ modules

Usage
-----
  python detect.py --model training/runs/detect/indian_model/weights/best.pt \
      --source input-video.mp4

  python detect.py --model <path> --source 0 --show
"""
import sys
sys.path.insert(0, 'training')
from arch.custom_modules import register_custom_modules
register_custom_modules()
import argparse
import time

import cv2

from detection.model_inference   import Models, Detection
from detection.motorcycle_pipeline import process_motorcycle
from utils.box_utils            import iou as _box_iou
from utils.ocr_utils            import ensure_ocr_engines, OCR_STATS
from utils.plate_utils          import plate_consensus, is_plausible_plate
from utils.draw_utils            import draw_box, draw_frame_counter, COLORS
from utils.night                 import enhance_frame, dehaze_lite, is_night
# Logger imported lazily in main() (CSV ViolationLogger vs backend DBLogger).
from collections import deque


def _centre_inside(box, outer):
    """True if box centre lies inside outer (both xyxy)."""
    x1, y1, x2, y2 = box
    ox1, oy1, ox2, oy2 = outer
    return ox1 <= (x1 + x2) / 2 <= ox2 and oy1 <= (y1 + y2) / 2 <= oy2


def _orphan_bike_box(head_box, frame_w, frame_h, below_ratio: float = 2.2,
                     side_pad: float = 0.6):
    """Synthesize a bike box under an orphan head box (bike detector missed).

    Heads sit ~top-third of a bike: expand sideways and extend downward so
    the crop still contains the bike body + plate for the pipeline + OCR.
    """
    x1, y1, x2, y2 = (int(v) for v in head_box)
    hw = max(8, x2 - x1)
    hh = max(8, y2 - y1)
    nx1 = max(0, int(x1 - hw * side_pad))
    nx2 = min(frame_w, int(x2 + hw * side_pad))
    ny1 = max(0, int(y1 - hh * 0.5))
    ny2 = min(frame_h, int(y2 + hh * below_ratio))
    if nx2 - nx1 < 16 or ny2 - ny1 < 16:
        return None
    return (nx1, ny1, nx2, ny2)


def find_orphans(full, moto_dets, frame_w, frame_h, max_orphans: int = 5,
                 conf_min: float = 0.45):
    """Heads/triples with no parent bike — the old pipeline dropped these.

    Returns synthetic bike boxes (capped) so a missed bike no longer means
    a missed No-Helmet / Triple-Riding violation.

    Pedestrian guard: a lone walking person's head also looks "orphaned", so
    head-seeded orphans require conf >= conf_min (pedestrian heads usually
    fire weaker than rider heads at the same size). Triple-seeded orphans
    are whole-bike evidence and skip this floor (still gated downstream by
    the head-count + 0.90 confirmation). Pass conf_min=1.0 (or --no_orphans)
    to disable head-seeded orphans entirely on pedestrian-heavy scenes.
    """
    bike_boxes = [d.box for d in moto_dets]
    orphans = []
    candidates = list(full.get("nohelmets", [])) + list(full.get("helmets", []))
    for d in candidates:
        if d.conf < conf_min:
            continue
        if any(_centre_inside(d.box, b) for b in bike_boxes):
            continue
        if any(_centre_inside(d.box, o) for o in orphans):
            continue  # same rider cluster
        ob = _orphan_bike_box(d.box, frame_w, frame_h)
        if ob:
            orphans.append(ob)
        if len(orphans) >= max_orphans:
            break
    # Whole-bike triple boxes with no parent bike stand on their own.
    if len(orphans) < max_orphans:
        for d in full.get("triples", []):
            if any(_centre_inside(d.box, b) for b in bike_boxes):
                continue
            if any(_centre_inside(d.box, o) for o in orphans):
                continue
            orphans.append(d.box)
            if len(orphans) >= max_orphans:
                break
    return orphans


class BikeTrack:
    """Minimal per-bike tracker for violation smoothing.

    Bikes are matched frame-to-frame by box IoU (greedy). Each track keeps a
    sliding window of the last N raw per-frame violation sets; the displayed
    verdict is the strict-majority vote. This hides single-frame flicker
    (helmet↔nohelmet flips, 2-6 frame detection gaps) without any learned
    tracker. New tracks (< 2 frames of history) show the raw verdict so
    onset stays responsive.
    """

    def __init__(self, box, window: int):
        self.box = box
        self.history: deque = deque(maxlen=window)
        self.missed = 0
        # Carry-forward head boxes: [(box, conf, age)] in FRAME coords.
        # Refresh on fresh detection, age out after CARRY_MAX_AGE gap frames.
        self.carry_h: list = []
        self.carry_n: list = []
        # Best plate read seen on this track: (text, conf). Per-frame OCR
        # flickers ('4696' → '464696' → ''); the logged row carries the
        # best-so-far so one sharp frame rescues blurry neighbours.
        self.best_plate: tuple = ("", 0.0)
        # Raw per-frame reads feed a consensus vote (P0): exact majority wins,
        # otherwise Levenshtein clustering; sharp frames weigh more. This is
        # more robust than "keep the longest string", which favoured logos.
        self.plate_reads: list = []
        # Last source-frame index on which OCR actually ran (throttling).
        self.last_ocr_frame: int = -10 ** 9

    def update_plate(self, text: str, conf: float, sharpness: float = 0.0):
        """Append this frame's read and recompute the consensus best plate."""
        if not text:
            return
        self.plate_reads.append({
            "text": text,
            "conf": float(conf or 0.0),
            "sharpness": float(sharpness or 0.0),
        })
        if len(self.plate_reads) > 30:      # bounded memory on long tracks
            self.plate_reads = self.plate_reads[-30:]
        best_text, best_conf = plate_consensus(self.plate_reads)
        if best_text:
            self.best_plate = (best_text, float(best_conf))

    def plate_locked(self, min_reads: int = 3, min_conf: float = 0.82) -> bool:
        """True once this track has a stable, plausible plate.

        Once locked, further OCR attempts are skipped: the plate is already
        known and re-reading it 30+ times per clip is the dominant CPU cost.
        Requires several agreeing reads so a one-off high-confidence misread
        can't lock the track.
        """
        text, conf = self.best_plate
        return (len(self.plate_reads) >= min_reads
                and bool(text) and conf >= min_conf
                and is_plausible_plate(text))

    CARRY_MAX_AGE = 3
    CARRY_DECAY = 0.90

    def get_carry(self):
        """Recent head boxes as frame-coord Detections (conf-decayed by age).

        Ages the store by one frame; drops items older than CARRY_MAX_AGE.
        """
        out = {"helmets": [], "nohelmets": []}
        for key, attr in (("helmets", "carry_h"), ("nohelmets", "carry_n")):
            kept = []
            for box, conf, age in getattr(self, attr):
                age += 1
                if age > self.CARRY_MAX_AGE:
                    continue
                kept.append((box, conf, age))
                cls = "with helmet" if key == "helmets" else "without helmet"
                out[key].append(Detection(
                    cls=cls, conf=conf * (self.CARRY_DECAY ** age), box=box))
            setattr(self, attr, kept)
        return out

    def refresh_carry(self, frame_heads: dict):
        """Replace carry with fresh dets (age 0); keep aging gaps untouched."""
        fresh = frame_heads.get("helmets", [])
        if fresh:
            self.carry_h = [(d.box, d.conf, 0) for d in fresh]
        fresh = frame_heads.get("nohelmets", [])
        if fresh:
            self.carry_n = [(d.box, d.conf, 0) for d in fresh]

    def verdict(self):
        if len(self.history) < 2:
            return None  # too young — caller shows raw
        counts: dict = {}
        for vs in self.history:
            for v in vs:
                counts[v] = counts.get(v, 0) + 1
        n = len(self.history)
        return sorted([v for v, c in counts.items() if c * 2 > n])


def match_tracks(tracks: list, boxes: list, iou_thresh: float = 0.30):
    """Greedy IoU matching: returns {box_idx: track} + list of unmatched box idx."""
    assigned_t, matched_b = {}, set()
    order = sorted(range(len(boxes)),
                   key=lambda i: (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]),
                   reverse=True)  # big boxes pick first (stable anchors)
    for i in order:
        best, best_ov = None, iou_thresh
        for t in tracks:
            if t in assigned_t.values():
                continue
            try:
                ov = _box_iou(boxes[i], t.box)
            except Exception:
                ov = 0.0
            if ov > best_ov:
                best, best_ov = t, ov
        if best is not None:
            assigned_t[i] = best
            matched_b.add(i)
    return assigned_t, [i for i in range(len(boxes)) if i not in matched_b]


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Two-Wheeler Traffic Rule Violation Detector (Indian-traffic model)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model",        required=True,
                   help="Path to trained Indian-traffic YOLO weights (.pt)")
    p.add_argument("--source",       required=True,
                   help="Video file path or webcam index (e.g. 0)")
    p.add_argument("--output_dir",   default="output",
                   help="Directory for results")
    p.add_argument("--conf",         type=float, default=0.35,
                   help="Bike detection confidence (default: 0.35 — F1 peak, val-2)")
    p.add_argument("--conf_helmet",  type=float, default=0.30,
                   help="With-helmet confidence inside crop (default: 0.30 — lowered for video recall, ghosts eaten by tracker)")
    p.add_argument("--conf_nohelmet", type=float, default=0.28,
                   help="Without-helmet confidence inside crop (default: 0.28 — lowered for video recall, ghosts eaten by tracker)")
    p.add_argument("--conf_triple",  type=float, default=0.30,
                   help="Triple-riding confidence inside crop (default: 0.30 — F1 peak, val-2)")
    p.add_argument("--conf_mobile",  type=float, default=1.0,
                   help="Mobile-use confidence (default 1.0 = OFF, out of scope D27)")
    p.add_argument("--conf_plate",   type=float, default=0.34,
                   help="Plate confidence inside crop (default: 0.34 — F1 peak, val-2)")
    p.add_argument("--frame_skip",   type=int,   default=1,
                   help="Process every Nth frame  (1 = every frame)")
    p.add_argument("--show",         action="store_true",
                   help="Display live preview window")
    p.add_argument("--no_save_video",action="store_true",
                   help="Skip writing annotated output video")
    p.add_argument("--ocr_gpu",      action="store_true",
                   help="Use GPU for OCR (PaddleOCR + PARSeq)")
    p.add_argument("--use_db",       action="store_true",
                   help="Log to backend DB (DBLogger) instead of CSV ViolationLogger")
    p.add_argument("--camera_id",    type=int, default=1,
                   help="Camera id stored with DB violations")
    p.add_argument("--model_version", default="indian-1",
                   help="Model version tag stored with DB violations")
    p.add_argument("--night", default="auto", choices=["auto", "on", "off"],
                   help="Night enhancement: auto (brightness-gated), on, off (D23)")
    p.add_argument("--dehaze", action="store_true",
                   help="Apply lite fog/rain lift after night enhance")
    p.add_argument("--night_thresh", type=float, default=60.0,
                   help="V-channel mean below which a frame counts as night")
    p.add_argument("--imgsz",        type=int, default=832,
                   help="Inference image size (default 832 — train was 640, 832 recovers small video objects)")
    p.add_argument("--profile",      action="store_true",
                   help="Print per-stage timing + OCR call counts at the end")
    p.add_argument("--debug",        action="store_true",
                   help="Print per-bike detections (conf, box, width-ratio) + valid counts")
    p.add_argument("--smooth_window", type=int, default=5,
                   help="Tracker window: majority vote over last N frames (0 = off)")
    p.add_argument("--smooth_iou",   type=float, default=0.30,
                   help="Min box IoU to link a bike to its track next frame")
    p.add_argument("--smooth_missed", type=int, default=5,
                   help="Drop a track after N frames without a matching bike")
    p.add_argument("--ocr_every", type=int, default=10,
                   help="Re-run OCR on a tracked bike at most every N source frames "
                        "(0/1 = every frame). Bounds OCR cost even when plates are unreadable.")
    p.add_argument("--crop_imgsz", type=int, default=None,
                   help="YOLO input size for per-bike crop passes (default: --imgsz). "
                        "e.g. 640 is faster; full-frame pass still uses --imgsz.")
    p.add_argument("--crop_skip_frac", type=float, default=0.18,
                   help="Skip the per-bike crop YOLO pass when the bike's short side is "
                        ">= this fraction of the frame's short side (0 = always run it).")
    p.add_argument("--no_plate_gate", action="store_true",
                   help="Disable the plate quality gate (colour/geometry/plausibility). "
                        "By default non-plate crops (logos, too-small boxes) are rejected before OCR.")
    p.add_argument("--no_orphans",    action="store_true",
                   help="Disable synthetic orphan bikes (use on pedestrian-heavy scenes: walkers' heads seed fake bikes → fake No-Helmet)")
    p.add_argument("--orphan_conf",  type=float, default=0.45,
                   help="Min head conf to seed an orphan bike (default 0.45 — pedestrian heads usually fire weaker)")
    p.add_argument("--low_merge",    action="store_true",
                   help="Always merge a low-conf bike pass (catches weak front-view bikes missed at --conf); off by default to avoid ghosts")
    p.add_argument("--conf_low",     type=float, default=None,
                   help="Low bike conf for fallback/merge (default: conf*0.4, min 0.05)")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    # Report which OCR engines are importable (no model download / no crash).
    try:
        ensure_ocr_engines()
    except Exception as e:
        print(f"[OCR] engine status check skipped ({type(e).__name__}).")

    # Load the single model
    models = Models(
        model_path    = args.model,
        conf          = args.conf,
        conf_helmet   = args.conf_helmet,
        conf_nohelmet = args.conf_nohelmet,
        conf_triple   = args.conf_triple,
        conf_mobile   = args.conf_mobile,
        conf_plate    = args.conf_plate,
        imgsz         = args.imgsz,
    )

    # Set up logger / output directories (CSV default, DB with --use_db, no Docker)
    if args.use_db:
        from backend.dblogger import DBLogger
        logger = DBLogger(camera_id=args.camera_id, model_version=args.model_version)
    else:
        from utils.logger import ViolationLogger
        logger = ViolationLogger(output_dir=args.output_dir)

    # Open video source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fw    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Optional video writer
    writer = None
    if not args.no_save_video:
        import os
        if fw <= 0 or fh <= 0:
            print("[WARN] Invalid frame size — skipping video writer.")
        else:
            out_path = os.path.join(args.output_dir, "annotated_output.mp4")
            fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
            out_fps  = fps / max(1, args.frame_skip)
            writer   = cv2.VideoWriter(out_path, fourcc, out_fps, (fw, fh))
            if not writer.isOpened():
                print("[WARN] VideoWriter failed — continuing without saving video.")
                writer = None

    print(f"\n{'='*60}")
    print(" STARTING DETECTION (Indian-traffic single model)")
    print(f"  Source     : {source}")
    print(f"  Frames     : {total}  |  FPS: {fps:.1f}")
    print(f"  Frame skip : {args.frame_skip}")
    print(f"  Night      : {args.night} (thresh {args.night_thresh}) dehaze={args.dehaze}")
    print(f"  imgsz      : {args.imgsz} | bike {args.conf} helmet {args.conf_helmet} "
          f"nohelmet {args.conf_nohelmet} triple {args.conf_triple} plate {args.conf_plate}")
    print(f"  Fallback   : empty frames retried at conf={max(0.05, args.conf * 0.4):.2f}")
    print(f"  Output     : {args.output_dir}")
    print(f"{'='*60}\n")

    frame_id  = 0
    processed = 0
    night_frames = 0
    tracks: list = []  # BikeTrack list for violation smoothing
    t0        = time.time()
    prof = {"frames": 0, "detect_all": 0.0, "orphans": 0.0,
            "process": 0.0, "write": 0.0}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        if frame_id % args.frame_skip != 0:
            continue
        processed += 1

        # ── Night/adverse-weather enhance (D23): gated, fail-open ──────────
        night = is_night(frame, args.night_thresh)
        if night:
            night_frames += 1
        frame = enhance_frame(frame, mode=args.night, thresh=args.night_thresh)
        if args.dehaze:
            frame = dehaze_lite(frame)

        # ── Step 1: ONE full-frame pass for every class (cascade-breaker) ───
        # Old code ran detect_bikes() then a second low-conf retry (2 passes)
        # and dropped all helmet/plate evidence when the bike was missed.
        # detect_all() runs once; heads/plates/triples survive in `full`
        # and are merged per-bike + used for orphan recovery below.
        _t = time.perf_counter()
        prof["frames"] += 1
        full = models.detect_all(frame)
        moto_dets = full["bikes"]
        fallback_conf = args.conf_low if args.conf_low is not None else max(0.05, args.conf * 0.4)
        if not moto_dets:
            full_low = models.detect_all(frame, bike_conf=fallback_conf)
            moto_dets = full_low["bikes"]
            if moto_dets:
                # Keep the low-conf bikes but retain the cleaner head/plate
                # sets where available (fewer ghosts).
                for k in ("helmets", "nohelmets", "triples", "mobiles", "plates"):
                    if not full_low.get(k) and full.get(k):
                        full_low[k] = full[k]
                full = full_low
        elif args.low_merge:
            # Front-view bikes often fire weakly (rear/side-heavy training):
            # merge extra low-conf bikes that don't overlap normal ones.
            # Opt-in (ghosts on busy scenes) — use for front-camera videos.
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

        # Orphan recovery: heads/triples with no parent bike get a synthetic
        # bike box so violations aren't lost on distant/small missed bikes.
        # Disabled with --no_orphans (pedestrian-heavy scenes: walkers' lone
        # heads would otherwise seed fake bikes → fake No-Helmet rows).
        _t = time.perf_counter()
        if args.no_orphans:
            orphan_boxes = []
        else:
            orphan_boxes = find_orphans(full, moto_dets, fw, fh,
                                        conf_min=args.orphan_conf)
        prof["orphans"] += time.perf_counter() - _t
        all_bikes = [(d.box, False) for d in moto_dets] + [
            (b, True) for b in orphan_boxes]

        # ── Track matching (violation smoothing) ──────────────────────────
        # Match this frame's bike boxes to existing tracks by IoU. Each
        # matched bike inherits its track's majority verdict, which rides
        # over 2-6 frame detection gaps and helmet↔nohelmet flips.
        smooth_on = args.smooth_window and args.smooth_window > 0
        matched = {}
        if smooth_on:
            boxes_only = [b for b, _ in all_bikes]
            matched, unmatched = match_tracks(tracks, boxes_only, args.smooth_iou)
            hit = set(matched.values())
            for t in tracks:
                t.missed = 0 if t in hit else t.missed + 1
            tracks = [t for t in tracks if t.missed <= args.smooth_missed]
            for i, t in matched.items():
                if t.missed > args.smooth_missed:
                    continue  # pruned — treat as new below
                t.box = boxes_only[i]
            for i in unmatched:
                t = BikeTrack(boxes_only[i], args.smooth_window)
                tracks.append(t)
                matched[i] = t
            # Drop matches pointing at pruned tracks, re-init as fresh.
            for i in [i for i, t in matched.items() if t not in tracks]:
                t = BikeTrack(boxes_only[i], args.smooth_window)
                tracks.append(t)
                matched[i] = t

        # Start with clean copy for this frame
        annotated = frame.copy()

        for moto_idx, (moto_box, is_orphan) in enumerate(all_bikes):

            # ── Steps 2–5: Full pipeline for this bike ──────────────────────
            # Pass clean `frame` for detection/crop/OCR and `annotated`
            # as the draw canvas so boxes stack without feedback.
            track = matched.get(moto_idx) if smooth_on else None
            smoothed = track.verdict() if track is not None else None
            carry = track.get_carry() if track is not None else None
            # Throttle OCR per track: attempts are capped regardless of whether
            # a valid plate was found, otherwise a never-readable plate re-runs
            # OCR on every frame (the dominant cost on long clips).
            skip_ocr = (track is not None and args.ocr_every > 1
                        and ((frame_id - track.last_ocr_frame) < args.ocr_every
                             or track.plate_locked()))
            if args.debug and track is not None:
                print(f"[track f{frame_id} b{moto_idx}] "
                      f"hist={list(track.history)} smoothed={smoothed} "
                      f"carry_h={len(track.carry_h)} carry_n={len(track.carry_n)} "
                      f"bestplate={track.best_plate!r}")
            _t = time.perf_counter()
            output = process_motorcycle(
                frame      = frame,
                moto_box   = moto_box,
                models     = models,
                frame_id   = frame_id,
                moto_idx   = moto_idx,
                ocr_gpu    = args.ocr_gpu,
                annotated_frame = annotated,
                full_frame = full,
                debug = args.debug,
                smoothed_violations = smoothed,
                carry_dets = carry,
                plate_gate = not args.no_plate_gate,
                skip_ocr   = skip_ocr,
                crop_imgsz = args.crop_imgsz or None,
                crop_skip_frac = args.crop_skip_frac,
            )
            prof["process"] += time.perf_counter() - _t
            if track is not None:
                track.history.append(output.get("raw_violations", output["violations"]))
                track.refresh_carry(output.get("frame_heads", {}))
                track.update_plate(output.get("plate_text", ""),
                                   output.get("plate_conf", 0.0),
                                   output.get("plate_sharpness", 0.0))
                if not skip_ocr:
                    track.last_ocr_frame = frame_id

            annotated = output["annotated_frame"]

            # ── Step 6: Save violation data ─────────────────────────────────
            # Logged plate = track's best-so-far read (one sharp frame rescues
            # blurry neighbours); the box label keeps this frame's own read.
            if output["has_violation"]:
                use_track = track is not None and bool(track.best_plate[0])
                log_plate = track.best_plate[0] if use_track else output["plate_text"]
                log_conf = (track.best_plate[1] if use_track
                            else output.get("plate_conf", 0.0))
                logger.save(
                    frame_id     = frame_id,
                    violations   = output["violations"],
                    helmet_count = output["result"].helmet_count,
                    face_count   = output["result"].face_count,
                    moto_crop    = output["moto_crop"],
                    plate_crop   = output["plate_crop"],
                    plate_text   = log_plate,
                    moto_idx     = moto_idx,
                    valid_helmet_count = output["result"].valid_helmet_count,
                    unhelmeted_count   = output["result"].unhelmeted_count,
                    plate_conf   = log_conf,
                    model_version = args.model_version,
                    camera_id    = args.camera_id,
                )

        draw_frame_counter(annotated, frame_id)

        if writer:
            _t = time.perf_counter()
            writer.write(annotated)
            prof["write"] += time.perf_counter() - _t

        if args.show:
            cv2.imshow("Traffic Violation Detector", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] Stopped by user.")
                break

    # ── Cleanup ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    cap.release()
    if writer:
        writer.release()
    # destroyAllWindows crashes on headless Linux (Colab) — only call with GUI
    if args.show:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    print(f"\n{'='*60}")
    print(f" DONE")
    print(f"  Frames processed : {processed} (night-flagged {night_frames})")
    fps_out = processed / elapsed if elapsed > 0 and processed > 0 else 0.0
    print(f"  Time elapsed     : {elapsed:.1f}s  ({fps_out:.1f} fps)")
    print(f"  Results saved to : {args.output_dir}/")
    if args.profile:
        other = (elapsed - prof["detect_all"] - prof["orphans"]
                 - prof["process"] - prof["write"])
        print("  ── profile (seconds) ──")
        print(f"  frames             : {prof['frames']}")
        print(f"  detect_all (YOLO)  : {prof['detect_all']:.1f}")
        print(f"  find_orphans       : {prof['orphans']:.1f}")
        print(f"  process(crop+OCR)  : {prof['process']:.1f}")
        print(f"  video write        : {prof['write']:.1f}")
        print(f"  other (decode/etc) : {other:.1f}")
        print(f"  OCR calls={OCR_STATS['read_calls']} ok={OCR_STATS['ok']} "
              f"secs={OCR_STATS['read_secs']:.1f} "
              f"paddle={OCR_STATS['paddle_calls']} "
              f"parseq_batches={OCR_STATS['parseq_calls']} "
              f"parseq_imgs={OCR_STATS['parseq_images']}")
        try:
            import json as _json
            rec = {
                "elapsed_s": round(elapsed, 2),
                "frames": prof["frames"],
                "detect_all_s": round(prof["detect_all"], 2),
                "orphans_s": round(prof["orphans"], 2),
                "process_s": round(prof["process"], 2),
                "write_s": round(prof["write"], 2),
                "other_s": round(other, 2),
                "ocr": dict(OCR_STATS),
            }
            with open(os.path.join(args.output_dir, "profile.json"), "w") as _f:
                _json.dump(rec, _f, indent=2)
            print(f"  profile written  : {args.output_dir}/profile.json")
        except Exception:
            pass
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
