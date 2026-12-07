"""
detect.py
=========
Entry point for the Two-Wheeler Traffic Violation Detector
(single Indian-traffic model: bike | numberplate | triple riding |
 using mobile | with helmet | without helmet).

This script is intentionally thin. It only:
  1. Parses CLI arguments
  2. Loads the model
  3. Calls the shared :mod:`detection.runner` frame loop
  4. Prints the summary / writes profile.json

Usage
-----
  python detect.py --model training/runs/detect/indian-model-2v640/best.pt \
      --source input-video.mp4

  python detect.py --model <path> --source 0 --show
"""
import sys
sys.path.insert(0, 'training')
from arch.custom_modules import register_custom_modules
register_custom_modules()
import argparse
import json
import os

import cv2

from detection.model_inference   import Models
from detection.runner            import RunnerConfig, probe_source, run_video
from detection.orphans           import (  # re-exported for compatibility
    _centre_inside, _orphan_bike_box, find_orphans,
)
from detection.tracker           import (  # re-exported for compatibility
    BikeTrack, match_tracks,
)
from utils.ocr_utils            import ensure_ocr_engines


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
                   help="Tracker window: majority vote over last N frames (0 = no smoothing; tracking still assigns ids for dedup)")
    p.add_argument("--smooth_iou",   type=float, default=0.30,
                   help="Min box IoU to link a bike to its track next frame (IoU fallback)")
    p.add_argument("--smooth_missed", type=int, default=5,
                   help="Drop a track after N frames without a matching bike")
    p.add_argument("--tracker", default="bytetrack",
                   choices=["bytetrack", "iou", "none"],
                   help="Bike tracker: ByteTrack (default), greedy IoU fallback, or none")
    p.add_argument("--no_dedup", action="store_true",
                   help="Log every violating frame instead of once per track/violation "
                        "(also forces immediate logging)")
    p.add_argument("--log_mode", default="deferred",
                   choices=["deferred", "immediate"],
                   help="deferred: wait for a readable plate, then log the nearest "
                        "violating frame; immediate: log the first violating frame")
    p.add_argument("--plate_log_conf", type=float, default=0.50,
                   help="Minimum plate confidence required to release a deferred violation")
    p.add_argument("--pending_ocr_every", type=int, default=2,
                   help="OCR every N source frames while a violation is waiting for a plate")
    p.add_argument("--max_snapshots", type=int, default=12,
                   help="Violating frames retained per track while waiting for a plate")
    p.add_argument("--drop_no_plate", action="store_true",
                   help="At track end, drop pending violations with no readable plate "
                        "instead of writing a blank-plate row")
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

    meta = probe_source(source)

    out_video = None
    if not args.no_save_video:
        if meta["width"] <= 0 or meta["height"] <= 0:
            print("[WARN] Invalid frame size — skipping video writer.")
        else:
            out_video = os.path.join(args.output_dir, "annotated_output.mp4")

    print(f"\n{'='*60}")
    print(" STARTING DETECTION (Indian-traffic single model)")
    print(f"  Source     : {source}")
    print(f"  Frames     : {meta['total_frames']}  |  FPS: {meta['fps']:.1f}")
    print(f"  Frame skip : {args.frame_skip}")
    print(f"  Night      : {args.night} (thresh {args.night_thresh}) dehaze={args.dehaze}")
    defer_logging = args.log_mode == "deferred" and not args.no_dedup
    print(f"  Tracker    : {args.tracker} | dedup={not args.no_dedup} "
          f"| logging={'deferred' if defer_logging else 'immediate'}")
    print(f"  Plate gate : release>={args.plate_log_conf:.2f} "
          f"| pending OCR every {args.pending_ocr_every}f "
          f"| drop_unplated={args.drop_no_plate}")
    print(f"  imgsz      : {args.imgsz} | bike {args.conf} helmet {args.conf_helmet} "
          f"nohelmet {args.conf_nohelmet} triple {args.conf_triple} plate {args.conf_plate}")
    print(f"  Fallback   : empty frames retried at conf="
          f"{(args.conf_low if args.conf_low is not None else max(0.05, args.conf * 0.4)):.2f}")
    print(f"  Output     : {args.output_dir}")
    print(f"{'='*60}\n")

    cfg = RunnerConfig(
        frame_skip=args.frame_skip,
        max_frames=None,
        conf_low=args.conf_low,
        low_merge=args.low_merge,
        no_orphans=args.no_orphans,
        orphan_conf=args.orphan_conf,
        smooth_window=args.smooth_window,
        smooth_iou=args.smooth_iou,
        smooth_missed=args.smooth_missed,
        tracker=args.tracker,
        ocr_gpu=args.ocr_gpu,
        ocr_every=args.ocr_every,
        crop_imgsz=args.crop_imgsz,
        crop_skip_frac=args.crop_skip_frac,
        plate_gate=not args.no_plate_gate,
        night=args.night,
        night_thresh=args.night_thresh,
        dehaze=args.dehaze,
        debug=args.debug,
        dedup=not args.no_dedup,
        defer_logging=defer_logging,
        plate_log_conf=args.plate_log_conf,
        pending_ocr_every=max(1, args.pending_ocr_every),
        max_snapshots=max(1, args.max_snapshots),
        drop_no_plate=args.drop_no_plate,
        show=args.show,
        model_version=args.model_version,
        camera_id=args.camera_id,
    )

    try:
        summary = run_video(
            source, models, logger=logger, config=cfg, output_path=out_video)
    finally:
        # destroyAllWindows crashes on headless Linux (Colab) — only with GUI
        if args.show:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    elapsed = summary["elapsed_s"]
    processed = summary["frames_processed"]
    prof = summary["prof"]

    print(f"\n{'='*60}")
    print(f" DONE")
    print(f"  Frames processed : {processed} (night-flagged {summary['night_frames']})")
    print(f"  Time elapsed     : {elapsed:.1f}s  ({summary['fps']:.1f} fps)")
    print(f"  Tracker          : {summary['tracker_mode']} | tracks {summary['tracks_seen']}")
    print(f"  Violation rows   : {len(summary['rows'])} "
          f"(with plate {summary.get('rows_with_plate', 0)}, "
          f"blank {summary.get('rows_blank', 0)}, "
          f"mode={'deferred' if summary.get('deferred_logging') else 'immediate'})")
    print(f"  Results saved to : {args.output_dir}/")
    if args.profile:
        other = (elapsed - prof["detect_all"] - prof["orphans"]
                 - prof["process"] - prof["write"])
        ocr = summary["ocr"]
        print("  ── profile (seconds) ──")
        print(f"  frames             : {prof['frames']}")
        print(f"  detect_all (YOLO)  : {prof['detect_all']:.1f}")
        print(f"  find_orphans       : {prof['orphans']:.1f}")
        print(f"  process(crop+OCR)  : {prof['process']:.1f}")
        print(f"  video write        : {prof['write']:.1f}")
        print(f"  other (decode/etc) : {other:.1f}")
        print(f"  OCR calls={ocr['read_calls']} ok={ocr['ok']} "
              f"secs={ocr['read_secs']:.1f} "
              f"paddle={ocr['paddle_calls']} "
              f"parseq_batches={ocr['parseq_calls']} "
              f"parseq_imgs={ocr['parseq_images']}")
        try:
            rec = {
                "elapsed_s": round(elapsed, 2),
                "frames": prof["frames"],
                "detect_all_s": round(prof["detect_all"], 2),
                "orphans_s": round(prof["orphans"], 2),
                "process_s": round(prof["process"], 2),
                "write_s": round(prof["write"], 2),
                "other_s": round(other, 2),
                "ocr": ocr,
            }
            with open(os.path.join(args.output_dir, "profile.json"), "w") as _f:
                json.dump(rec, _f, indent=2)
            print(f"  profile written  : {args.output_dir}/profile.json")
        except Exception:
            pass
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
