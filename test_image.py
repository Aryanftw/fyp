"""
test_image.py
=============
Run the full violation detection pipeline on a single image.
Useful for quickly verifying your trained model works correctly
before running on video.

Usage
-----
  python test_image.py \
      --model training/runs/detect/indian_model/weights/best.pt \
      --image path/to/test_image.jpg

Output
------
  - Prints detections and violations to terminal
  - Saves annotated image to output/test_result.jpg
  - Opens the result in a window (press any key to close)
"""

import argparse
import sys
import os
import cv2

# Make sure training/ is on path for arch imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'training'))
from arch.custom_modules import register_custom_modules
register_custom_modules()

from detection.model_inference    import Models
from detection.motorcycle_pipeline import process_motorcycle
from utils.draw_utils              import draw_box, draw_frame_counter, COLORS
from utils.logger                  import ViolationLogger


def parse_args():
    p = argparse.ArgumentParser(description="Test violation detection on a single image")
    p.add_argument("--model", required=True,
                   help="Path to trained Indian-traffic model (.pt)")
    p.add_argument("--image",        required=True,
                   help="Path to input image (.jpg / .png)")
    p.add_argument("--output_dir",   default="output",
                   help="Where to save the annotated result")
    p.add_argument("--conf",         type=float, default=0.20,
                   help="Bike detection confidence (default: 0.20)")
    p.add_argument("--conf_helmet",  type=float, default=0.10,
                   help="With-helmet confidence inside crop (default: 0.10)")
    p.add_argument("--conf_nohelmet", type=float, default=0.10,
                   help="Without-helmet confidence inside crop (default: 0.10)")
    p.add_argument("--conf_triple",  type=float, default=0.20,
                   help="Triple-riding confidence inside crop (default: 0.20)")
    p.add_argument("--conf_mobile",  type=float, default=1.0,
                   help="Mobile-use confidence (default 1.0 = OFF, out of scope D27)")
    p.add_argument("--conf_plate",   type=float, default=0.10,
                   help="Plate confidence inside crop (default: 0.10)")
    p.add_argument("--imgsz",        type=int, default=832,
                   help="Inference image size (default 832)")
    p.add_argument("--show",         action="store_true",
                   help="Display result in a window")
    return p.parse_args()


def _show_guard(win, img):
    try:
        cv2.imshow(win, img)
        cv2.waitKey(0)
    except cv2.error as e:
        print(f"[WARN] Cannot display window (headless?): {e}")
    finally:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def main():
    args = parse_args()

    # ── Load image ────────────────────────────────────────────────────────
    if not os.path.exists(args.image):
        raise FileNotFoundError(f"Image not found: {args.image}")

    frame = cv2.imread(args.image)
    if frame is None:
        raise ValueError(f"Could not read image: {args.image}")

    print(f"\n{'='*55}")
    print(" SINGLE IMAGE TEST (Indian-traffic single model)")
    print(f"{'='*55}")
    print(f"  Image      : {args.image}")
    print(f"  Resolution : {frame.shape[1]}×{frame.shape[0]}")
    print(f"  Confidence : {args.conf}")
    print(f"{'='*55}\n")

    # ── Load model ────────────────────────────────────────────────────────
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
    logger = ViolationLogger(output_dir=args.output_dir)

    # ── Step 1: detect bikes (low-conf retry so photos never come back empty) ──
    moto_dets = models.detect_bikes(frame)

    if not moto_dets:
        fb = max(0.05, args.conf * 0.4)
        print(f"  No bikes at conf={args.conf:.2f} — retrying at fallback conf={fb:.2f} ...")
        moto_dets = models.detect_bikes(frame, conf=fb)

    print(f"  Bikes found: {len(moto_dets)}\n")

    if not moto_dets:
        print("  No bikes detected. Try lowering --conf.\n")
        cv2.imwrite(os.path.join(args.output_dir, "test_result.jpg"), frame)
        if args.show:
            _show_guard("Result", frame)
        return

    annotated = frame.copy()
    total_violations = []

    # ── Run pipeline for each bike ────────────────────────────────────────
    for idx, moto_det in enumerate(moto_dets):
        print(f"  ── Bike {idx} "
              f"(conf={moto_det.conf:.2f}  box={moto_det.box}) ──")

        output = process_motorcycle(
            frame     = frame,
            moto_box  = moto_det.box,
            models    = models,
            frame_id  = 0,
            moto_idx  = idx,
            annotated_frame = annotated,
        )

        annotated = output["annotated_frame"]
        r = output["result"]

        print(f"    Helmets (with)     : {r.helmet_count} (valid: {r.valid_helmet_count})")
        print(f"    Bare heads (w/o)   : {r.nohelmet_count}")
        print(f"    Triple boxes       : {r.triple_count}")
        print(f"    Mobile boxes       : {r.mobile_count}")

        if output["violations"]:
            print(f"    ⚠  VIOLATIONS      : {' | '.join(output['violations'])}")
            print(f"    Plate text         : '{output['plate_text'] or 'not found'}'")
            total_violations.extend(output["violations"])

            logger.save(
                frame_id     = 0,
                violations   = output["violations"],
                helmet_count = r.helmet_count,
                face_count   = r.face_count,
                moto_crop    = output["moto_crop"],
                plate_crop   = output["plate_crop"],
                plate_text   = output["plate_text"],
                moto_idx     = idx,
                valid_helmet_count = r.valid_helmet_count,
                unhelmeted_count   = r.unhelmeted_count,
            )
        else:
            print(f"    ✓  No violations")
        print()

    # ── Save result ───────────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "test_result.jpg")
    cv2.imwrite(out_path, annotated)

    print(f"{'='*55}")
    print(f"  Total violations : {len(total_violations)}")
    print(f"  Result saved to  : {out_path}")
    print(f"{'='*55}\n")

    if args.show:
        _show_guard("Violation Detection - Test Result (press any key to close)",
                    annotated)


if __name__ == "__main__":
    main()
