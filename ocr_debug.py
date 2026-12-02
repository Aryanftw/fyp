"""ocr_debug.py — probe OCR engines on one plate crop, print raw outputs.

Usage:
    python ocr_debug.py --image output/plates/<file>.jpg [--gpu] [--variants 3]

Shows per-engine, per-variant raw text so a dead/silent engine is obvious.
Never raises on engine failure — failures print as plain diagnostics.
"""
import argparse
import os
import sys

os.environ.setdefault("OCR_DEBUG", "1")  # full engine logging for this probe

import cv2

from utils.ocr_utils import (
    _preprocess_variants,
    _paddle_read,
    _parseq_read,
    get_paddle_reader,
    get_parseq_model,
    normalize_plate,
    read_plate_with_conf,
)


def main():
    p = argparse.ArgumentParser(description="Probe OCR engines on a plate crop")
    p.add_argument("--image", required=True, help="Path to a plate crop jpg")
    p.add_argument("--gpu", action="store_true", help="Use GPU for PaddleOCR")
    p.add_argument("--variants", type=int, default=3,
                   help="How many preprocessed variants to probe with PARSeq")
    args = p.parse_args()

    crop = cv2.imread(args.image)
    if crop is None:
        print(f"Cannot read image: {args.image}")
        sys.exit(1)
    print(f"crop shape: {crop.shape}  file: {args.image}")

    variants = _preprocess_variants(crop)
    print(f"variants: {len(variants)}  v0 shape: {variants[0].shape}")

    # ── Paddle ──
    reader = get_paddle_reader(gpu=args.gpu)
    print(f"Paddle usable: {reader is not None}")
    if reader is not None and variants:
        t, c = _paddle_read(variants[0], gpu=args.gpu)
        print(f"Paddle v0 -> text={t!r} conf={c:.2f} norm={normalize_plate(t)!r}")

    # ── PARSeq ──
    try:
        get_parseq_model()
        print("PARSeq loaded: True")
    except Exception as e:
        print(f"PARSeq loaded: False ({type(e).__name__}: {str(e)[:120]})")
    for i, v in enumerate(variants[: max(1, args.variants)]):
        t, c = _parseq_read(v)
        print(f"PARSeq v{i} -> text={t!r} conf={c:.2f} norm={normalize_plate(t)!r}")

    # ── Combined verdict ──
    text, conf, status = read_plate_with_conf(crop, gpu=args.gpu)
    print(f"FINAL -> text={text!r} conf={conf:.2f} status={status}")


if __name__ == "__main__":
    main()
