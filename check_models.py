# check_models.py
import argparse
import os
import sys
sys.path.insert(0, "training")

from arch.custom_modules import register_custom_modules
register_custom_modules()

from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Print YOLO model info")
    p.add_argument("--model", default="training/runs/detect/indian_model/weights/best.pt")
    p.add_argument("--skip_missing", action="store_true",
                   help="Warn instead of crashing if a weights file is missing")
    return p.parse_args()


def show(path, label, skip_missing):
    print(f"\n=== {label} ===")
    if not os.path.exists(path):
        msg = f"Not found: {path}"
        if skip_missing:
            print(f"[WARN] {msg}")
            return
        raise FileNotFoundError(msg)
    YOLO(path).info(verbose=True)


if __name__ == "__main__":
    args = parse_args()
    show(args.model, "INDIAN-TRAFFIC MODEL", args.skip_missing)
