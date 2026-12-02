"""Raw detection dump at low conf — threshold tuning for the Indian-traffic model."""
import argparse
import os
import sys
import cv2
from ultralytics import YOLO

# Add custom modules path
sys.path.insert(0, "training")

# Register custom modules
from arch.custom_modules import register_custom_modules
register_custom_modules()


def parse_args():
    p = argparse.ArgumentParser(description="Dump raw detections at low conf")
    p.add_argument("--model", default="training/runs/detect/indian_model/weights/best.pt")
    p.add_argument("--image", default="image3.jpg")
    p.add_argument("--conf", type=float, default=0.01)
    p.add_argument("--imgsz", type=int, default=832)
    return p.parse_args()


def main():
    args = parse_args()
    for k in ("model", "image"):
        v = getattr(args, k)
        if not os.path.exists(v):
            raise FileNotFoundError(f"{k} not found: {v}")

    img = cv2.imread(args.image)
    if img is None:
        raise ValueError(f"Could not read image: {args.image}")

    model = YOLO(args.model)
    print(f"--- Indian-traffic model (conf={args.conf}) ---")
    results = model(img, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
    if results.boxes is None or len(results.boxes) == 0:
        print("  (no detections)")
        return
    for box in results.boxes:
        class_name = results.names[int(box.cls[0])]
        confidence = float(box.conf[0])
        bbox = list(map(int, box.xyxy[0].tolist()))
        print(f"{class_name:<20s}  conf={confidence:.3f}  box={bbox}")


if __name__ == "__main__":
    main()
