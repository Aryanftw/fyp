"""
evaluate_models.py
==================
Validates the trained Indian-traffic model and prints a summary table.

Usage
-----
  python training/evaluate_models.py \
      --model training/runs/detect/indian_model/weights/best.pt \
      --data  datasets/indian_traffic/data.yaml
"""

import argparse
from ultralytics import YOLO

# Must register before loading any enhanced .pt file
from arch.custom_modules import register_custom_modules


def evaluate(model_path: str, data_yaml: str, label: str, exclude: tuple = ()) -> dict:
    print(f"\n── {label} ──────────────────────────────────")
    model   = YOLO(model_path)
    metrics = model.val(data=data_yaml, verbose=False)

    mp   = metrics.box.mp
    mr   = metrics.box.mr
    map5 = metrics.box.map50
    mapv = metrics.box.map

    print(f"  Precision  : {mp:.3f}")
    print(f"  Recall     : {mr:.3f}")
    print(f"  mAP@0.5    : {map5:.3f}")
    print(f"  mAP@0.5:95 : {mapv:.3f}")
    print(f"\n  Per-class mAP@0.5:")
    kept = []
    for i, ap in enumerate(metrics.box.ap50):
        name = model.names[i]
        flag = "  (excluded)" if name in exclude else ""
        print(f"    [{i}] {name:<20s}  {ap:.3f}{flag}")
        if name not in exclude:
            kept.append(float(ap))
    if exclude and kept:
        print(f"\n  Mean excl. {sorted(exclude)}: {sum(kept)/len(kept):.3f} over {len(kept)} classes")

    return {"precision": mp, "recall": mr, "mAP50": map5, "mAP": mapv,
            "mean_excl": (sum(kept) / len(kept)) if (exclude and kept) else None}


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate the Indian-traffic model")
    p.add_argument("--model", required=True)
    p.add_argument("--data",  required=True)
    p.add_argument("--exclude-mobile", action="store_true",
                   help="Report 5-class mean excluding 'using mobile' (out of scope, D27)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    register_custom_modules()

    print("\n" + "="*55)
    print(" MODEL EVALUATION SUMMARY (Indian traffic, nc=6)")
    print("="*55)

    excl = ("using mobile",) if args.exclude_mobile else ()
    m = evaluate(args.model, args.data, "Indian-Traffic Model (Enhanced)", exclude=excl)

    print("\n" + "="*55)
    print(f"  mAP@0.5: {m['mAP50']:.3f}   mAP@0.5:95: {m['mAP']:.3f}", end="")
    if m["mean_excl"] is not None:
        print(f"   5-class (no mobile): {m['mean_excl']:.3f}", end="")
    print("\n" + "="*55 + "\n")
