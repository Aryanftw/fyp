"""
evaluation/confusion_matrix_violations.py
==========================================
Generates violation-level confusion matrices (single Indian-traffic model).

Produces confusion matrices for:
  - No Helmet        (binary: violation present / not present)
  - Triple Riding    (binary: violation present / not present)
  - Mobile Use       (binary: violation present / not present)
  - Any Violation    (binary: at least one violation present / not present)

Output
------
  evaluation/outputs/cm_no_helmet.png
  evaluation/outputs/cm_triple_riding.png
  evaluation/outputs/cm_mobile_use.png
  evaluation/outputs/cm_any_violation.png
  evaluation/outputs/violation_results.csv
  evaluation/outputs/violation_summary.txt

Ground Truth CSV Format
-----------------------
Create with evaluation/create_ground_template.py, then fill in:

  image,no_helmet,triple_riding,mobile_use
  image1.jpg,1,0,0

Usage
-----
  python evaluation/confusion_matrix_violations.py \
      --model training/runs/detect/indian_model/weights/best.pt \
      --images_dir evaluation/test_images \
      --ground_truth evaluation/ground_truth.csv
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    confusion_matrix, classification_report,
    ConfusionMatrixDisplay, accuracy_score,
    precision_score, recall_score, f1_score
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'training'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from arch.custom_modules import register_custom_modules
register_custom_modules()

from detection.model_inference    import Models
from detection.motorcycle_pipeline import process_motorcycle

OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Run pipeline on one image → return predicted violation flags
# ─────────────────────────────────────────────────────────────────────────────

def predict_image(image_path: str, models: Models) -> dict:
    """
    Run the full violation pipeline on one image.
    Returns dict: {no_helmet: bool, triple_riding: bool, mobile_use: bool}
    """
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"  [WARN] Could not read: {image_path}")
        return {"no_helmet": False, "triple_riding": False, "mobile_use": False}

    moto_dets = models.detect_bikes(frame)

    pred_no_helmet     = False
    pred_triple_riding = False
    pred_mobile_use    = False

    for idx, moto_det in enumerate(moto_dets):
        output = process_motorcycle(
            frame    = frame,
            moto_box = moto_det.box,
            models   = models,
            frame_id = 0,
            moto_idx = idx,
        )
        if "No Helmet"     in output["violations"]:
            pred_no_helmet = True
        if "Triple Riding" in output["violations"]:
            pred_triple_riding = True
        if "Mobile Use"    in output["violations"]:
            pred_mobile_use = True

    return {
        "no_helmet":     pred_no_helmet,
        "triple_riding": pred_triple_riding,
        "mobile_use":    pred_mobile_use,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plot and save a styled confusion matrix
# ─────────────────────────────────────────────────────────────────────────────

def save_confusion_matrix(
    y_true: list,
    y_pred: list,
    label:  str,
    filename: str,
):
    """
    Plot a binary confusion matrix and save it as PNG.
    Also returns metrics dict.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Confusion Matrix — {label}", fontsize=14, fontweight="bold")

    # Left: raw counts
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Violation", "Violation"]
    )
    disp.plot(ax=axes[0], colorbar=False, cmap="Blues")
    axes[0].set_title("Raw Counts")

    # Right: normalised (recall-normalised = row-normalised)
    cm_norm = cm.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1   # avoid divide by zero
    cm_norm = cm_norm / row_sums

    disp2 = ConfusionMatrixDisplay(
        confusion_matrix=cm_norm,
        display_labels=["No Violation", "Violation"]
    )
    disp2.plot(ax=axes[1], colorbar=False, cmap="Blues",
               values_format=".2f")
    axes[1].set_title("Normalised (row)")

    plt.tight_layout()
    out_path = OUT_DIR / filename
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved : {out_path}")

    # Compute metrics (cm is always 2x2 thanks to labels=[0,1])
    n = len(y_true)
    tp = int(cm[1, 1])
    tn = int(cm[0, 0])
    fp = int(cm[0, 1])
    fn = int(cm[1, 0])

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy  = (tp + tn) / n if n > 0 else 0.0

    return {
        "label":     label,
        "total":     n,
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "accuracy":  accuracy,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Violation-level confusion matrix (single Indian-traffic model)"
    )
    p.add_argument("--model", required=True,
                   help="Path to trained Indian-traffic weights (.pt)")
    p.add_argument("--images_dir",   required=True,
                   help="Folder containing test images")
    p.add_argument("--ground_truth", required=True,
                   help="CSV file with columns: image,no_helmet,triple_riding[,mobile_use]")
    p.add_argument("--conf",         type=float, default=0.30)
    return p.parse_args()


def main():
    args = parse_args()

    models = Models(
        model_path = args.model,
        conf       = args.conf,
    )

    # ── Load ground truth ─────────────────────────────────────────────────
    images_dir = Path(args.images_dir)
    gt = {}
    with open(args.ground_truth, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gt[row["image"]] = {
                "no_helmet":     int(row["no_helmet"]),
                "triple_riding": int(row["triple_riding"]),
                "mobile_use":    int(row.get("mobile_use", 0) or 0),
            }

    print(f"\n  Ground truth loaded: {len(gt)} images\n")

    # ── Run pipeline on all images ────────────────────────────────────────
    results = []
    for img_name, labels in gt.items():
        img_path = str(images_dir / img_name)
        if not os.path.exists(img_path):
            print(f"  [SKIP] Not found: {img_path}")
            continue

        print(f"  Processing: {img_name}")
        pred = predict_image(img_path, models)

        results.append({
            "image":               img_name,
            "gt_no_helmet":        labels["no_helmet"],
            "gt_triple_riding":    labels["triple_riding"],
            "gt_mobile_use":       labels["mobile_use"],
            "pred_no_helmet":      int(pred["no_helmet"]),
            "pred_triple_riding":  int(pred["triple_riding"]),
            "pred_mobile_use":     int(pred["mobile_use"]),
            "gt_any":              int(labels["no_helmet"] or labels["triple_riding"] or labels["mobile_use"]),
            "pred_any":            int(pred["no_helmet"]   or pred["triple_riding"]   or pred["mobile_use"]),
        })

    if not results:
        print("No results — check your images_dir and ground_truth CSV.")
        return

    # ── Save per-image results CSV ────────────────────────────────────────
    results_csv = OUT_DIR / "violation_results.csv"
    with open(results_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\n  Saved per-image results: {results_csv}")

    # ── Build confusion matrices ──────────────────────────────────────────
    gt_nh  = [r["gt_no_helmet"]     for r in results]
    pr_nh  = [r["pred_no_helmet"]   for r in results]
    gt_tr  = [r["gt_triple_riding"] for r in results]
    pr_tr  = [r["pred_triple_riding"] for r in results]
    gt_mb  = [r["gt_mobile_use"]    for r in results]
    pr_mb  = [r["pred_mobile_use"]  for r in results]
    gt_any = [r["gt_any"]           for r in results]
    pr_any = [r["pred_any"]         for r in results]

    m_nh  = save_confusion_matrix(gt_nh,  pr_nh,  "No Helmet Violation",    "cm_no_helmet.png")
    m_tr  = save_confusion_matrix(gt_tr,  pr_tr,  "Triple Riding Violation", "cm_triple_riding.png")
    m_mb  = save_confusion_matrix(gt_mb,  pr_mb,  "Mobile Use Violation",    "cm_mobile_use.png")
    m_any = save_confusion_matrix(gt_any, pr_any, "Any Violation",           "cm_any_violation.png")

    # ── Print + save summary ──────────────────────────────────────────────
    summary_lines = [
        "VIOLATION DETECTION SYSTEM — EVALUATION SUMMARY",
        "=" * 55,
        f"Total test images : {len(results)}",
        "",
    ]

    for m in [m_nh, m_tr, m_mb, m_any]:
        summary_lines += [
            f"── {m['label']} ──",
            f"  TP={m['TP']}  TN={m['TN']}  FP={m['FP']}  FN={m['FN']}",
            f"  Precision : {m['precision']:.3f}",
            f"  Recall    : {m['recall']:.3f}",
            f"  F1        : {m['f1']:.3f}",
            f"  Accuracy  : {m['accuracy']:.3f}",
            "",
        ]

    summary_lines.append("=" * 55)
    summary = "\n".join(summary_lines)
    print("\n" + summary)

    summary_path = OUT_DIR / "violation_summary.txt"
    with open(summary_path, "w") as f:
        f.write(summary)
    print(f"\n  Saved summary: {summary_path}")
    print(f"\n✓ All outputs saved to: {OUT_DIR.resolve()}\n")


if __name__ == "__main__":
    main()