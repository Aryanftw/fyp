"""Generate report-ready binary confusion matrices from a results CSV.

The CSV must contain matching ``gt_<name>`` and ``pred_<name>`` columns, for
example the output of ``evaluation/confusion_matrix_violations.py``:

  image,gt_no_helmet,pred_no_helmet,gt_triple_riding,pred_triple_riding,...
  frame_001.jpg,1,1,0,0,...

Usage:
  python evaluation/report_binary_confusion.py
  python evaluation/report_binary_confusion.py --csv evaluation/outputs/violation_results.csv
  python evaluation/report_binary_confusion.py --keys no_helmet,any_violation

Outputs (default: evaluation/report_figures):
  fig_cm_<name>.png              raw + normalised panels for each flag
  fig_cm_all.png                 grid of all raw matrices
  binary_confusion_metrics.csv
  binary_confusion_summary.md
"""

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "evaluation/outputs/violation_results.csv"
DEFAULT_OUT = ROOT / "evaluation/report_figures"
CLASS_LABELS = ["No", "Yes"]


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def titleize(name: str) -> str:
    return name.replace("_", " ").replace("-", " ").title()


def to_binary(value) -> int | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"", "nan", "none", "null"}:
        return None
    if text in {"true", "yes", "y", "violation"}:
        return 1
    if text in {"false", "no", "n", "none"}:
        return 0
    try:
        return 1 if float(text) > 0 else 0
    except ValueError:
        return None


def load_pairs(csv_path: Path, keys: list[str] | None) -> tuple[int, dict[str, tuple[list[int], list[int]]]]:
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames or []

    gt_cols = {c[3:]: c for c in columns if c.startswith("gt_")}
    pred_cols = {c[5:]: c for c in columns if c.startswith("pred_")}
    common = [name for name in gt_cols if name in pred_cols]
    if keys:
        wanted = {k.strip().lower() for k in keys}
        common = [name for name in common if name.lower() in wanted]
    if not common:
        raise SystemExit(f"No matching gt_/pred_ columns found in {csv_path}")

    samples: dict[str, tuple[list[int], list[int]]] = {}
    for name in common:
        y_true, y_pred = [], []
        for row in rows:
            gt = to_binary(row.get(gt_cols[name]))
            pred = to_binary(row.get(pred_cols[name]))
            if gt is None or pred is None:
                continue
            y_true.append(gt)
            y_pred.append(pred)
        if y_true:
            samples[name] = (y_true, y_pred)
    return len(rows), samples


def metrics_for(y_true: list[int], y_pred: list[int]) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    total = int(cm.sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    return {
        "total": total,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def plot_panel(ax, matrix, title: str, normalized: bool) -> None:
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=(1 if normalized else max(1, matrix.max())))
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xticks([0, 1], CLASS_LABELS)
    ax.set_yticks([0, 1], CLASS_LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    for i in range(2):
        for j in range(2):
            value = matrix[i, j]
            text = f"{value:.2f}" if normalized else f"{int(value)}"
            color = "white" if value > (0.5 if normalized else max(1, matrix.max()) / 2) else "#1f2937"
            ax.text(j, i, text, ha="center", va="center", fontsize=14, fontweight="bold", color=color)
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def save_individual(out_dir: Path, name: str, y_true: list[int], y_pred: list[int], m: dict) -> Path:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    label = titleize(name)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    plot_panel(axes[0], cm, "Raw counts", normalized=False)
    plot_panel(axes[1], cm_norm, "Row-normalised", normalized=True)
    fig.suptitle(f"Confusion matrix — {label}", fontsize=14, fontweight="bold")
    fig.text(
        0.5,
        0.015,
        f"n={m['total']}   precision={m['precision']:.3f}   "
        f"recall={m['recall']:.3f}   F1={m['f1']:.3f}",
        ha="center",
        fontsize=9,
        color="#333333",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    path = out_dir / f"fig_cm_{slugify(name)}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def save_grid(out_dir: Path, matrices: list[tuple[str, np.ndarray, dict]]) -> Path:
    cols = min(3, len(matrices))
    rows = math.ceil(len(matrices) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.8 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, cm, m) in zip(axes.ravel(), matrices):
        ax.axis("on")
        plot_panel(ax, cm, titleize(name), normalized=False)
        ax.set_title(
            f"{titleize(name)}\nP={m['precision']:.2f} R={m['recall']:.2f} F1={m['f1']:.2f}",
            fontsize=10,
            fontweight="bold",
        )
    fig.suptitle("Violation-level confusion matrices", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    path = out_dir / "fig_cm_all.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def write_outputs(out_dir: Path, csv_path: Path, results: list[dict]) -> None:
    with open(out_dir / "binary_confusion_metrics.csv", "w", newline="") as f:
        fields = ["flag", "total", "TP", "TN", "FP", "FN", "precision", "recall", "f1", "accuracy"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({**row, **{k: f"{row[k]:.4f}" for k in ["precision", "recall", "f1", "accuracy"]}})

    lines = [
        "# Violation-level confusion matrices",
        "",
        f"Source: `{csv_path}`.",
        "",
        "![All confusion matrices](fig_cm_all.png)",
        "",
        "**Figure.** Binary confusion matrices for each violation flag. "
        "`No` = violation absent, `Yes` = violation present.",
        "",
        "| Flag | n | TP | TN | FP | FN | Precision | Recall | F1 | Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {titleize(row['flag'])} | {row['total']} | {row['TP']} | {row['TN']} | "
            f"{row['FP']} | {row['FN']} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1']:.3f} | {row['accuracy']:.3f} |"
        )
    lines += ["", "Individual figures:", ""]
    for row in results:
        name = f"fig_cm_{slugify(row['flag'])}.png"
        lines.append(f"- `{name}` — {titleize(row['flag'])}")
    lines += [
        "",
        "Report-relative paths:",
        "",
        "```markdown",
        "![All confusion matrices](evaluation/report_figures/fig_cm_all.png)",
        "```",
        "",
    ]
    (out_dir / "binary_confusion_summary.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description="Generate report-ready binary confusion matrices from CSV")
    p.add_argument("--csv", default=str(DEFAULT_CSV))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--keys", default=None, help="Comma-separated suffixes, e.g. no_helmet,any")
    return p.parse_args()


def main():
    args = parse_args()
    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise SystemExit(
            f"CSV not found: {csv_path}\n"
            "Create one with evaluation/confusion_matrix_violations.py first, or pass --csv."
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = args.keys.split(",") if args.keys else None
    row_count, samples = load_pairs(csv_path, keys)
    if not samples:
        raise SystemExit("No usable rows with ground-truth and prediction values.")

    results = []
    matrices = []
    for name, (y_true, y_pred) in samples.items():
        m = metrics_for(y_true, y_pred)
        m["flag"] = name
        results.append(m)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        matrices.append((name, cm, m))
        path = save_individual(out_dir, name, y_true, y_pred, m)
        print(f"Saved : {path}  (n={m['total']})")

    save_grid(out_dir, matrices)
    write_outputs(out_dir, csv_path, results)
    print(f"Saved : {out_dir / 'fig_cm_all.png'}")
    print(f"Saved : {out_dir / 'binary_confusion_metrics.csv'}")
    print(f"Saved : {out_dir / 'binary_confusion_summary.md'}")
    print(f"CSV rows: {row_count}")


if __name__ == "__main__":
    main()
