"""Generate report-ready YOLO confusion matrices.

Usage:
  python evaluation/report_model_confusion.py
  python evaluation/report_model_confusion.py --split test --imgsz 640

Outputs (default: evaluation/report_figures):
  fig_model_confusion_matrix_raw.png
  fig_model_confusion_matrix_normalized.png
  fig_model_confusion_matrix.png
  model_confusion_metrics.csv
  model_confusion_summary.md
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

from ultralytics import YOLO

DEFAULT_MODEL = ROOT / "training/runs/detect/indian-model-2v640/best.pt"
DEFAULT_DATA = ROOT / "datasets/indian_traffic/data.yaml"
DEFAULT_OUT = ROOT / "evaluation/report_figures"


def load_font(size: int, bold: bool = False):
    names = [
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def copy_plot(src_dir: Path, name: str, dst: Path) -> Path | None:
    src = src_dir / name
    if not src.exists():
        return None
    shutil.copy(src, dst)
    return dst


def combine(raw: Path | None, normalized: Path | None, out: Path, title: str, subtitle: str) -> None:
    panels = [(p, label) for p, label in [(raw, "Raw counts"), (normalized, "Column-normalised (recall)")] if p]
    if not panels:
        return

    images = []
    for path, label in panels:
        image = Image.open(path).convert("RGB")
        image.thumbnail((1400, 1400), Image.LANCZOS)
        images.append((image, label))

    padding = 24
    gap = 24
    title_h = 44
    label_h = 34
    footer_h = 30
    content_h = max(image.height for image, _ in images)
    total_w = sum(image.width for image, _ in images) + gap * (len(images) - 1) + padding * 2
    total_h = padding + title_h + label_h + content_h + footer_h + padding
    canvas = Image.new("RGB", (total_w, total_h), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(44, bold=True)
    label_font = load_font(28, bold=True)
    footer_font = load_font(20)

    draw.text((total_w // 2, padding), title, fill="black", font=title_font, anchor="ma")
    x = padding
    image_y = padding + title_h + label_h
    for image, label in images:
        draw.text((x + image.width // 2, padding + title_h), label, fill="#333333", font=label_font, anchor="ma")
        canvas.paste(image, (x, image_y))
        x += image.width + gap
    draw.text((total_w // 2, image_y + content_h + 8), subtitle, fill="#333333", font=footer_font, anchor="ma")
    canvas.save(out, dpi=(200, 200))


def write_metrics(out_dir: Path, model: YOLO, metrics) -> list[dict]:
    names = [model.names[i] for i in range(len(model.names))]
    rows = []
    for i, name in enumerate(names):
        rows.append({
            "class": name,
            "precision": float(metrics.box.p[i]),
            "recall": float(metrics.box.r[i]),
            "mAP50": float(metrics.box.ap50[i]),
            "mAP50-95": float(metrics.box.ap[i]),
        })
    rows.append({
        "class": "OVERALL",
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
    })
    with open(out_dir / "model_confusion_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "precision", "recall", "mAP50", "mAP50-95"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **{k: f"{v:.4f}" for k, v in row.items() if k != "class"}})
    return rows


def write_summary(out_dir: Path, rows: list[dict], split: str, conf: float, iou: float) -> None:
    lines = [
        f"# Model confusion matrix ({split} split)",
        "",
        f"Validation settings: `conf={conf}`, `iou={iou}`.",
        "",
        "![Raw confusion matrix](fig_model_confusion_matrix_raw.png)",
        "",
        "**Figure.** YOLOv8 validation confusion matrix, raw counts. Rows are predicted classes; columns are "
        "ground-truth classes (Ultralytics convention). The `background` row/column captures false positives and "
        "missed objects.",
        "",
        "![Normalised confusion matrix](fig_model_confusion_matrix_normalized.png)",
        "",
        "**Figure.** Column-normalised confusion matrix. Each true-class column sums to 1.0, so diagonal values are "
        "per-class recall.",
        "",
        "![Combined confusion matrix](fig_model_confusion_matrix.png)",
        "",
        "| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['class']} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['mAP50']:.3f} | {row['mAP50-95']:.3f} |"
        )
    in_scope = [r for r in rows if r["class"] not in {"OVERALL", "using mobile"}]
    if in_scope:
        mean_map50 = sum(r["mAP50"] for r in in_scope) / len(in_scope)
        mean_map = sum(r["mAP50-95"] for r in in_scope) / len(in_scope)
        lines += [
            "",
            f"Five-class in-scope mean (excluding `using mobile`): **mAP@0.5 = {mean_map50:.3f}**, "
            f"**mAP@0.5:0.95 = {mean_map:.3f}**.",
        ]
    lines += [
        "",
        "Report-relative paths:",
        "",
        "```markdown",
        "![Raw confusion matrix](evaluation/report_figures/fig_model_confusion_matrix_raw.png)",
        "![Normalised confusion matrix](evaluation/report_figures/fig_model_confusion_matrix_normalized.png)",
        "![Combined confusion matrix](evaluation/report_figures/fig_model_confusion_matrix.png)",
        "```",
        "",
    ]
    (out_dir / "model_confusion_summary.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description="Generate report-ready YOLO confusion matrices")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--imgsz", type=int, default=640)
    return p.parse_args()


def main():
    args = parse_args()
    from arch.custom_modules import register_custom_modules

    register_custom_modules()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model : {args.model}")
    print(f"Data  : {args.data}")
    print(f"Split : {args.split}")

    model = YOLO(args.model)
    metrics = model.val(
        data=args.data,
        split=args.split,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        workers=0,
        plots=True,
        project=str(out_dir / "ultralytics"),
        name=f"val_{args.split}",
        exist_ok=True,
        verbose=True,
    )

    val_dir = Path(metrics.save_dir)
    raw = copy_plot(val_dir, "confusion_matrix.png", out_dir / "fig_model_confusion_matrix_raw.png")
    normalized = copy_plot(
        val_dir,
        "confusion_matrix_normalized.png",
        out_dir / "fig_model_confusion_matrix_normalized.png",
    )
    combine(
        raw,
        normalized,
        out_dir / "fig_model_confusion_matrix.png",
        f"YOLOv8 confusion matrix — {args.split} split",
        f"mAP@0.5={metrics.box.map50:.3f}   mAP@0.5:0.95={metrics.box.map:.3f}",
    )
    rows = write_metrics(out_dir, model, metrics)
    write_summary(out_dir, rows, args.split, args.conf, args.iou)

    for path in sorted(out_dir.glob("fig_model_confusion*.png")):
        print(f"Saved : {path}")
    print(f"Saved : {out_dir / 'model_confusion_metrics.csv'}")
    print(f"Saved : {out_dir / 'model_confusion_summary.md'}")


if __name__ == "__main__":
    main()
