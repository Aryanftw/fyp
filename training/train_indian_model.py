"""
train_indian_model.py
=====================
Trains the single enhanced YOLOv8 Indian-traffic violation model (nc=6):
  bike | numberplate | triple riding | using mobile | with helmet | without helmet

Architecture (enhanced_indian.yaml):
  Backbone : C2f_FasterNet blocks  + ADown downsampling
  Neck     : PANet/FPN with C2f_FasterNet + ADown
  Head     : LSCD_Detect (shared weights + GroupNorm)

Class note: 'using mobile' is rare (~8% of boxes). v2 counters it with
mixup=0.2 + copy_paste=0.3 + cls=1.0 (was 0.5); watch per-class AP — if
mobile still lags, extend epochs or add targeted data.

Why v1 stalled ~0.77 mAP@0.5: nano capacity + 640px (tiny plates/mobiles)
+ 50 epochs/patience 10 (early stop) + partial COCO transfer (custom layers
fresh). v2 fixes schedule + resolution + small-object aug; --base gives a
full-transfer baseline (s/m) to prove it.
"""

import argparse
import multiprocessing
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(
        description="Train Enhanced YOLOv8 – Indian traffic violation model (nc=6)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data",     default="../datasets/indian_traffic/data.yaml",
                   help="Path to data.yaml for the Indian-traffic dataset")
    p.add_argument("--arch",     default=None,
                   help="Path to the model YAML  (default: enhanced_indian.yaml)")
    p.add_argument("--epochs",   type=int,   default=120,
                   help="v2 default 120 (was 50 — nano underfits at 50 + patience 10)")
    p.add_argument("--imgsz",    type=int,   default=832,
                   help="v2 default 832 (was 640 — plates/mobiles are tiny; 832-960 helps small AP)")
    p.add_argument("--batch",    type=int,   default=12,
                   help="Batch size — 12 @832 on T4 16GB; drop to 8 if OOM")
    p.add_argument("--name",     default="indian_model_v2")
    p.add_argument("--device",   default="0")
    p.add_argument("--patience", type=int,   default=30,
                   help="v2 default 30 (was 10 — early-stopped before convergence)")
    p.add_argument("--workers",  type=int,   default=2,
                   help="Dataloader workers — keep low on Colab/Windows")
    p.add_argument("--base",     default="",
                   help="Standard-model mode: e.g. 'yolov8s.pt' or 'yolov8m.pt'. "
                        "Loads that .pt directly (100% COCO transfer) instead of the "
                        "custom yaml (partial transfer). Recommended ablation vs enhanced.")
    p.add_argument("--close-mosaic", type=int, default=15,
                   help="Epochs before end to turn mosaic off (Ultralytics close_mosaic)")
    p.add_argument("--mixup",    type=float,  default=0.2,
                   help="MixUp prob — helps rare 'using mobile' class")
    p.add_argument("--copy-paste", type=float, default=0.3,
                   help="Copy-paste prob — boosts small objects (plates)")
    p.add_argument("--cls",      type=float,  default=1.0,
                   help="Cls loss weight (was 0.5 — up for 6-class + rare mobile)")
    p.add_argument("--lr0",      type=float,  default=0.002,
                   help="AdamW base LR (was 0.001 — slightly hot converges faster w/ cosine)")
    p.add_argument("--pretrained", default="yolov8n.pt",
                   help="Transfer learning source (auto-downloaded). "
                        "Matching layers (early Convs, SPPF, neck) transfer; "
                        "custom C2f_FasterNet/LSCD layers start fresh. "
                        "Pass 'none' to train purely from scratch.")
    p.add_argument("--freeze",   type=int,   default=0,
                   help="Freeze first N layers (transferred backbone) — "
                        "speeds early convergence. 0 = off. Try 10.")
    return p.parse_args()


def main():
    # ── Must be called BEFORE importing YOLO ─────────────────────────────
    from arch.custom_modules import register_custom_modules
    register_custom_modules()

    from ultralytics import YOLO

    args = parse_args()

    ARCH_YAML = Path(__file__).parent / "arch" / "enhanced_indian.yaml"
    arch_path = Path(args.arch) if args.arch else ARCH_YAML
    data_path = Path(args.data)

    if not data_path.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_path}")
    if not arch_path.exists():
        raise FileNotFoundError(f"Architecture YAML not found: {arch_path}")

    print(f"\n{'='*60}")
    print(" INDIAN-TRAFFIC MODEL (nc=6)  —  ENHANCED ARCHITECTURE v2")
    print(f"{'='*60}")
    print(f"  YAML/Base    : {args.base or arch_path}")
    print(f"  Dataset    : {data_path}")
    print(f"  Epochs     : {args.epochs}  |  Batch : {args.batch}")
    print(f"  Image size : {args.imgsz}   |  Device: GPU {args.device}")
    print(f"  Run name   : {args.name}")
    print(f"  Pretrained : {args.pretrained}  |  Freeze: {args.freeze}")
    print(f"  close_mosaic={args.close_mosaic} mixup={args.mixup} copy_paste={args.copy_paste} cls={args.cls} lr0={args.lr0}")
    print(f"{'='*60}\n")

    if args.base:
        # ── Standard-model mode: full COCO transfer, no custom layers ──────
        # e.g. --base yolov8s.pt → YOLO('yolov8s.pt') then train on nc=6 data
        # (head auto-resets to 6 classes). Best apples-to-apples baseline.
        model = YOLO(args.base)
        pretrained = True  # keep COCO weights as init; head re-init handled by trainer
    else:
        model = YOLO(str(arch_path))

        # ── Explicit transfer learning (no assumptions) ───────────────────────
        # Loads yolov8n.pt into the custom arch: matching layers transfer,
        # custom C2f_FasterNet/LSCD layers keep fresh init. Watch the log for
        # "Transferred X/Y items" — X=0 means nothing matched, stop and tell me.
        pretrained = False if str(args.pretrained).lower() == "none" else args.pretrained

    model.train(
        data          = str(data_path),
        epochs        = args.epochs,
        imgsz         = args.imgsz,
        batch         = args.batch,
        name          = args.name,
        device        = args.device,
        patience      = args.patience,
        workers       = args.workers,
        pretrained    = pretrained,
        freeze        = args.freeze,
        close_mosaic  = args.close_mosaic,
        mixup         = args.mixup,
        copy_paste    = args.copy_paste,
        # Augmentation (Roboflow side kept minimal — trainer varies pixels)
        mosaic        = 1.0,
        flipud        = 0.0,
        fliplr        = 0.5,
        hsv_h         = 0.015,
        hsv_s         = 0.7,
        hsv_v         = 0.4,
        degrees       = 5.0,
        translate     = 0.1,
        scale         = 0.5,
        shear         = 2.0,
        # Optimiser (v2: warmer + longer warmup for cosine schedule)
        optimizer     = "AdamW",
        lr0           = args.lr0,
        lrf           = 0.01,
        warmup_epochs = 5,
        cos_lr        = True,
        # Loss weights (v2: cls 0.5→1.0 for rare 'using mobile')
        box           = 7.5,
        cls           = args.cls,
        dfl           = 1.5,
        cache         = "ram",   # T4 has RAM — faster than disk streaming
        val           = True,
        plots         = True,
    )

    best = Path(f"runs/detect/{args.name}/weights/best.pt")
    print(f"\n✓ Training complete.")
    print(f"  Best weights : {best.resolve()}")
    print(f"  → Use this path as --model in detect.py\n")


# ── Windows multiprocessing guard ────────────────────────────────────────────
if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
