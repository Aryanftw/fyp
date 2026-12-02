"""
detection/model_inference.py
=============================
Wraps the single Indian-traffic YOLO model and exposes clean, typed inference.

All YOLO-specific code lives here. The rest of the pipeline receives plain
Python lists of Detection objects — no YOLO objects leak out.

Dataset: datasets/indian_traffic (nc=6):
  bike | numberplate | triple riding | using mobile | with helmet | without helmet
NOTE (D27): 'using mobile' is OUT OF SCOPE — weights still emit the class
but the pipeline disables it by default (conf_mobile=1.0 → detect_mobiles
returns [] without a forward pass). Pass conf_mobile<1 to re-enable.
"""

from dataclasses import dataclass
from ultralytics import YOLO
import numpy as np
import cv2
import os

from utils.box_utils import iou as _box_iou

# Small crops (distant bikes) collapse heads/plates to <30px. Upscale them
# to this minimum edge before inference, then scale boxes back down.
MIN_CROP_DIM = 320


# ─────────────────────────────────────────────────────────────────────────────
# Detection result type
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Detection:
    cls:  str              # normalized lowercase class name (see _norm)
    conf: float            # confidence score  [0.0 – 1.0]
    box:  tuple            # (x1, y1, x2, y2) in pixels


def _norm(name: str) -> str:
    """Normalize a raw model class name: lowercase, collapse spaces/ typos.

    Tolerates re-exports with the original Roboflow typos ('tripple riding',
    'withouthelmet') so labels keep working either way.
    """
    n = " ".join(name.lower().replace("_", " ").replace("-", " ").split())
    return {"tripple riding": "triple riding"}.get(n, n)


# ─────────────────────────────────────────────────────────────────────────────
# Class-name sets (normalized form)
# ─────────────────────────────────────────────────────────────────────────────
# Run `print(model.names)` after loading to see what your weights use.

BIKE_CLASSES      = {"bike", "motorcycle", "motorcyclist", "two-wheeler"}
HELMET_CLASSES    = {"with helmet", "helmet"}
NOHELMET_CLASSES  = {"without helmet", "withouthelmet", "no helmet", "no_helmet"}
TRIPLE_CLASSES    = {"triple riding", "tripple riding"}
MOBILE_CLASSES    = {"using mobile", "mobile", "phone"}
PLATE_CLASSES     = {"numberplate", "number plate", "license_plate",
                     "license plate", "licenseplate", "plate"}

# Backwards-compat aliases (old dual-model code imported these names)
MOTO_CLASSES = BIKE_CLASSES


# ─────────────────────────────────────────────────────────────────────────────
# Model wrapper (single model)
# ─────────────────────────────────────────────────────────────────────────────

class Models:
    """
    Holds the single Indian-traffic YOLO model.

    Usage
    -----
    models = Models("weights/indian.pt", conf=0.30)

    bikes   = models.detect_bikes(frame)
    helmets = models.detect_helmets(crop)      # 'with helmet'
    bares   = models.detect_nohelmets(crop)    # 'without helmet'
    triples = models.detect_triples(crop)      # whole-bike triple boxes
    mobiles = models.detect_mobiles(crop)      # phone-use boxes
    plates  = models.detect_plates(crop)
    """

    def __init__(
        self,
        model_path: str,
        conf: float = 0.35,
        conf_helmet: float = 0.30,
        conf_nohelmet: float = 0.28,
        conf_triple: float = 0.30,
        conf_mobile: float = 1.0,
        conf_plate: float = 0.34,
        imgsz: int = 832,
        # Old dual-model kwargs (ignored, kept so old calls don't crash)
        **legacy,
    ):
        if legacy:
            mp = legacy.get("helmet_model_path") or legacy.get("face_model_path")
            if mp and not model_path:
                model_path = mp
        if legacy:
            print(f"[Models] NOTE: legacy dual-model kwargs ignored: {sorted(legacy)}")
        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError(
                f"[Models] weights not found: {model_path}\n"
                f"  Train it: training/train_indian_model.py "
                f"--data datasets/indian_traffic/data.yaml"
            )
        print(f"[Models] Loading Indian-traffic model: {model_path}")
        self.model = YOLO(model_path)

        self.conf          = conf
        self.conf_helmet   = conf_helmet
        self.conf_nohelmet = conf_nohelmet
        self.conf_triple   = conf_triple
        self.conf_mobile   = conf_mobile
        self.conf_plate    = conf_plate
        self.imgsz         = imgsz
        print("[Models] Ready.")
        print(f"  imgsz         : {imgsz} (train 640 → infer 832 recovers small plates/heads on video)")
        print(f"  bike conf     : {conf}")
        print(f"  helmet conf   : {conf_helmet}")
        print(f"  nohelmet conf : {conf_nohelmet}")
        print(f"  triple conf   : {conf_triple}")
        print(f"  mobile conf   : {conf_mobile}")
        print(f"  plate conf    : {conf_plate}\n")

    # ── Low-level inference ───────────────────────────────────────────────────

    def _run(self, img: np.ndarray, conf: float = None, imgsz: int = None) -> list[Detection]:
        """Run the model and return plain Detection objects (normalized names)."""
        c = conf if conf is not None else self.conf
        sz = imgsz if (imgsz and imgsz > 0) else self.imgsz
        results = self.model(img, conf=c, imgsz=sz, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls    = _norm(results.names[int(box.cls[0])])
            conf_v = float(box.conf[0])
            coords = tuple(int(round(v)) for v in box.xyxy[0].tolist())
            detections.append(Detection(cls=cls, conf=conf_v, box=coords))
        return detections

    @staticmethod
    def _nms(detections: list, iou_thresh: float = 0.45) -> list:
        """
        Non-maximum suppression — removes overlapping duplicate detections.
        Keeps highest-confidence box when two overlap more than iou_thresh.
        """
        if len(detections) <= 1:
            return detections
        dets = sorted(detections, key=lambda d: d.conf, reverse=True)
        kept = []
        while dets:
            best = dets.pop(0)
            kept.append(best)
            remaining = []
            for d in dets:
                ax1, ay1, ax2, ay2 = best.box
                bx1, by1, bx2, by2 = d.box
                ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
                ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
                if inter / union < iou_thresh if union > 0 else True:
                    remaining.append(d)
            dets = remaining
        return kept

    # ── Public inference helpers ──────────────────────────────────────────────

    def detect_bikes(self, frame: np.ndarray, conf: float | None = None) -> list[Detection]:
        """Detect bikes in the full frame (NMS 0.45 against ghost boxes)."""
        dets = self._run(frame, conf=conf if conf is not None else self.conf)
        return self._nms([d for d in dets if d.cls in BIKE_CLASSES], iou_thresh=0.45)

    # Legacy alias
    def detect_motorcycles(self, frame: np.ndarray) -> list[Detection]:
        return self.detect_bikes(frame)

    def detect_helmets(self, crop: np.ndarray) -> list[Detection]:
        """'with helmet' boxes in crop (NMS 0.30 collapses stacked heads)."""
        dets = self._run(crop, conf=self.conf_helmet)
        return self._nms([d for d in dets if d.cls in HELMET_CLASSES], iou_thresh=0.30)

    def detect_nohelmets(self, crop: np.ndarray) -> list[Detection]:
        """'without helmet' boxes in crop — direct No-Helmet evidence."""
        dets = self._run(crop, conf=self.conf_nohelmet)
        return self._nms([d for d in dets if d.cls in NOHELMET_CLASSES], iou_thresh=0.30)

    def detect_triples(self, crop: np.ndarray) -> list[Detection]:
        """'triple riding' whole-bike boxes in crop (no NMS — at most one per bike)."""
        dets = self._run(crop, conf=self.conf_triple)
        return [d for d in dets if d.cls in TRIPLE_CLASSES]

    def detect_mobiles(self, crop: np.ndarray) -> list[Detection]:
        """'using mobile' boxes — OUT OF SCOPE (D27, off by default).

        Returns [] immediately when conf_mobile >= 1.0 (no forward pass).
        """
        if self.conf_mobile >= 1.0:
            return []
        dets = self._run(crop, conf=self.conf_mobile)
        return [d for d in dets if d.cls in MOBILE_CLASSES]

    def detect_plates(self, crop: np.ndarray) -> list[Detection]:
        """Number-plate boxes in crop (NMS 0.45 against duplicate plates)."""
        dets = self._run(crop, conf=self.conf_plate)
        return self._nms([d for d in dets if d.cls in PLATE_CLASSES],
                         iou_thresh=0.45)

    def detect_in_crop(self, crop: np.ndarray, upscale: bool = True,
                       imgsz: int | None = None) -> dict:
        """Single-forward-pass crop inference (replaces 4-5 passes per bike).

        Runs the model ONCE at the lowest per-class threshold, then splits +
        filters per class. Output is identical to calling detect_helmets +
        detect_nohelmets + detect_triples + detect_mobiles + detect_plates
        separately (same conf cutoffs, same per-class NMS), ~4-5x faster,
        including the helmet/nohelmet cross-class resolution.
        Returns dict with keys: helmets, nohelmets, triples, mobiles, plates.

        upscale: if the crop's short edge < MIN_CROP_DIM, resize up before
        inference and scale boxes back down. Fixes small-object collapse on
        distant bikes without retraining.
        """
        floor = min(self.conf_helmet, self.conf_nohelmet,
                    self.conf_triple, self.conf_plate)
        if self.conf_mobile < 1.0:
            floor = min(floor, self.conf_mobile)
        h, w = crop.shape[:2]
        scale = 1.0
        img = crop
        if upscale and min(h, w) < MIN_CROP_DIM and min(h, w) > 0:
            scale = MIN_CROP_DIM / min(h, w)
            img = cv2.resize(crop, (int(round(w * scale)), int(round(h * scale))),
                             interpolation=cv2.INTER_LINEAR)
        dets = self._run(img, conf=floor, imgsz=imgsz)
        if scale != 1.0:
            # Scale boxes back to original crop coords.
            fixed = []
            for d in dets:
                x1, y1, x2, y2 = d.box
                fixed.append(Detection(cls=d.cls, conf=d.conf, box=(
                    int(round(x1 / scale)), int(round(y1 / scale)),
                    int(round(x2 / scale)), int(round(y2 / scale)))))
            dets = fixed
        return self._split(dets)

    def _split(self, dets: list[Detection]) -> dict:
        """Split a raw Detection list into per-class filtered lists."""
        helmets = self._nms(
            [d for d in dets if d.cls in HELMET_CLASSES and d.conf >= self.conf_helmet],
            iou_thresh=0.30)
        nohelmets = self._nms(
            [d for d in dets if d.cls in NOHELMET_CLASSES and d.conf >= self.conf_nohelmet],
            iou_thresh=0.30)
        helmets, nohelmets = self.resolve_helmet_conflict(
            helmets, nohelmets, iou_thresh=0.5)
        triples = self._nms(
            [d for d in dets
             if d.cls in TRIPLE_CLASSES and d.conf >= self.conf_triple],
            iou_thresh=0.50)
        if self.conf_mobile >= 1.0:
            mobiles = []
        else:
            mobiles = [d for d in dets
                       if d.cls in MOBILE_CLASSES and d.conf >= self.conf_mobile]
        plates = self._nms(
            [d for d in dets
             if d.cls in PLATE_CLASSES and d.conf >= self.conf_plate],
            iou_thresh=0.45)
        return {"helmets": helmets, "nohelmets": nohelmets,
                "triples": triples, "mobiles": mobiles, "plates": plates}

    def detect_all(self, frame: np.ndarray, bike_conf: float | None = None) -> dict:
        """Single-forward-pass FULL-FRAME inference for every class.

        This is the cascade-breaker: helmets / no-helmets / plates / triples
        are recovered in frame coordinates even when the bike box is missed
        or misplaced. The per-bike pipeline merges these with its crop
        detections (see motorcycle_pipeline.merge_frame_into_crop).

        bike_conf: override for the bike class only (fallback retry passes a
        lower value without lowering every other class to noise floor).
        Returns dict with keys: bikes, helmets, nohelmets, triples, mobiles,
        plates — all boxes in FULL-FRAME coordinates.
        """
        floor = min(self.conf_helmet, self.conf_nohelmet,
                    self.conf_triple, self.conf_plate)
        if self.conf_mobile < 1.0:
            floor = min(floor, self.conf_mobile)
        dets = self._run(frame, conf=floor)
        bikes = self._nms(
            [d for d in dets
             if d.cls in BIKE_CLASSES
             and d.conf >= (bike_conf if bike_conf is not None else self.conf)],
            iou_thresh=0.45)
        out = self._split(dets)
        out["bikes"] = bikes
        return out

    @staticmethod
    def frame_to_crop_dets(frame_dets: list, ox: int, oy: int,
                           cw: int, ch: int) -> list:
        """Shift full-frame Detections into crop coords, keeping those whose
        centre falls inside the crop (cx1..cx1+cw, cy1..cy1+ch).

        ox, oy: crop origin in frame coords. cw, ch: crop size.
        Returns new Detection list in crop-relative coordinates.
        """
        out = []
        for d in frame_dets:
            x1, y1, x2, y2 = d.box
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if ox <= cx <= ox + cw and oy <= cy <= oy + ch:
                out.append(Detection(cls=d.cls, conf=d.conf, box=(
                    int(x1 - ox), int(y1 - oy), int(x2 - ox), int(y2 - oy))))
        return out

    def merge_frame_into_crop(self, crop_dets: list, frame_dets: list,
                              ox: int, oy: int, cw: int, ch: int,
                              iou_thresh: float = 0.30) -> list:
        """Union crop detections with full-frame detections for one class.

        Frame boxes are shifted into crop coords via frame_to_crop_dets, then
        merged with per-class NMS so a head/plate found at full-frame scale
        survives even if the crop-scale pass missed it (and vice versa).
        """
        shifted = self.frame_to_crop_dets(frame_dets, ox, oy, cw, ch)
        return self._nms(list(crop_dets) + shifted, iou_thresh=iou_thresh)

    @staticmethod
    def resolve_helmet_conflict(
        helmet_dets: list, nohelmet_dets: list, iou_thresh: float = 0.5
    ) -> tuple:
        """Cross-class NMS: one head can't be both helmet + no-helmet.

        When a helmet box and a no-helmet box overlap >= iou_thresh,
        keep only the higher-confidence one. Returns filtered
        (helmets, nohelmets). Fixes false 'No Helmet' on video where
        the same head fires both classes at low crop thresholds.
        """
        if not helmet_dets or not nohelmet_dets:
            return helmet_dets, nohelmet_dets
        drop_h, drop_n = set(), set()
        for i, h in enumerate(helmet_dets):
            for j, n in enumerate(nohelmet_dets):
                try:
                    ov = _box_iou(h.box, n.box)
                except Exception:
                    ov = 0.0
                if ov >= iou_thresh:
                    if h.conf >= n.conf:
                        drop_n.add(j)
                    else:
                        drop_h.add(i)
        helmets = [d for i, d in enumerate(helmet_dets) if i not in drop_h]
        nohelmets = [d for j, d in enumerate(nohelmet_dets) if j not in drop_n]
        return helmets, nohelmets
