"""
detection/violation_logic.py
=============================
Pure violation-checking logic for the single Indian-traffic model.

No model dependencies — operates only on detected bounding boxes.
Easy to unit test independently of any model or video.

All boxes are (x1, y1, x2, y2) in pixels relative to the motorcycle crop,
except `bike_box_crop` which is the bike itself in the same crop coords
(used to associate whole-bike triple boxes with THIS bike).

Rules (direct detection — no face counting):
  No Helmet   : any 'without helmet' box in the crop
  Triple Riding: any 'triple riding' box overlapping this bike (IoU thresh)
  Mobile Use  : any 'using mobile' box — KEPT for backward compat but the
                pipeline sends [] by default (OUT OF SCOPE, D27).
"""

from dataclasses import dataclass, field
from utils.box_utils import iou


@dataclass
class ViolationResult:
    violations:       list  = field(default_factory=list)
    helmet_count:     int   = 0   # 'with helmet' boxes (raw)
    face_count:       int   = 0   # legacy (always 0 — face model dropped)
    unhelmeted_count: int   = 0   # 'without helmet' boxes
    helmeted_faces:   list  = field(default_factory=list)  # legacy (always [])
    valid_helmet_count: int = 0   # position-filtered helmets
    valid_nohelmet_count: int = 0  # position-filtered bare heads (rider region)
    nohelmet_count:   int   = 0
    triple_count:     int   = 0   # associated triples
    mobile_count:     int   = 0


def _is_rider_region(box: tuple, crop_h: int, crop_w: int = 9999,
                      threshold: float = 0.75, max_width_ratio: float = 0.60) -> bool:
    """
    Returns True if the box looks like a head on a rider (not a bike part).

    Three checks:
    1. Position : centre-y must be in the top `threshold` of the crop.
    2. Min size : box must be at least 2% of crop height tall.
    3. Max size : box must not exceed `max_width_ratio` of crop width.
       (0.60, was 0.35 — near bikes fill the frame so near heads are wide;
       0.35 silently deleted every close-range helmet.)
    """
    x1, y1, x2, y2 = box
    centre_y  = (y1 + y2) / 2
    box_h     = y2 - y1
    box_w     = x2 - x1

    if centre_y >= crop_h * threshold:
        return False
    if box_h < crop_h * 0.02:          # too small — noise
        return False
    if box_w > crop_w * max_width_ratio:  # too wide — not a head
        return False
    return True


def check_violations(
    helmet_boxes:   list = None,
    nohelmet_boxes: list = None,
    triple_boxes:   list = None,
    mobile_boxes:   list = None,
    crop_h:         int   = 9999,
    crop_w:         int   = 9999,
    bike_box_crop:  tuple = None,
    triple_iou_thresh: float = 0.45,
    helmet_position_thresh: float = 0.75,
    helmet_max_width: float = 0.60,
) -> ViolationResult:
    """
    Determine which violations are present for a single motorcycle.

    Parameters
    ----------
    helmet_boxes / nohelmet_boxes / triple_boxes / mobile_boxes
        Detected boxes inside the motorcycle crop (crop-relative coords).
    bike_box_crop
        This bike's own box in crop coords. Triple boxes are whole-bike boxes,
        so a triple is associated with this bike only if IoU >= triple_iou_thresh.
        If None, any triple box counts (crop already scopes to this bike).
    """
    helmet_boxes   = helmet_boxes or []
    nohelmet_boxes = nohelmet_boxes or []
    triple_boxes   = triple_boxes or []
    mobile_boxes   = mobile_boxes or []

    result = ViolationResult(
        helmet_count   = len(helmet_boxes),
        nohelmet_count = len(nohelmet_boxes),
        unhelmeted_count = len(nohelmet_boxes),
        mobile_count   = len(mobile_boxes),
    )
    result.valid_helmet_count = sum(
        1 for b in helmet_boxes
        if _is_rider_region(b, crop_h, crop_w, helmet_position_thresh,
                            helmet_max_width)
    )
    # Filter bare-head boxes to rider region too: background blobs at the
    # bottom of the crop (tail-lights, reflectors) caused false No-Helmet
    # on video at the low 0.15 crop threshold. Raw count kept for display.
    valid_nohelmet = [
        b for b in nohelmet_boxes
        if _is_rider_region(b, crop_h, crop_w, helmet_position_thresh,
                            helmet_max_width)
    ]
    result.valid_nohelmet_count = len(valid_nohelmet)

    # ── No Helmet: direct evidence ────────────────────────────────────────────
    if valid_nohelmet:
        result.violations.append("No Helmet")

    # ── Triple Riding: associate whole-bike box with THIS bike ───────────────
    associated = 0
    for t in triple_boxes:
        if bike_box_crop is None or iou(t, bike_box_crop) >= triple_iou_thresh:
            associated += 1
    result.triple_count = associated
    if associated > 0:
        result.violations.append("Triple Riding")

    # ── Mobile Use (OUT OF SCOPE D27 — pipeline sends [] unless re-enabled) ──
    if mobile_boxes:
        result.violations.append("Mobile Use")

    return result
