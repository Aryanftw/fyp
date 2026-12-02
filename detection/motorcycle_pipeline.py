"""
detection/motorcycle_pipeline.py
=================================
Orchestrates the full per-bike analysis pipeline (single Indian-traffic model).

Given a detected bike bounding box and the full frame, this module:
  1. Crops and pads the bike region
  2. Runs helmet / no-helmet / triple / plate detection (model_inference)
     (mobile branch OFF by default, D27 — detect_mobiles early-returns [])
  3. Evaluates violations                         (violation_logic)
  4. Runs OCR on the number plate if violated      (ocr_utils)
  5. Draws all annotations onto the canvas         (draw_utils)
  6. Returns everything the main loop needs to log and save

This file coordinates but does not duplicate logic — each concern stays
in its own module.
"""

import cv2
import numpy as np

from detection.model_inference import Models, Detection
from detection.violation_logic import (
    check_violations, ViolationResult, _is_rider_region,
)
from utils.box_utils import pad_box, translate_box
from utils.draw_utils import draw_box, draw_violation_banner, COLORS
from utils.ocr_utils import read_plate_checked
from utils.plate_utils import plate_geometry_ok, pick_associated_plate


def process_motorcycle(
    frame:      np.ndarray,
    moto_box:   tuple,
    models:     Models,
    frame_id:   int,
    moto_idx:   int,
    ocr_gpu:    bool = False,
    crop_pad:   float = 0.25,
    annotated_frame: np.ndarray | None = None,
    triple_iou_thresh: float = 0.45,
    triple_min_area_ratio: float = 0.35,
    full_frame: dict | None = None,
    merge_frame: bool = True,
    triple_min_heads: int = 3,
    triple_confirm_conf: float = 0.90,
    debug: bool = False,
    smoothed_violations: list | None = None,
    carry_dets: dict | None = None,
    plate_gate: bool = True,
    plate_min_width: int = 40,
    skip_ocr: bool = False,
    crop_imgsz: int | None = None,
    crop_skip_frac: float = 0.18,
    **legacy,
) -> dict:
    """
    Run the full violation pipeline for one detected bike.

    Parameters
    ----------
    frame       : full BGR video frame (clean — detection/crop/OCR use this)
    moto_box    : (x1,y1,x2,y2) of the bike in the full frame
    models      : loaded single-model Models instance
    frame_id    : current frame number (for logging)
    moto_idx    : index of this bike within the frame
    ocr_gpu     : whether to use GPU for OCR (PaddleOCR + PARSeq)
    crop_pad    : how much to pad the bike crop on each side
    annotated_frame : canvas to draw on (multi-bike stacking); default copy of frame
    triple_iou_thresh : min IoU(triple box, this bike) to associate
    **legacy    : ignored old kwargs (face_helmet_overlap, min_moto_h/w, ...)

    Returns
    -------
    dict with keys:
        annotated_frame   np.ndarray  — frame with boxes + violation banner drawn
        moto_crop         np.ndarray  — annotated crop of just the bike
        plate_crop        np.ndarray | None
        plate_text        str
        violations        list[str]
        result            ViolationResult
        has_violation     bool
    """
    if legacy:
        print(f"[pipeline] NOTE: legacy kwargs ignored: {sorted(legacy)}")
    fh, fw = frame.shape[:2]

    # ── Step 2: Pad and crop the bike region ──────────────────────────────────
    cx1, cy1, cx2, cy2 = pad_box(moto_box, fh, fw, pad=crop_pad)
    crop = frame[cy1:cy2, cx1:cx2].copy()

    if crop.size == 0:
        return _empty_result(frame)

    # ── Step 3: Detect everything within the crop (single forward pass) ───────
    # Crop pass uses upscaling for distant bikes (MIN_CROP_DIM). When the
    # caller already ran detect_all() on the full frame, merge those frame-
    # scale boxes in: a head/plate visible at full-frame scale survives even
    # if the crop-scale pass missed it — this breaks the bike-gated cascade
    # where a slightly-off bike box meant zero helmet/plate evidence.
    # Large bikes are already well resolved by the full-frame pass at 832;
    # running a second YOLO forward on their crop is redundant. Skip it and
    # rely on the frame→crop merge below. Small/distant bikes still get the
    # crop pass (upscaled), where it actually helps. Set crop_skip_frac=0 to
    # always run the crop pass.
    _mx1, _my1, _mx2, _my2 = moto_box
    _bike_short = min(abs(_mx2 - _mx1), abs(_my2 - _my1))
    _skip_crop = (merge_frame and full_frame is not None and crop_skip_frac > 0
                  and _bike_short >= crop_skip_frac * max(1, min(fh, fw)))
    if _skip_crop:
        found = {"helmets": [], "nohelmets": [], "triples": [],
                 "mobiles": [], "plates": []}
    else:
        found = models.detect_in_crop(crop, imgsz=crop_imgsz)
    ch, cw = crop.shape[:2]
    if merge_frame and full_frame:
        for key, thresh in (("helmets", 0.30), ("nohelmets", 0.30),
                            ("plates", 0.45), ("mobiles", 0.45)):
            if full_frame.get(key):
                found[key] = models.merge_frame_into_crop(
                    found[key], full_frame[key], cx1, cy1, cw, ch,
                    iou_thresh=thresh)
        # Triples are whole-bike boxes: merge without strict NMS (at most one
        # per bike), then dedupe near-duplicates at IoU 0.50 — crop-scale and
        # frame-scale passes otherwise draw stacked ghosts (0.65 + 0.50).
        if full_frame.get("triples"):
            extra = Models.frame_to_crop_dets(
                full_frame["triples"], cx1, cy1, cw, ch)
            seen = {(d.box, round(d.conf, 3)) for d in found["triples"]}
            for d in extra:
                if (d.box, round(d.conf, 3)) not in seen:
                    found["triples"].append(d)
            found["triples"] = Models._nms(found["triples"], iou_thresh=0.50)
        # Cross-class helmet/nohelmet resolution must run AFTER the merge,
        # otherwise the same head found at both scales fires both classes.
        found["helmets"], found["nohelmets"] = Models.resolve_helmet_conflict(
            found["helmets"], found["nohelmets"], iou_thresh=0.5)
    fresh_helmets = list(found["helmets"])
    fresh_nohelmets = list(found["nohelmets"])

    # ── Gap-fill from track carry (temporal) ────────────────────────────────
    # `carry_dets`: this bike's recent head boxes in FULL-FRAME coords (≤3
    # frames old, conf-decayed by the caller). If the current pass found
    # NOTHING for a head class, adopt the carried boxes so visuals + verdict
    # survive 1-3 frame detector blinks. Only fills EMPTY classes (never
    # duplicates fresh dets), then re-runs cross-class resolution.
    if carry_dets:
        for _key in ("helmets", "nohelmets"):
            if not found[_key] and carry_dets.get(_key):
                _shifted = Models.frame_to_crop_dets(
                    carry_dets[_key], cx1, cy1, cw, ch)
                if _shifted:
                    found[_key] = _shifted
        found["helmets"], found["nohelmets"] = Models.resolve_helmet_conflict(
            found["helmets"], found["nohelmets"], iou_thresh=0.5)
    def _to_frame(ds):
        return [Detection(cls=d.cls, conf=d.conf, box=(
            d.box[0] + cx1, d.box[1] + cy1, d.box[2] + cx1, d.box[3] + cy1))
            for d in ds]
    # Fresh-only (excludes carried) — avoids stale lock-in when refreshing
    # the track's carry store. Torso-sized ghosts never enter the store:
    # only rider-region heads are worth carrying forward.
    frame_heads = {
        "helmets": _to_frame(
            [d for d in fresh_helmets if _is_rider_region(d.box, ch, cw)]),
        "nohelmets": _to_frame(
            [d for d in fresh_nohelmets if _is_rider_region(d.box, ch, cw)]),
    }
    helmet_dets   = found["helmets"]    # 'with helmet' (cross-class resolved)
    nohelmet_dets = found["nohelmets"]  # 'without helmet' (cross-class resolved)
    triple_dets   = found["triples"]    # whole-bike triple boxes
    mobile_dets   = found["mobiles"]    # OFF by default (D27)
    plate_dets    = found["plates"]     # numberplate

    helmet_boxes   = [d.box for d in helmet_dets]
    nohelmet_boxes = [d.box for d in nohelmet_dets]
    mobile_boxes   = [d.box for d in mobile_dets]

    # Bike itself in crop coords (for triple association)
    mx1, my1, mx2, my2 = moto_box
    bike_box_crop = (mx1 - cx1, my1 - cy1, mx2 - cx1, my2 - cy1)

    # Reject small triple false-positives: a real triple box is a whole-bike
    # box (~bike area). Neighbour-bike slivers inside this crop are small.
    try:
        bw = max(1, mx2 - mx1)
        bh = max(1, my2 - my1)
        bike_area = bw * bh
        triple_dets = [d for d in triple_dets
                       if (d.box[2] - d.box[0]) * (d.box[3] - d.box[1])
                       >= triple_min_area_ratio * bike_area]
    except Exception:
        pass
    triple_boxes   = [d.box for d in triple_dets]

    # ── Step 4: Evaluate violations (pure logic, no CV) ───────────────────────
    result: ViolationResult = check_violations(
        helmet_boxes   = helmet_boxes,
        nohelmet_boxes = nohelmet_boxes,
        triple_boxes   = triple_boxes,
        mobile_boxes   = mobile_boxes,
        crop_h         = crop.shape[0],
        crop_w         = crop.shape[1],
        bike_box_crop  = bike_box_crop,
        triple_iou_thresh = triple_iou_thresh,
    )

    # ── Triple head-count confirmation ──────────────────────────────────────
    # The triple detector fires on couples and even single riders with
    # backpacks (backpack ≈ third person). Triple riding means 3 PEOPLE =
    # 3 heads. Unless the triple box itself is very confident, require at
    # least `triple_min_heads` detected heads (helmet + no-helmet) before
    # keeping the violation. Prevents the ~80% triple false-positive rate
    # seen on video while keeping obvious triples.
    if "Triple Riding" in result.violations:
        # Use position-filtered heads: torso-sized helmet ghosts (whole upper
        # body firing 'with helmet') must not confirm a triple.
        n_heads = result.valid_helmet_count + result.valid_nohelmet_count
        best_triple = max((d.conf for d in triple_dets), default=0.0)
        # Keep only with 3+ rider-region heads, or a very confident triple
        # box AND at least one real head (guards pure-ghost triples).
        # The 0.70 bypass fired at 0.7-0.8 on plain 2-rider bikes — 0.90.
        keep = (n_heads >= triple_min_heads) or (
            best_triple >= triple_confirm_conf and n_heads >= 1)
        if not keep:
            result.violations = [v for v in result.violations if v != "Triple Riding"]
            result.triple_count = 0

    # ── Temporal smoothing (tracker verdict) ────────────────────────────────
    # The per-frame detector flickers (same head flips helmet↔nohelmet, or
    # vanishes for a few frames). The caller tracks bikes across frames and
    # passes the majority verdict; adopt it for banner/logging/return while
    # keeping the raw verdict for the tracker's history update.
    raw_violations = list(result.violations)
    if smoothed_violations is not None:
        if "Triple Riding" in result.violations and "Triple Riding" not in smoothed_violations:
            result.triple_count = 0
        result.violations = list(smoothed_violations)

    # ── Step 5: OCR the plate if there is any violation ───────────────────────
    plate_text  = ""
    plate_conf  = 0.0
    plate_crop  = None
    abs_plate_box = None
    plate_sharpness = 0.0
    plate_reason = "no_plate"

    if result.violations and plate_dets:
        best_plate = None
        if plate_gate:
            # P0: only consider plate boxes that are plate-shaped AND belong to
            # THIS bike (not a neighbour/background plate in the padded crop).
            geo_ok = [d for d in plate_dets
                      if plate_geometry_ok(d.box, min_width=plate_min_width)[0]]
            idx, _assoc = pick_associated_plate(
                [(d.box, d.conf) for d in geo_ok], bike_box_crop,
                min_containment=0.35)
            if idx >= 0:
                best_plate = geo_ok[idx]
            else:
                plate_reason = "no_associated_plate"
        else:
            # --no_plate_gate restores the old behaviour exactly: highest-conf
            # plate anywhere in the padded crop, no rejection.
            best_plate = max(plate_dets, key=lambda d: d.conf)
            plate_reason = "gate_off"

        if best_plate is not None:
            # Translate crop-relative box → full-frame coordinates
            abs_plate_box = translate_box(best_plate.box, cx1, cy1)
            px1, py1, px2, py2 = pad_box(abs_plate_box, fh, fw, pad=0.05)
            plate_crop = frame[py1:py2, px1:px2].copy()
            # Sharpness drives cross-frame consensus (sharp frames win).
            try:
                _gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
                plate_sharpness = float(cv2.Laplacian(_gray, cv2.CV_64F).var())
            except Exception:
                plate_sharpness = 0.0
            if skip_ocr:
                # Caller already has a confident plate for this track and is
                # throttling OCR. Still keep the crop/box for evidence + drawing,
                # but skip the expensive OCR call (the dominant CPU cost).
                plate_reason = "ocr_skipped"
            else:
                plate_text, plate_conf, _status, plate_reason = read_plate_checked(
                    plate_crop, gpu=ocr_gpu, gate=plate_gate)
                if plate_gate and plate_reason != "ok":
                    # Rejected (logo / too small / implausible): never log a
                    # bogus plate text or save a non-plate crop as evidence.
                    plate_text, plate_conf = "", 0.0
                    plate_crop = None
                    abs_plate_box = None

    # ── Draw annotations onto the canvas (not the clean frame) ───────────────
    canvas = annotated_frame if annotated_frame is not None else frame
    annotated = canvas.copy()

    # Bike box
    moto_label = "BIKE"
    if result.violations:
        moto_label = "⚠ " + " | ".join(result.violations)
    draw_box(annotated, moto_box, moto_label,
             COLORS["violation"] if result.violations else COLORS["motorcycle"],
             thickness=3)

    # Helmets (green) + bare heads (red — direct evidence)
    for d in helmet_dets:
        fb = translate_box(d.box, cx1, cy1)
        draw_box(annotated, fb, f"Helmet {d.conf:.2f}", COLORS["helmet"])
    for d in nohelmet_dets:
        fb = translate_box(d.box, cx1, cy1)
        draw_box(annotated, fb, f"NoHelmet {d.conf:.2f}", COLORS["no_helmet"])
    # Triple boxes only when the violation survived confirmation — rejected
    # triple ghosts (couples, backpacks) are not drawn, keeping the frame
    # readable. Helmet/nohelmet boxes are always drawn (evidence + debug).
    triple_to_draw = triple_dets if "Triple Riding" in result.violations else []
    for d in triple_to_draw:
        fb = translate_box(d.box, cx1, cy1)
        draw_box(annotated, fb, f"Triple {d.conf:.2f}", COLORS["triple"])
    for d in mobile_dets:
        fb = translate_box(d.box, cx1, cy1)
        draw_box(annotated, fb, f"Mobile {d.conf:.2f}", COLORS["mobile"])

    # Plate box
    if abs_plate_box:
        draw_box(annotated, abs_plate_box,
                 f"Plate: {plate_text or '?'}", COLORS["plate"])

    # Top banner if violations present — offset by moto_idx so banners stack
    # instead of overwriting each other when multiple bikes are in frame.
    if result.violations:
        draw_violation_banner(
            annotated,
            result.violations,
            result.valid_helmet_count,
            result.unhelmeted_count,
            y_offset=moto_idx,
        )

    # Extract annotated bike crop for saving
    moto_crop = annotated[cy1:cy2, cx1:cx2].copy()

    if debug:
        def _desc(ds):
            return [(round(d.conf, 2), d.box,
                     round((d.box[2] - d.box[0]) / max(1, cw), 2)) for d in ds]
        print(f"[debug f{frame_id} b{moto_idx}] crop={cw}x{ch} "
              f"helmets={_desc(helmet_dets)} nohelmets={_desc(nohelmet_dets)} "
              f"valid_H={result.valid_helmet_count} valid_NH={result.valid_nohelmet_count} "
              f"triples={_desc(triple_dets)} raw={raw_violations} viol={result.violations} "
              f"plate={plate_text!r}({plate_conf:.2f}) reason={plate_reason} "
              f"sharp={plate_sharpness:.0f}")

    return {
        "annotated_frame" : annotated,
        "moto_crop"       : moto_crop,
        "plate_crop"      : plate_crop,
        "plate_text"      : plate_text,
        "plate_conf"      : plate_conf,
        "plate_sharpness" : plate_sharpness,
        "plate_reason"    : plate_reason,
        "violations"      : result.violations,
        "raw_violations"  : raw_violations,
        "frame_heads"     : frame_heads,
        "result"          : result,
        "has_violation"   : len(result.violations) > 0,
    }


def _empty_result(frame: np.ndarray) -> dict:
    """Return a no-op result when the crop is invalid."""
    return {
        "annotated_frame" : frame,
        "moto_crop"       : None,
        "plate_crop"      : None,
        "plate_text"      : "",
        "plate_conf"      : 0.0,
        "plate_sharpness" : 0.0,
        "plate_reason"    : "empty_crop",
        "violations"      : [],
        "raw_violations"  : [],
        "frame_heads"     : {"helmets": [], "nohelmets": []},
        "result"          : ViolationResult(),
        "has_violation"   : False,
    }
