"""Clip-level evaluation for the traffic-violation pipeline.

Scores a ``detect.py`` run (CSV + optional ``profile.json``) against a
ground-truth JSON. Reports plate reads (exact match, CER, precision/recall),
violation types (per-type + micro precision/recall/F1) and latency.

Usage (from the repo root):
    python evaluate.py --csv output/perf_check3/violations_log.csv \
        --profile output/perf_check3/profile.json \
        --gt evaluation/ground_truth.json

    python evaluate.py --video video-2.mp4 --gt evaluation/ground_truth.json --run

    python evaluate.py --init-gt --from-csv output/perf_check3/violations_log.csv \
        --video video-2.mp4 --out evaluation/ground_truth.json

Ground-truth JSON (single video):
    {
      "video": "video-2.mp4",
      "notes": "verify each plate before citing",
      "tracks": [
        {"track_id": 3, "text": "MP04ZR7493",
         "violations": ["No Helmet"], "frame_start": 12, "frame_end": 90},
        {"track_id": 7, "text": "MP04YK0621",
         "violations": ["No Helmet"], "frame_start": 55, "frame_end": 140}
      ],
      "plates": [
        {"text": "MP04ZR7493", "violations": ["No Helmet"]},
        {"text": "MP04YK0621", "violations": ["No Helmet"]}
      ],
      "expected_violation_types": ["No Helmet"]
    }

``tracks`` is optional; when present it enables per-track scoring and ID
matching. ``plates`` may be omitted if every track has a ``text``. Multiple
videos may be wrapped as ``{"videos": {"<name>": {...}}}``; pass ``--video``
to select one. Plates may also be bare strings.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils.plate_utils import clean, levenshtein

CSV_FIELDS = [
    "timestamp", "run_id", "frame_id", "track_id", "violations",
    "plate_text", "plate_status", "plate_conf", "helmet_count", "face_count",
    "valid_helmet_count", "unhelmeted_count", "confidence", "model_version",
    "camera_id", "violation_image", "plate_image",
]
VIOLATION_ALIASES = {
    "nohelmet": "No Helmet", "withouthelmet": "No Helmet",
    "helmetless": "No Helmet", "nohelmetdetected": "No Helmet",
    "withhelmet": "Helmet", "helmet": "Helmet",
    "tripleriding": "Triple Riding", "triple": "Triple Riding",
    "mobileuse": "Mobile Use", "usingmobile": "Mobile Use",
    "mobile": "Mobile Use",
}


def canon_type(value: str) -> str:
    """Canonicalise a violation label (``no-helmet`` -> ``No Helmet``)."""
    raw = re.sub(r"[^a-z0-9]+", "", str(value or "").lower())
    return VIOLATION_ALIASES.get(raw, str(value or "").strip().title())


def split_violations(value: str) -> set:
    """Parse a CSV ``violations`` cell (``;``/``|``/``,``/``+`` separated)."""
    if not value:
        return set()
    parts = re.split(r"\s*(?:;|\||,|\+|/)\s*", str(value))
    return {canon_type(p) for p in parts if p and p.strip()}


def cer(a: str, b: str) -> float:
    """Character error rate normalised by the longer string."""
    a, b = clean(a), clean(b)
    if not a and not b:
        return 0.0
    return levenshtein(a, b) / max(1, max(len(a), len(b)))


def read_rows(csv_path: Path, status: str = "confirmed",
              require_plate: bool = True) -> list:
    """Load rows from a detect.py CSV.

    ``require_plate=False`` keeps tracks whose plate was unreadable, which is
    what per-track scoring and ``--init-gt --tracks`` need for completeness.
    """
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            st = (row.get("plate_status") or "").strip().lower()
            if status == "confirmed" and st != "confirmed":
                continue
            plate = clean(row.get("plate_text", ""))
            if require_plate and not plate:
                continue
            try:
                conf = float(row.get("plate_conf") or 0.0)
            except ValueError:
                conf = 0.0
            rows.append({
                "plate": plate,
                "status": st or "unknown",
                "conf": conf,
                "violations": split_violations(row.get("violations", "")),
                "frame_id": row.get("frame_id"),
                "track_id": row.get("track_id"),
            })
    return rows


def aggregate_plates(rows: list, min_rows: int = 3) -> dict:
    """Group rows by plate text; drop plates seen fewer than ``min_rows``."""
    groups = {}
    for row in rows:
        g = groups.setdefault(row["plate"], {
            "plate": row["plate"], "count": 0,
            "violations": set(), "confs": [], "statuses": set(),
        })
        g["count"] += 1
        g["violations"] |= row["violations"]
        g["confs"].append(row["conf"])
        g["statuses"].add(row["status"])
    out = {}
    for plate, g in groups.items():
        if g["count"] < max(1, min_rows):
            continue
        g["mean_conf"] = sum(g["confs"]) / len(g["confs"])
        g.pop("confs", None)
        out[plate] = g
    return out


def has_persistent_tracks(rows: list) -> bool:
    """Heuristic: do ``track_id`` values identify real (persistent) tracks?

    Old CSVs wrote ``moto_idx`` (0..N-1) into ``track_id``, which repeats every
    frame. Persistent tracker IDs each cover a small slice of the clip. Detect
    this so ``--group-by auto`` doesn't merge unrelated bikes from old logs.
    """
    ids = [r["track_id"] for r in rows if r.get("track_id") not in ("", None)]
    if len(ids) < 2:
        return False
    counts = Counter(ids)
    if len(counts) < 5:
        return False
    vals = sorted(counts.values())
    median = vals[len(vals) // 2]
    return median <= max(3, 0.10 * len(rows))


def aggregate_tracks(rows: list, min_tracks: int = 1,
                     plate_status: str = "confirmed") -> dict:
    """Collapse rows into one record per persistent ``track_id``.

    The plate is the most frequently observed (then highest-conf) confirmed
    read on that track; violations are the union across all rows; ``rows`` is
    the number of emitted log rows (one per violation type after dedup).
    """
    groups: dict = {}
    for row in rows:
        tid = str(row.get("track_id") or "").strip()
        if not tid:
            continue
        g = groups.setdefault(tid, {
            "track_id": tid, "plates": Counter(), "plate_conf": {},
            "violations": set(), "rows": 0, "frames": [],
        })
        g["rows"] += 1
        g["violations"] |= row["violations"]
        ok_status = (plate_status == "any"
                     or row.get("status") == plate_status)
        if row.get("plate") and ok_status:
            g["plates"][row["plate"]] += 1
            g["plate_conf"][row["plate"]] = max(
                g["plate_conf"].get(row["plate"], 0.0), row.get("conf", 0.0))
        try:
            g["frames"].append(int(row["frame_id"]))
        except (TypeError, ValueError):
            pass

    out = {}
    for tid, g in groups.items():
        if g["rows"] < max(1, min_tracks):
            continue
        plate = ""
        if g["plates"]:
            plate = sorted(
                g["plates"].items(),
                key=lambda kv: (kv[1], g["plate_conf"].get(kv[0], 0.0)),
                reverse=True)[0][0]
        frames = g["frames"]
        out[tid] = {
            "track_id": tid,
            "plate": plate,
            "violations": set(g["violations"]),
            "rows": g["rows"],
            "mean_conf": g["plate_conf"].get(plate, 0.0),
            "frame_start": min(frames) if frames else None,
            "frame_end": max(frames) if frames else None,
        }
    return out


def tracks_to_plate_groups(tracks: dict, min_tracks: int = 1) -> dict:
    """Group per-track records by consensus plate for plate metrics."""
    groups: dict = {}
    for t in tracks.values():
        plate = t.get("plate") or ""
        if not plate:
            continue
        g = groups.setdefault(plate, {
            "plate": plate, "count": 0, "violations": set(),
            "confs": [], "statuses": {"confirmed"},
        })
        g["count"] += 1
        g["violations"] |= t["violations"]
        g["confs"].append(t.get("mean_conf", 0.0))
    out = {}
    for plate, g in groups.items():
        if g["count"] < max(1, min_tracks):
            continue
        g["mean_conf"] = sum(g["confs"]) / len(g["confs"])
        g.pop("confs", None)
        out[plate] = g
    return out


def dedup_metrics(rows: list) -> dict:
    """Count repeated ``(track_id, violation)`` pairs (should be zero post-dedup)."""
    pairs = Counter(
        (str(r.get("track_id") or ""), v)
        for r in rows for v in r["violations"]
        if r.get("track_id") not in ("", None))
    duplicates = sum(c - 1 for c in pairs.values() if c > 1)
    return {
        "unique_pairs": len(pairs),
        "duplicate_rows": duplicates,
        "dedup_ok": duplicates == 0,
    }


def _frame_overlap(a: dict, b: dict) -> float:
    """Temporal IoU between two track frame spans (0 if unknown)."""
    a0, a1 = a.get("frame_start"), a.get("frame_end")
    b0, b1 = b.get("frame_start"), b.get("frame_end")
    if None in (a0, a1, b0, b1):
        return 0.0
    inter = max(0, min(a1, b1) - max(a0, b0) + 1)
    union = max(a1, b1) - min(a0, b0) + 1
    return inter / union if union > 0 else 0.0


def track_metrics(gt_tracks: list, pred_tracks: dict,
                  max_cer: float = 0.25) -> dict:
    """Per-track matching: ID match first, then plate/frame overlap."""
    gt_tracks = [
        {**t, "violations": set(t.get("violations") or []),
         "text": t.get("text") or t.get("plate") or ""}
        for t in gt_tracks
    ]
    pred = {str(k): v for k, v in pred_tracks.items()}
    gt_by_id = {
        str(t["track_id"]): t for t in gt_tracks
        if t.get("track_id") not in (None, "")}
    used_pred: set = set()
    matches = []

    # 1) Exact persistent-ID matches.
    for tid, g in gt_by_id.items():
        p = pred.get(tid)
        if p is None:
            continue
        c = cer(g.get("text", ""), p["plate"]) if (g.get("text") and p["plate"]) else 1.0
        matches.append({"gt": g, "pred": p, "cer": c,
                        "exact": c == 0.0, "by": "id"})
        used_pred.add(tid)

    # 2) Remaining tracks by plate CER, then temporal overlap.
    remaining_gt = [g for g in gt_tracks
                    if str(g.get("track_id")) not in gt_by_id]
    candidates = []
    for g in remaining_gt:
        for tid, p in pred.items():
            if tid in used_pred:
                continue
            c = cer(g.get("text", ""), p["plate"]) if (g.get("text") and p["plate"]) else 1.0
            ov = _frame_overlap(g, p)
            if c <= max_cer or ov >= 0.30:
                candidates.append((c - 0.25 * ov, c, ov, g, tid))
    candidates.sort(key=lambda x: x[0])
    used_gt: set = set()
    for _score, c, _ov, g, tid in candidates:
        gid = str(g.get("track_id"))
        if gid in used_gt or tid in used_pred:
            continue
        used_gt.add(gid)
        used_pred.add(tid)
        matches.append({"gt": g, "pred": pred[tid], "cer": c,
                        "exact": c == 0.0, "by": "plate"})

    matched_gt_ids = {str(m["gt"].get("track_id")) for m in matches}
    unmatched_gt = [g for g in gt_tracks
                    if str(g.get("track_id")) not in matched_gt_ids]
    unmatched_pred = [p for tid, p in pred.items() if tid not in used_pred]

    # Track-level violation P/R/F1.
    all_types = set()
    for g in gt_tracks:
        all_types |= g["violations"]
    for p in pred.values():
        all_types |= p["violations"]
    per_type, tp, fp, fn = {}, 0, 0, 0
    for t in sorted(all_types):
        t_tp = sum(1 for m in matches
                   if t in m["gt"]["violations"]
                   and t in m["pred"]["violations"])
        gt_has = sum(1 for g in gt_tracks if t in g["violations"])
        pred_has = sum(1 for p in pred.values() if t in p["violations"])
        t_fp, t_fn = max(0, pred_has - t_tp), max(0, gt_has - t_tp)
        per_type[t] = _prf(t_tp, t_fp, t_fn)
        tp, fp, fn = tp + t_tp, fp + t_fp, fn + t_fn

    n_gt, n_pred = len(gt_tracks), len(pred)
    exact = sum(1 for m in matches if m["exact"])
    return {
        "n_gt": n_gt,
        "n_pred": n_pred,
        "matched": len(matches),
        "id_matched": sum(1 for m in matches if m["by"] == "id"),
        "plate_exact": exact,
        "plate_exact_rate": exact / n_gt if n_gt else 0.0,
        "mean_cer_matched": (sum(m["cer"] for m in matches) / len(matches)
                             if matches else 0.0),
        "violations": {"per_type": per_type, "micro": _prf(tp, fp, fn)},
        "matches": [
            {"gt_id": m["gt"].get("track_id"),
             "pred_id": m["pred"]["track_id"],
             "gt": m["gt"].get("text", ""),
             "pred": m["pred"]["plate"],
             "cer": m["cer"], "exact": m["exact"], "by": m["by"],
             "gt_violations": sorted(m["gt"]["violations"]),
             "pred_violations": sorted(m["pred"]["violations"])}
            for m in matches
        ],
        "unmatched_gt": [
            {"track_id": g.get("track_id"), "text": g.get("text", ""),
             "violations": sorted(g["violations"])}
            for g in unmatched_gt
        ],
        "unmatched_pred": [
            {"track_id": p["track_id"], "plate": p["plate"],
             "rows": p["rows"], "violations": sorted(p["violations"])}
            for p in sorted(unmatched_pred, key=lambda x: str(x["track_id"]))
        ],
    }


def load_gt(path: Path, video: str = "") -> dict:
    """Load the ground-truth block for one video."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    entry = data
    if "videos" in data:
        videos = data["videos"]
        key = ""
        if video:
            key = next((k for k in videos
                        if k == video or Path(k).name == Path(video).name), "")
        if not key and len(videos) == 1:
            key = next(iter(videos))
        if not key:
            raise ValueError(
                f"--video is required; ground truth has {list(videos)}")
        entry = videos[key]

    tracks = []
    for item in entry.get("tracks", []):
        if isinstance(item, str):
            item = {"text": item}
        text = clean(item.get("text") or item.get("plate", ""))
        tid = item.get("track_id")
        tracks.append({
            "track_id": (int(tid) if str(tid).strip().isdigit() else tid),
            "text": text,
            "violations": {canon_type(v) for v in item.get("violations", [])},
            "frame_start": item.get("frame_start"),
            "frame_end": item.get("frame_end"),
        })

    plates = []
    for item in entry.get("plates", []):
        if isinstance(item, str):
            item = {"text": item}
        text = clean(item.get("text", ""))
        if not text:
            continue
        plates.append({
            "text": text,
            "violations": {canon_type(v) for v in item.get("violations", [])},
        })

    # Tracks are authoritative: derive plates/types when the JSON only has
    # per-track annotations (new --init-gt --tracks format).
    if tracks and not plates:
        by_plate: dict = {}
        for t in tracks:
            if not t["text"]:
                continue
            by_plate.setdefault(t["text"], set()).update(t["violations"])
        plates = [{"text": text, "violations": vs}
                  for text, vs in sorted(by_plate.items())]

    expected = entry.get("expected_violation_types", [])
    if not expected and tracks:
        expected = sorted({v for t in tracks for v in t["violations"]})
    return {
        "video": entry.get("video") or video,
        "notes": entry.get("notes", ""),
        "plates": plates,
        "tracks": tracks,
        "has_tracks": bool(tracks),
        "expected_violation_types": {canon_type(v) for v in expected},
    }


def match_plates(gt_plates: list, pred_groups: dict,
                 max_cer: float = 0.25) -> dict:
    """Greedy one-to-one match of GT plates to predicted plate groups."""
    preds = sorted(pred_groups.values(), key=lambda p: -p["count"])
    pairs = []
    for gi, gt in enumerate(gt_plates):
        for pred in preds:
            c = cer(gt["text"], pred["plate"])
            if c <= max_cer:
                pairs.append((c, gi, pred["plate"]))
    pairs.sort(key=lambda x: (x[0], -pred_groups[x[2]]["count"]))

    used_gt, used_pred, matches = set(), set(), []
    for c, gi, plate in pairs:
        if gi in used_gt or plate in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(plate)
        gt = gt_plates[gi]
        pred = pred_groups[plate]
        matches.append({
            "gt": gt, "pred": pred, "cer": c, "exact": c == 0.0,
        })
    matches.sort(key=lambda m: m["gt"]["text"])
    return {
        "matches": matches,
        "unmatched_gt": [g for i, g in enumerate(gt_plates) if i not in used_gt],
        "unmatched_pred": [p for k, p in pred_groups.items() if k not in used_pred],
    }


def plate_metrics(matched: dict, n_gt: int, n_pred: int) -> dict:
    """Plate exact-match / CER / precision / recall / F1."""
    ms = matched["matches"]
    n_match = len(ms)
    exact = sum(1 for m in ms if m["exact"])
    cer_matched = sum(m["cer"] for m in ms)
    cer_all = cer_matched + len(matched["unmatched_gt"])
    precision = n_match / n_pred if n_pred else 0.0
    recall = n_match / n_gt if n_gt else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {
        "n_gt": n_gt,
        "n_pred": n_pred,
        "matched": n_match,
        "exact": exact,
        "exact_rate": exact / n_gt if n_gt else 0.0,
        "mean_cer_matched": cer_matched / n_match if n_match else 0.0,
        "mean_cer_all": cer_all / n_gt if n_gt else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1}


def violation_metrics(matched: dict, gt_types: set, pred_groups: dict) -> dict:
    """Per-type and micro violation precision/recall/F1.

    Each GT plate is an instance for every type it carries. Unmatched GT
    plates count as false negatives; unmatched predicted plates as false
    positives, so spurious tracks are penalised.
    """
    gt_instances = [m["gt"] for m in matched["matches"]] + matched["unmatched_gt"]
    pred_instances = [m["pred"] for m in matched["matches"]] + matched["unmatched_pred"]
    all_pred_types = set()
    for p in pred_groups.values():
        all_pred_types |= p["violations"]
    all_types = set(gt_types) | all_pred_types
    for g in gt_instances:
        all_types |= g["violations"]

    per_type = {}
    tp = fp = fn = 0
    pairs = matched["matches"]
    for t in sorted(all_types):
        t_tp = sum(1 for m in pairs
                   if t in m["gt"]["violations"]
                   and t in m["pred"]["violations"])
        pred_has = sum(1 for p in pred_instances if t in p["violations"])
        gt_has = sum(1 for g in gt_instances if t in g["violations"])
        t_fp = pred_has - t_tp
        t_fn = gt_has - t_tp
        per_type[t] = _prf(max(0, t_tp), max(0, t_fp), max(0, t_fn))
        tp += max(0, t_tp)
        fp += max(0, t_fp)
        fn += max(0, t_fn)

    gt_type_set = set(gt_types)
    for g in gt_instances:
        gt_type_set |= g["violations"]
    missing = sorted(gt_type_set - all_pred_types)
    unexpected = sorted(all_pred_types - gt_type_set)
    return {
        "per_type": per_type,
        "micro": _prf(tp, fp, fn),
        "missing_expected_types": missing,
        "unexpected_types": unexpected,
    }


def latency_metrics(profile_path: Path) -> dict:
    """Extract throughput/latency from a detect.py profile.json."""
    data = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    frames = int(data.get("frames") or 0)
    elapsed = float(data.get("elapsed_s") or 0.0)
    ocr = data.get("ocr") or {}
    calls = int(ocr.get("read_calls") or 0)
    secs = float(ocr.get("read_secs") or 0.0)
    return {
        "frames": frames,
        "elapsed_s": elapsed,
        "fps": frames / elapsed if elapsed else 0.0,
        "detect_all_s": float(data.get("detect_all_s") or 0.0),
        "process_s": float(data.get("process_s") or 0.0),
        "write_s": float(data.get("write_s") or 0.0),
        "other_s": float(data.get("other_s") or 0.0),
        "ocr_read_calls": calls,
        "ocr_read_secs": secs,
        "ms_per_read": (secs / calls * 1000.0) if calls else 0.0,
        "paddle_calls": int(ocr.get("paddle_calls") or 0),
        "parseq_calls": int(ocr.get("parseq_calls") or 0),
    }


def evaluate_run(csv_path: Path, gt: dict, profile_path: Path = None,
                 status: str = "confirmed", min_rows: int = 3,
                 max_cer: float = 0.25, group_by: str = "auto",
                 min_tracks: int = 1) -> dict:
    """Compute the full report for one run.

    ``group_by='auto'`` uses persistent track IDs when the CSV looks like it
    came from the tracker, otherwise it falls back to plate grouping (old
    logs that stored ``moto_idx`` in ``track_id``).
    """
    rows_all = read_rows(csv_path, status="any", require_plate=False)
    rows_plate = [r for r in rows_all if r.get("plate")
                  and (status == "any" or r.get("status") == "confirmed")]
    gt_plates = gt.get("plates") or []
    if not gt_plates and gt.get("tracks"):
        by_plate: dict = {}
        for t in gt["tracks"]:
            text = t.get("text") or t.get("plate") or ""
            if text:
                by_plate.setdefault(text, set()).update(
                    t.get("violations") or [])
        gt_plates = [{"text": k, "violations": v}
                     for k, v in sorted(by_plate.items())]
    persistent = has_persistent_tracks(rows_all)
    has_ids = any(r.get("track_id") not in ("", None) for r in rows_all)
    mode = "track" if (
        group_by == "track"
        or (group_by == "auto"
            and (persistent or (gt.get("tracks") and has_ids)))) else "plate"

    track_report = None
    track_note = ""
    if mode == "track":
        rows = rows_all
        pred_tracks = aggregate_tracks(
            rows, min_tracks=min_tracks,
            plate_status=(status if status in ("confirmed", "any") else "confirmed"))
        pred = tracks_to_plate_groups(pred_tracks, min_tracks=1)
        if gt.get("tracks"):
            track_report = track_metrics(
                gt["tracks"], pred_tracks, max_cer=max_cer)
        else:
            track_note = "CSV has persistent tracks but GT has no `tracks` block."
    else:
        rows = rows_plate
        pred = aggregate_plates(rows, min_rows=min_rows)
        if gt.get("tracks"):
            track_note = ("GT has `tracks` but the CSV has no persistent "
                          "track IDs; scoring plates only.")

    matched = match_plates(gt_plates, pred, max_cer=max_cer)
    report = {
        "video": gt.get("video", ""),
        "ground_truth": gt.get("notes", ""),
        "csv": str(csv_path),
        "settings": {
            "status": status, "min_rows": min_rows, "max_cer": max_cer,
            "group_by": mode, "min_tracks": min_tracks,
        },
        "rows": len(rows),
        "tracks_seen": len({r["track_id"] for r in rows
                            if r.get("track_id") not in ("", None)}),
        "dedup": dedup_metrics(rows_all),
        "track_note": track_note,
        "plates": plate_metrics(matched, len(gt_plates), len(pred)),
        "violations": violation_metrics(
            matched, gt.get("expected_violation_types", set()), pred),
        "plate_matches": [
            {
                "gt": m["gt"]["text"],
                "pred": m["pred"]["plate"],
                "cer": m["cer"],
                "exact": m["exact"],
                "gt_violations": sorted(m["gt"]["violations"]),
                "pred_violations": sorted(m["pred"]["violations"]),
                "pred_rows": m["pred"]["count"],
                "pred_conf": m["pred"]["mean_conf"],
            }
            for m in matched["matches"]
        ],
        "unmatched_gt_plates": [g["text"] for g in matched["unmatched_gt"]],
        "unmatched_pred_plates": [
            {"plate": p["plate"], "rows": p["count"],
             "conf": p["mean_conf"], "violations": sorted(p["violations"])}
            for p in sorted(matched["unmatched_pred"],
                            key=lambda x: -x["count"])
        ],
    }
    if track_report is not None:
        report["tracks"] = track_report
    if profile_path and Path(profile_path).exists():
        report["latency"] = latency_metrics(Path(profile_path))
    return report


def render_markdown(report: dict) -> str:
    """Human-readable Markdown report."""
    p = report["plates"]
    v = report["violations"]
    m = v["micro"]
    lines = [
        f"# Clip evaluation — {report.get('video') or Path(report['csv']).parent.name}",
        "",
        f"- CSV: `{report['csv']}`",
        f"- Rows used: {report['rows']} (plate_status={report['settings']['status']}, "
        f"min_rows={report['settings']['min_rows']}, "
        f"min_tracks={report['settings'].get('min_tracks', 1)})",
        f"- Grouping: **{report['settings'].get('group_by', 'plate')}** — "
        f"duplicate (track, violation) rows: "
        f"**{(report.get('dedup') or {}).get('duplicate_rows', 0)}**",
    ]
    if report.get("ground_truth"):
        lines.append(f"- Ground truth note: {report['ground_truth']}")
    if report.get("track_note"):
        lines.append(f"- Track note: {report['track_note']}")
    lines += [
        "",
        "## Plates",
        "",
        "| Ground truth | Best predicted | CER | Exact | GT violations | Pred violations |",
        "|---|---|---:|:---:|---|---|",
    ]
    for x in report["plate_matches"]:
        lines.append(
            f"| {x['gt']} | {x['pred']} | {x['cer']:.3f} | "
            f"{'yes' if x['exact'] else 'no'} | "
            f"{', '.join(x['gt_violations']) or '—'} | "
            f"{', '.join(x['pred_violations']) or '—'} |")
    if report["unmatched_gt_plates"]:
        lines.append(f"| {', '.join(report['unmatched_gt_plates'])} | "
                     f"(missed) | 1.000 | no | — | — |")
    lines += [
        "",
        f"- Exact-match rate: **{p['exact']}/{p['n_gt']} "
        f"({p['exact_rate']:.1%})**",
        f"- Mean CER (matched): **{p['mean_cer_matched']:.3f}** "
        f"(all GT: {p['mean_cer_all']:.3f})",
        f"- Plate precision / recall / F1: "
        f"**{p['precision']:.3f} / {p['recall']:.3f} / {p['f1']:.3f}** "
        f"({p['matched']} matched of {p['n_pred']} predicted, {p['n_gt']} GT)",
        "",
        "## Violations",
        "",
        "| Type | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in v["per_type"].items():
        lines.append(
            f"| {name} | {s['tp']} | {s['fp']} | {s['fn']} | "
            f"{s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} |")
    lines += [
        f"| **micro** | **{m['tp']}** | **{m['fp']}** | **{m['fn']}** | "
        f"**{m['precision']:.3f}** | **{m['recall']:.3f}** | **{m['f1']:.3f}** |",
        "",
    ]
    if v["missing_expected_types"]:
        lines.append(f"- Missing expected types: {', '.join(v['missing_expected_types'])}")
    if v["unexpected_types"]:
        lines.append(f"- Unexpected predicted types: {', '.join(v['unexpected_types'])}")
    tr = report.get("tracks")
    if tr:
        tv = tr["violations"]["micro"]
        lines += [
            "",
            "## Tracks",
            "",
            f"- Track matches: **{tr['matched']}/{tr['n_gt']}** GT tracks "
            f"({tr['id_matched']} by persistent ID), {tr['n_pred']} predicted",
            f"- Plate exact on matched tracks: **{tr['plate_exact']}/{tr['n_gt']} "
            f"({tr['plate_exact_rate']:.1%})**, mean CER "
            f"{tr['mean_cer_matched']:.3f}",
            f"- Track-level violation P/R/F1: **{tv['precision']:.3f} / "
            f"{tv['recall']:.3f} / {tv['f1']:.3f}**",
            "",
            "| GT ID | Pred ID | GT plate | Pred plate | By | CER | Violations |",
            "|---:|---:|---|---|:---:|---:|---|",
        ]
        for m in tr["matches"]:
            vs = sorted(set(m["gt_violations"]) | set(m["pred_violations"]))
            lines.append(
                f"| {m['gt_id']} | {m['pred_id']} | {m['gt'] or '—'} | "
                f"{m['pred'] or '—'} | {m['by']} | {m['cer']:.3f} | "
                f"{', '.join(vs) or '—'} |")
        if tr["unmatched_gt"]:
            lines.append("")
            lines.append("- Missed GT tracks: " + ", ".join(
                f"{x['track_id']} ({x['text'] or 'no plate'})"
                for x in tr["unmatched_gt"]))
        if tr["unmatched_pred"]:
            lines.append("- Spurious predicted tracks: " + ", ".join(
                f"{x['track_id']} ({x['plate'] or 'no plate'})"
                for x in tr["unmatched_pred"]))
    if report["unmatched_pred_plates"]:
        top = report["unmatched_pred_plates"][:10]
        lines += ["", "### Spurious predicted plates (top 10)", "",
                  "| Plate | Rows | Conf | Violations |", "|---|---:|---:|---|"]
        for x in top:
            lines.append(f"| {x['plate']} | {x['rows']} | {x['conf']:.2f} | "
                         f"{', '.join(x['violations']) or '—'} |")
    lat = report.get("latency")
    if lat:
        lines += [
            "",
            "## Latency",
            "",
            f"- Frames: {lat['frames']} — elapsed **{lat['elapsed_s']:.1f} s** "
            f"(**{lat['fps']:.2f} fps**)",
            f"- Stages: detect {lat['detect_all_s']:.1f}s, process "
            f"{lat['process_s']:.1f}s, write {lat['write_s']:.1f}s, "
            f"other {lat['other_s']:.1f}s",
            f"- OCR: {lat['ocr_read_calls']} reads, {lat['ocr_read_secs']:.1f}s "
            f"({lat['ms_per_read']:.0f} ms/read), Paddle {lat['paddle_calls']}, "
            f"PARSeq {lat['parseq_calls']}",
        ]
    lines.append("")
    return "\n".join(lines)


def write_reports(report: dict, out_base: Path) -> tuple:
    """Write JSON + Markdown next to each other; return both paths."""
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_base.with_suffix(".json")
    md_path = out_base.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


def init_gt(csv_path: Path, video: str = "", top_k: int = 5,
            min_count: int = 20, tracks: bool = False,
            min_track_rows: int = 1) -> dict:
    """Build a GT template from one run.

    ``tracks=True`` emits one entry per persistent ``track_id`` (complete-clip
    annotation template with frame spans). The default keeps the legacy
    plate-only template. Both are auto-generated: verify before citing.
    """
    base = {
        "video": video or Path(csv_path).parent.name,
        "notes": ("AUTO-GENERATED from one run — verify every track/plate "
                  "and frame span before citing."),
    }
    if tracks:
        rows = read_rows(csv_path, status="any", require_plate=False)
        pred_tracks = aggregate_tracks(
            rows, min_tracks=min_track_rows, plate_status="confirmed")
        if pred_tracks:
            items = []
            for t in sorted(pred_tracks.values(),
                            key=lambda x: (x.get("frame_start") or 0,
                                           str(x["track_id"]))):
                tid = str(t["track_id"])
                items.append({
                    "track_id": int(tid) if tid.isdigit() else tid,
                    "text": t["plate"],
                    "violations": sorted(t["violations"]),
                    "frame_start": t.get("frame_start"),
                    "frame_end": t.get("frame_end"),
                    "observed_rows": t["rows"],
                    "observed_conf": round(t.get("mean_conf", 0.0), 3),
                })
            base["tracks"] = items
            by_plate: dict = {}
            for t in items:
                if t["text"]:
                    by_plate.setdefault(t["text"], set()).update(t["violations"])
            base["plates"] = [
                {"text": text, "violations": sorted(vs)}
                for text, vs in sorted(by_plate.items())]
            base["expected_violation_types"] = sorted(
                {v for t in items for v in t["violations"]})
            return base

    rows = read_rows(csv_path, status="confirmed")
    pred = aggregate_plates(rows, min_rows=1)
    ranked = sorted(pred.values(), key=lambda p: -p["count"])
    chosen = [p for p in ranked if p["count"] >= min_count][:top_k]
    if not chosen:
        chosen = ranked[:top_k]
    base["plates"] = [
        {"text": p["plate"], "violations": sorted(p["violations"]),
         "observed_rows": p["count"], "observed_conf": round(p["mean_conf"], 3)}
        for p in chosen
    ]
    base["expected_violation_types"] = sorted(
        {t for p in chosen for t in p["violations"]})
    return base


def pick_model() -> str:
    candidates = [
        "training/runs/detect/indian-model-2v640/best.pt",
        "training/runs/detect/indian_model/weights/best.pt",
    ]
    for c in candidates:
        if (ROOT / c).exists():
            return str(ROOT / c)
    return ""


def run_detect(video: str, model: str, output_dir: Path) -> tuple:
    """Run detect.py with the project's standard speed settings."""
    output_dir = Path(output_dir)
    cmd = [sys.executable, "detect.py", "--source", video, "--model", model,
           "--frame_skip", "1", "--ocr_every", "10", "--crop_imgsz", "640",
           "--profile", "--output_dir", str(output_dir)]
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    print("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True, env=env)
    return output_dir / "violations_log.csv", output_dir / "profile.json"


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Clip-level plate/violation/latency evaluation")
    p.add_argument("--csv", help="detect.py violations_log.csv to score")
    p.add_argument("--profile", help="profile.json (defaults to CSV sibling)")
    p.add_argument("--gt", default="evaluation/ground_truth.json",
                   help="ground-truth JSON")
    p.add_argument("--video", help="video name (GT selection / --run)")
    p.add_argument("--run", action="store_true",
                   help="run detect.py on --video before scoring")
    p.add_argument("--model", default=None, help="weights for --run")
    p.add_argument("--run-dir", default="output/eval_run",
                   help="detect.py output dir for --run")
    p.add_argument("--out", help="report base path (writes .json and .md)")
    p.add_argument("--status", choices=["confirmed", "any"],
                   default="confirmed", help="plate_status filter")
    p.add_argument("--min-rows", type=int, default=3,
                   help="ignore predicted plates seen fewer times (plate mode)")
    p.add_argument("--min-tracks", type=int, default=1,
                   help="ignore predicted tracks with fewer emitted rows")
    p.add_argument("--group-by", choices=["auto", "plate", "track"],
                   default="auto",
                   help="group predictions by persistent track or plate "
                        "(auto = track when IDs look persistent)")
    p.add_argument("--max-cer", type=float, default=0.25,
                   help="max CER to consider a GT plate matched")
    p.add_argument("--init-gt", action="store_true",
                   help="write a GT template from --from-csv/--csv")
    p.add_argument("--tracks", action="store_true",
                   help="with --init-gt: emit one entry per persistent track")
    p.add_argument("--from-csv", help="CSV used by --init-gt")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--min-count", type=int, default=20)
    p.add_argument("--min-track-rows", type=int, default=1,
                   help="with --init-gt --tracks: drop tracks below this row count")
    return p.parse_args(argv)


def _print_summary(report: dict, json_path: Path, md_path: Path):
    p = report["plates"]
    v = report["violations"]["micro"]
    print("\n" + "=" * 60)
    print(f" EVALUATION — {report.get('video') or report['csv']}")
    print("=" * 60)
    print(f" plates : exact {p['exact']}/{p['n_gt']} ({p['exact_rate']:.1%}), "
          f"CER {p['mean_cer_matched']:.3f}, "
          f"P/R/F1 {p['precision']:.2f}/{p['recall']:.2f}/{p['f1']:.2f}")
    print(f" viols  : micro P/R/F1 {v['precision']:.2f}/{v['recall']:.2f}/{v['f1']:.2f}")
    tr = report.get("tracks")
    if tr:
        tv = tr["violations"]["micro"]
        print(f" tracks : {tr['matched']}/{tr['n_gt']} matched "
              f"({tr['id_matched']} by ID), plate exact {tr['plate_exact']}/"
              f"{tr['n_gt']}, viol P/R/F1 {tv['precision']:.2f}/"
              f"{tv['recall']:.2f}/{tv['f1']:.2f}")
    d = report.get("dedup") or {}
    if d:
        print(f" dedup  : {d.get('duplicate_rows', 0)} duplicate "
              f"(track, violation) rows")
    if report.get("latency"):
        lat = report["latency"]
        print(f" latency: {lat['elapsed_s']:.1f}s, {lat['fps']:.2f} fps, "
              f"{lat['ms_per_read']:.0f} ms/read")
    print(f" report : {json_path}")
    print(f"         {md_path}")
    print("=" * 60)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = parse_args(argv)

    if args.init_gt:
        src = args.from_csv or args.csv
        if not src:
            print("--init-gt needs --from-csv or --csv")
            return 2
        gt = init_gt(Path(src), video=args.video or "",
                     top_k=args.top_k, min_count=args.min_count,
                     tracks=args.tracks, min_track_rows=args.min_track_rows)
        out = Path(args.out or args.gt)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(gt, indent=2), encoding="utf-8")
        n_tracks = len(gt.get("tracks") or [])
        print(f"GT template written: {out} ({len(gt['plates'])} plates, "
              f"{n_tracks} tracks)")
        print("Edit each text/violations/frame span, then run evaluate.py against it.")
        return 0

    csv_path = Path(args.csv) if args.csv else None
    profile_path = Path(args.profile) if args.profile else None
    if args.run:
        if not args.video:
            print("--run needs --video")
            return 2
        model = args.model or pick_model()
        if not model:
            print("No model weights found; pass --model")
            return 2
        csv_path, profile_path = run_detect(args.video, model, Path(args.run_dir))
    if not csv_path or not csv_path.exists():
        print("No CSV to score; pass --csv or --run --video")
        return 2
    if profile_path is None:
        sibling = csv_path.parent / "profile.json"
        profile_path = sibling if sibling.exists() else None

    gt_path = Path(args.gt)
    if not gt_path.exists():
        print(f"Ground truth not found: {gt_path}")
        print(f"Create one: python evaluate.py --init-gt --from-csv {csv_path} "
              f"--video {args.video or '<name>'} --out {gt_path}")
        return 2
    gt = load_gt(gt_path, video=args.video or "")
    if not gt["plates"] and not gt.get("tracks"):
        print("Ground truth has no plates or tracks to score")
        return 2

    report = evaluate_run(csv_path, gt, profile_path=profile_path,
                          status=args.status, min_rows=args.min_rows,
                          max_cer=args.max_cer, group_by=args.group_by,
                          min_tracks=args.min_tracks)
    stem = Path(args.video).stem if args.video else csv_path.parent.name
    out_base = Path(args.out) if args.out else (
        ROOT / "evaluation" / "outputs" / f"eval_{stem}")
    json_path, md_path = write_reports(report, out_base)
    _print_summary(report, json_path, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
