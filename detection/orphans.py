"""Synthetic-bike recovery for heads/triples whose parent bike was missed.

These helpers used to live in ``detect.py``. They are kept separate so the
shared runner can use them without importing the CLI entry point.
"""


def _centre_inside(box, outer):
    """True if box centre lies inside outer (both xyxy)."""
    x1, y1, x2, y2 = box
    ox1, oy1, ox2, oy2 = outer
    return ox1 <= (x1 + x2) / 2 <= ox2 and oy1 <= (y1 + y2) / 2 <= oy2


def _orphan_bike_box(head_box, frame_w, frame_h, below_ratio: float = 2.2,
                     side_pad: float = 0.6):
    """Synthesize a bike box under an orphan head box (bike detector missed).

    Heads sit ~top-third of a bike: expand sideways and extend downward so
    the crop still contains the bike body + plate for the pipeline + OCR.
    """
    x1, y1, x2, y2 = (int(v) for v in head_box)
    hw = max(8, x2 - x1)
    hh = max(8, y2 - y1)
    nx1 = max(0, int(x1 - hw * side_pad))
    nx2 = min(frame_w, int(x2 + hw * side_pad))
    ny1 = max(0, int(y1 - hh * 0.5))
    ny2 = min(frame_h, int(y2 + hh * below_ratio))
    if nx2 - nx1 < 16 or ny2 - ny1 < 16:
        return None
    return (nx1, ny1, nx2, ny2)


def find_orphans(full, moto_dets, frame_w, frame_h, max_orphans: int = 5,
                 conf_min: float = 0.45):
    """Heads/triples with no parent bike — the old pipeline dropped these.

    Returns synthetic bike boxes (capped) so a missed bike no longer means
    a missed No-Helmet / Triple-Riding violation.

    Pedestrian guard: a lone walking person's head also looks "orphaned", so
    head-seeded orphans require conf >= conf_min (pedestrian heads usually
    fire weaker than rider heads at the same size). Triple-seeded orphans
    are whole-bike evidence and skip this floor (still gated downstream by
    the head-count + 0.90 confirmation). Pass conf_min=1.0 (or --no_orphans)
    to disable head-seeded orphans entirely on pedestrian-heavy scenes.
    """
    bike_boxes = [d.box for d in moto_dets]
    orphans = []
    candidates = list(full.get("nohelmets", [])) + list(full.get("helmets", []))
    for d in candidates:
        if d.conf < conf_min:
            continue
        if any(_centre_inside(d.box, b) for b in bike_boxes):
            continue
        if any(_centre_inside(d.box, o) for o in orphans):
            continue  # same rider cluster
        ob = _orphan_bike_box(d.box, frame_w, frame_h)
        if ob:
            orphans.append(ob)
        if len(orphans) >= max_orphans:
            break
    # Whole-bike triple boxes with no parent bike stand on their own.
    if len(orphans) < max_orphans:
        for d in full.get("triples", []):
            if any(_centre_inside(d.box, b) for b in bike_boxes):
                continue
            if any(_centre_inside(d.box, o) for o in orphans):
                continue
            orphans.append(d.box)
            if len(orphans) >= max_orphans:
                break
    return orphans
