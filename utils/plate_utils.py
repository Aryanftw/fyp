"""
utils/plate_utils.py
====================
Pure helpers for license-plate handling (no cv2 / torch / numpy).

These functions are deliberately dependency-free so they can be unit tested
anywhere and reused by both the pipeline and the backend:

- ``format_score``      : how plate-like a string is (0-100), tolerant of
                          Indian non-standard formats (BH series, older plates).
- ``is_valid_plate``    : strict Indian format check (standard + BH).
- ``plate_geometry_ok`` : aspect/size gate for a detected plate box.
- ``pick_associated_plate`` : choose the plate box that belongs to THIS bike
                          (not a neighbour/background plate in the padded crop).
- ``plate_consensus``   : combine multiple OCR reads across frames into one
                          majority/Levenshtein vote (sharpest reads weigh more).

Nothing here raises on bad input; callers get a safe default instead.
"""

import re

# Standard private/commercial Indian plate: 2 letters, 2 digits, 1-3 letters, 4 digits
STANDARD_RE = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$")
# The most common modern layout, exactly 2 series letters: AA00AA0000.
# (Older plates may have 1 or 3 series letters, so STANDARD_RE stays valid.)
STANDARD2_RE = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{2}[0-9]{4}$")
# Bharat (BH) series: 2 digits, BH, 4 digits, 1-2 letters  e.g. 22BH1234AB
BH_RE = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")
# Real plates almost always end in a 4-digit run (optionally + 1-2 letters for BH)
_TAIL_DIGITS_RE = re.compile(r"[0-9]{4}[A-Z]{0,2}$")
_STATE_THEN_DIGITS_RE = re.compile(r"[A-Z]{2}[0-9]")

# Valid Indian state / UT RTO codes (2-letter prefix). Includes old + new.
STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ",
    "HR", "HP", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP",
    "MZ", "NL", "OD", "OR", "PB", "PY", "RJ", "SK", "TN", "TR", "TS", "UK",
    "UP", "WB",
}


def clean(text: str) -> str:
    """Uppercase and strip everything except A-Z0-9. Pure, never raises."""
    if not text:
        return ""
    t = str(text).upper().replace(" ", "").replace("-", "").replace(".", "")
    return re.sub(r"[^A-Z0-9]", "", t)


def is_valid_plate(text: str) -> bool:
    """True for a standard Indian plate or a BH-series plate (after cleaning)."""
    t = clean(text)
    return bool(t and (STANDARD_RE.match(t) or BH_RE.match(t)))


def is_strict_plate(text: str) -> bool:
    """True for the modern 2+2+2+4 layout (or BH), e.g. GJ01AB1234."""
    t = clean(text)
    return bool(t and (STANDARD2_RE.match(t) or BH_RE.match(t)))


def state_code_ok(text: str) -> bool:
    """True if the plate's state prefix is a real Indian RTO code.

    Structural-but-fake reads like ``IB88O4211`` are rejected here. BH-series
    plates have no state prefix and always pass.
    """
    t = clean(text)
    if not t:
        return False
    if BH_RE.match(t):
        return True
    if STANDARD_RE.match(t) or STANDARD2_RE.match(t):
        return t[:2] in STATE_CODES
    return False


def is_plausible_plate(text: str) -> bool:
    """Structural plate **and** a real state code (strictest validity)."""
    return is_valid_plate(text) and state_code_ok(text)


def format_score(text: str) -> int:
    """Return 0-100: how much ``text`` looks like a real Indian plate.

    Strict matches score 100. Partial/noisy reads get graded signals so a
    real plate with an OCR typo outranks a logo/watermark string:

    - rejects pure-alpha words (logos, signboards)
    - rewards a valid state prefix, a trailing 4-digit run, letter/digit mix
    - lightly penalises very long strings (watermark text)
    """
    t = clean(text)
    if not t:
        return 0
    if STANDARD2_RE.match(t) or BH_RE.match(t):
        return 100          # modern 2+2+2+4 (or BH) — best possible
    if STANDARD_RE.match(t):
        return 94           # 1- or 3-letter series (older layout)

    letters = sum(c.isalpha() for c in t)
    digits = sum(c.isdigit() for c in t)

    # A word with no digits is almost never a plate ("BERGERS", "EMPOZZI").
    if letters == 0 or digits == 0:
        return 0

    score = 0
    n = len(t)
    if 8 <= n <= 11:
        score += 15
    elif 6 <= n <= 7:
        score += 8
    elif n > 12:
        score -= 10

    if letters >= 2 and digits >= 3:
        score += 15
    if t[:2] in STATE_CODES:
        score += 20
    if _TAIL_DIGITS_RE.search(t):
        score += 25
    if _STATE_THEN_DIGITS_RE.search(t):
        score += 10

    # Word-like strings: many more letters than digits (watermarks/logos).
    if letters >= 5 and letters > digits * 2:
        score -= 20

    return max(0, min(score, 99))


def combine_lines(lines) -> str:
    """Merge OCR line strings in the order that best matches a plate.

    Two-line Indian plates are often recognised as separate lines (and may
    arrive bottom-first). Try all concatenation orders for <=3 lines and keep
    the one that looks most like a plate. Pure — safe to unit test.
    """
    parts = [clean(x) for x in (lines or []) if clean(x)]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    from itertools import permutations
    if len(parts) <= 3:
        # All ordered subsets of >=2 lines so a stray "IND" strip can be
        # dropped instead of corrupting the plate.
        cands = {"".join(p)
                 for r in range(2, len(parts) + 1)
                 for p in permutations(parts, r)}
    else:
        cands = {"".join(parts), "".join(reversed(parts))}
    return max(cands, key=lambda s: (is_valid_plate(s), is_strict_plate(s),
                                     format_score(s), len(s)))


def plate_geometry_ok(box, min_width: int = 40, min_height: int = 10,
                      min_aspect: float = 1.2, max_aspect: float = 4.0):
    """Check a plate box is plausible (wide enough, plate-like aspect).

    Returns ``(ok: bool, reason: str)``. Pure and exception-free.
    """
    try:
        x1, y1, x2, y2 = box
        w = float(x2) - float(x1)
        h = float(y2) - float(y1)
    except Exception:
        return False, "bad_box"
    if w <= 0 or h <= 0:
        return False, "empty"
    if w < min_width:
        return False, f"too_narrow({int(w)}<{min_width})"
    if h < min_height:
        return False, f"too_short({int(h)}<{min_height})"
    aspect = w / max(h, 1.0)
    if aspect < min_aspect:
        return False, f"aspect_low({aspect:.2f}<{min_aspect})"
    if aspect > max_aspect:
        return False, f"aspect_high({aspect:.2f}>{max_aspect})"
    return True, "ok"


def _area(box) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, float(x2) - float(x1)) * max(0.0, float(y2) - float(y1))


def _intersection(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    return iw * ih


def plate_bike_score(plate_box, bike_box, conf: float = 0.0) -> float:
    """Score how likely ``plate_box`` is the plate of ``bike_box`` (0-1).

    A plate should sit mostly inside the bike box and in its lower half.
    Returns 0.0 when the plate is outside the bike box.
    """
    try:
        contained = _intersection(plate_box, bike_box) / max(1.0, _area(plate_box))
        bx1, by1, bx2, by2 = bike_box
        px1, py1, px2, py2 = plate_box
        pcx = (px1 + px2) / 2.0
        pcy = (py1 + py2) / 2.0
        bw = max(1.0, bx2 - bx1)
        bh = max(1.0, by2 - by1)
        inside = bx1 <= pcx <= bx2 and by1 <= pcy <= by2
        # vertical position: 0 at bike top, 1 at bike bottom (plates are low)
        vpos = (pcy - by1) / bh
        if not inside and contained < 0.3:
            return 0.0
        if vpos < 0.25:          # plate in the top quarter is suspicious
            return 0.0
        # Horizontal centring bonus
        hcenter = 1.0 - min(1.0, abs(pcx - (bx1 + bx2) / 2.0) / (bw / 2.0))
        return float(
            max(0.0, min(1.0,
                        0.55 * min(1.0, contained)
                        + 0.25 * float(conf)
                        + 0.10 * max(0.0, vpos)
                        + 0.10 * hcenter))
        )
    except Exception:
        return 0.0


def pick_associated_plate(candidates, bike_box, min_containment: float = 0.45):
    """Pick the plate candidate belonging to ``bike_box``.

    Parameters
    ----------
    candidates : list of ``(box, conf)`` tuples (crop/frame coordinates).
    bike_box   : ``(x1, y1, x2, y2)`` of the bike, same coordinate space.

    Returns
    -------
    ``(index, score)`` of the best candidate, or ``(-1, 0.0)`` if none pass.
    """
    best_i, best_s = -1, 0.0
    try:
        for i, item in enumerate(candidates or []):
            box, conf = item[0], (item[1] if len(item) > 1 else 0.0)
            contained = _intersection(box, bike_box) / max(1.0, _area(box))
            if contained < min_containment:
                continue
            s = plate_bike_score(box, bike_box, conf)
            if s > best_s:
                best_i, best_s = i, s
    except Exception:
        return -1, 0.0
    return best_i, best_s


def levenshtein(a: str, b: str) -> int:
    """Classic edit distance. Pure."""
    a, b = clean(a), clean(b)
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (ca != cb))
        prev = cur
    return prev[len(b)]


def plate_consensus(readings, max_edit: int = 2):
    """Fuse multiple OCR reads into one best plate string.

    ``readings`` is a list of dicts/tuples describing per-frame reads:
        {"text": str, "conf": float, "sharpness": float}   (dict)
        (text, conf, sharpness)                            (tuple)

    Strategy: exact normalised matches win first (majority). If no exact
    majority exists, cluster reads within ``max_edit`` edits and pick the
    heaviest cluster (weight = confidence x sharpness x format score).
    Returns ``(text, confidence)``; ``("", 0.0)`` when there is nothing usable.
    """
    items = []
    for r in readings or []:
        try:
            if isinstance(r, dict):
                text = r.get("text", "")
                conf = float(r.get("conf", 0.0) or 0.0)
                sharp = float(r.get("sharpness", 0.0) or 0.0)
            else:
                text = r[0] if len(r) > 0 else ""
                conf = float(r[1]) if len(r) > 1 and r[1] is not None else 0.0
                sharp = float(r[2]) if len(r) > 2 and r[2] is not None else 0.0
        except Exception:
            continue
        t = clean(text)
        if not t:
            continue
        weight = (max(0.01, conf) *
                  (1.0 + min(sharp, 1000.0) / 500.0) *
                  (0.5 + format_score(t) / 100.0))
        items.append({"text": t, "conf": conf, "sharp": sharp, "w": weight})

    if not items:
        return "", 0.0

    # 1) Exact majority (fast path)
    groups = {}
    for it in items:
        groups.setdefault(it["text"], []).append(it)
    exact = max(groups.values(), key=lambda g: (len(g), sum(x["w"] for x in g)))
    if len(exact) >= 2:
        best = max(exact, key=lambda x: x["w"])
        avg_conf = sum(x["conf"] for x in exact) / max(1, len(exact))
        return best["text"], avg_conf

    # 2) Fuzzy clusters around each candidate
    best_cluster = []
    best_key = None
    for centre in items:
        cluster = [it for it in items
                   if levenshtein(it["text"], centre["text"]) <= max_edit]
        key = (sum(x["w"] for x in cluster), len(cluster),
               format_score(centre["text"]))
        if best_key is None or key > best_key:
            best_key, best_cluster = key, cluster

    if not best_cluster:
        best_cluster = items
    # Representative: highest-weight read in the winning cluster
    best = max(best_cluster, key=lambda x: (x["w"], format_score(x["text"])))
    avg_conf = sum(x["conf"] for x in best_cluster) / max(1, len(best_cluster))
    return best["text"], avg_conf
