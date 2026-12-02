"""
utils/ocr_utils.py
==================
License plate text extraction using PaddleOCR + PARSeq dual pipeline.

- PaddleOCR 3.x (PP-OCRv6 family): full detect+recognize pipeline, good on
  structured text. Initialised with the 3.x API (2.x kwargs were removed —
  passing them raises TypeError, which used to silently kill this engine).
  A one-time capability probe disables the engine for the session if local
  inference is broken (e.g. the OneDNN executor bug on some Windows CPUs),
  so a dead Paddle costs zero per-plate time and PARSeq takes over.
- PARSeq (Scene Text Recognition): high-accuracy second opinion on
  irregular/distorted text, loaded via torch hub (strhub).

Tries multiple preprocessing strategies across both engines and returns
the best result by length and confidence.

Upgrades (ROADMAP §5, D22):
- perspective rectification (contour quad → warp, fallback = passthrough)
- CLAHE low-light variant + gamma variant
- Indian-format-aware confusion fix (O↔0, I↔1, S↔5, B↔8, etc.)
- normalize + validate helpers shared with backend
- read_plate_with_conf() returns (text, conf, status); read_plate() kept compatible
"""

import cv2
import numpy as np
import re
import os
import time

# OneDNN's CPU executor has crashed PaddleOCR's startup probe on some Windows
# machines (the probe then disables the engine for the whole session). Disable
# MKLDNN before Paddle is imported; harmless elsewhere and fail-open if ignored.
os.environ.setdefault("FLAGS_use_mkldnn", "0")

from utils.plate_utils import (
    format_score as _format_score,
    is_valid_plate as _is_valid_plate,
    is_strict_plate as _is_strict_plate,
    is_plausible_plate as _is_plausible_plate,
    plate_geometry_ok as _plate_geometry_ok,
    combine_lines as _combine_lines,
)

# Kept for backwards compatibility (backend/tests import PLATE_RE indirectly).
PLATE_RE = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$")

# OCR confusion pairs observed on Indian plates (ROADMAP §5).
# Applied positionally by normalize_plate(): letters expected ↔ digits expected.
_CONFUSE_TO_DIGIT = {"O": "0", "Q": "0", "I": "1", "L": "1", "T": "1",
                     "S": "5", "B": "8", "G": "6", "Z": "2", "A": "4"}
_CONFUSE_TO_LETTER = {"0": "O", "1": "I", "5": "S", "8": "B", "6": "G", "2": "Z"}

# ── Lazy-loaded singletons ──────────────────────────────────────────────────
_paddle_reader = None
_paddle_usable = None   # None = untested, True/False = probed
_paddle_rec = None      # recognition-only model (fast path for tight crops)
_paddle_rec_usable = None
_parseq_model  = None
_parseq_transform = None
_parseq_dead = False    # True after a failed load — don't retry every plate
_easyocr_reader = None  # optional fallback when PaddleOCR is unavailable
_easyocr_dead = False

# Lightweight profiling counters (printed by detect.py --profile).
OCR_STATS = {"read_calls": 0, "read_secs": 0.0, "paddle_calls": 0,
             "parseq_calls": 0, "parseq_images": 0, "ok": 0}

# PARSeq reads at most this many preprocessing variants per plate. Batched
# into one forward, but compute still scales with count; the gray/adaptive/
# otsu variants carry most of the signal.
PARSEQ_MAX_VARIANTS = int(os.environ.get("PARSEQ_MAX_VARIANTS", "2"))

# PARSeq is scene-text recognition (not plate-specific) and was measured
# hallucinating Indian plates ("LIBERTYCMPOSE", "CHP0477CR7493") with a fake
# constant 0.8 confidence — while PaddleOCR now reads the same plate exactly.
# Keep PARSeq opt-in via OCR_ENABLE_PARSEQ=1; it also avoids GPU contention
# with YOLO (device-side asserts). OCR_DISABLE_PARSEQ=1 forces it off.
_ENABLE_PARSEQ = os.environ.get("OCR_ENABLE_PARSEQ", "0") not in ("", "0", "false", "False")
PARSEQ_DISABLED = ((not _ENABLE_PARSEQ) or
                   os.environ.get("OCR_DISABLE_PARSEQ", "0") not in ("", "0", "false", "False"))


def _silenced(fn, *a, **k):
    """Run fn with stdout/stderr swallowed (torch hub + PaddleX are chatty)."""
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()), \
         contextlib.redirect_stderr(io.StringIO()):
        return fn(*a, **k)


def _dbg(msg: str):
    """Debug log, only when OCR_DEBUG=1 (ocr_debug.py sets it)."""
    if os.environ.get("OCR_DEBUG"):
        print(f"[ocr-debug] {msg}")


def _decode_parseq(model, logits) -> tuple:
    """Decode PARSeq logits whatever shape the hub version returns.

    Observed shapes across strhub revisions:
      (labels, confs)      — labels/confidences lists or tensors
      [text] / (text, c)   — flat list/tuple
      "text"               — bare string
    Returns (text, conf). Pure logic — no tensors constructed here.
    """
    out = model.tokenizer.decode(logits)
    if isinstance(out, str):
        return out, 0.8
    if isinstance(out, (list, tuple)) and out:
        a = out[0]
        b = out[1] if len(out) > 1 else None
        if isinstance(a, (list, tuple)):
            if not a:
                return "", 0.0
            c = 0.8
            if isinstance(b, (list, tuple)):
                if len(b):
                    try:
                        c = float(b[0])
                    except Exception:
                        pass
            elif b is not None:
                try:
                    c = float(b)
                except Exception:
                    pass
            return str(a[0]), c
        if isinstance(a, str):
            c = 0.8
            if b is not None:
                try:
                    c = float(b)
                except Exception:
                    pass
            return a, c
        try:
            return str(a), 0.8
        except Exception:
            return "", 0.0
    try:
        return str(out), 0.0
    except Exception:
        return "", 0.0


def get_paddle_reader(gpu: bool = False):
    """Lazy-init PaddleOCR 3.x reader (singleton). Returns None if unusable.

    Uses the 3.x pipeline API on pre-cropped plates: document helpers off,
    low detector thresholds (we filter ourselves). Runs a one-time blank-
    image probe — if local inference raises (broken OneDNN/CUDA setup),
    returns None forever so per-plate calls cost nothing.
    `gpu` is currently advisory (CPU det+rec on small crops is fast); PARSeq
    independently uses CUDA when torch sees it.
    """
    global _paddle_reader, _paddle_usable
    if _paddle_reader is None and _paddle_usable is None:
        print("[OCR] Initialising PaddleOCR reader ...")
        try:
            from paddleocr import PaddleOCR
            base = dict(
                lang="en",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                text_det_thresh=0.3,
                text_det_box_thresh=0.5,
                text_rec_score_thresh=0.0,
            )
            # Try MKLDNN disabled first (Windows OneDNN probe crash), then the
            # plain config. Unsupported kwargs raise TypeError → next candidate.
            candidates = [dict(base, enable_mkldnn=False), dict(base)]
            reader = None
            last_err = None
            for kwargs in candidates:
                try:
                    candidate = _silenced(PaddleOCR, **kwargs)
                    # Capability probe: blank-image predict must not raise.
                    probe = _silenced(candidate.predict,
                                      np.full((32, 128, 3), 255, np.uint8))
                    if hasattr(probe, "__iter__") and not isinstance(probe, (list, dict)):
                        probe = list(probe)
                    reader = candidate
                    break
                except Exception as e:
                    last_err = e
            if reader is None:
                raise last_err or RuntimeError("PaddleOCR init failed")
            _paddle_reader = reader
            _paddle_usable = True
            print("[OCR] PaddleOCR ready.")
        except Exception as e:
            _paddle_reader = None
            _paddle_usable = False
            print(f"[OCR] PaddleOCR disabled for this session ({type(e).__name__}). "
                  f"PARSeq continues alone.")
    return _paddle_reader if _paddle_usable else None


def get_paddle_rec():
    """Lazy-init the recognition-only model (no text detection).

    Tight plate crops and split text lines don't need detection — skipping it
    is ~10x faster (~100 ms vs ~1 s) and avoids the det stage swallowing or
    merging rows. Returns None if unavailable.
    """
    global _paddle_rec, _paddle_rec_usable
    if _paddle_rec is None and _paddle_rec_usable is None:
        try:
            from paddleocr import TextRecognition
            rec = _silenced(TextRecognition)
            probe = _silenced(rec.predict,
                              np.full((32, 128, 3), 255, np.uint8))
            if hasattr(probe, "__iter__") and not isinstance(probe, (list, dict)):
                list(probe)
            _paddle_rec = rec
            _paddle_rec_usable = True
            print("[OCR] PaddleOCR recognition model ready.")
        except Exception as e:
            _paddle_rec = None
            _paddle_rec_usable = False
            _dbg(f"paddle rec unavailable {type(e).__name__}: {str(e)[:120]}")
    return _paddle_rec if _paddle_rec_usable else None


def _paddle_rec_read(img: np.ndarray) -> tuple:
    """Recognition-only read of one tight line/crop. Returns (text, conf)."""
    try:
        rec = get_paddle_rec()
        if rec is None:
            return "", 0.0
        OCR_STATS["paddle_calls"] += 1
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        res = _silenced(rec.predict, img)
        if hasattr(res, "__iter__") and not isinstance(res, (list, dict)):
            res = list(res)
        for item in res or []:
            if not isinstance(item, dict):
                continue
            txt = item.get("rec_text") or ""
            conf = item.get("rec_score")
            try:
                conf = float(conf) if conf is not None else 0.0
            except Exception:
                conf = 0.0
            if txt:
                return str(txt), conf
        return "", 0.0
    except Exception as e:
        _dbg(f"paddle rec read FAIL {type(e).__name__}: {str(e)[:120]}")
        return "", 0.0


def get_parseq_model(device: str = "cpu"):
    """Lazy-init PARSeq model via torch hub (singleton).

    PARSeq is a scene-text recognition model — it does NOT detect text
    regions; it only recognises text in an already-cropped image.
    We use it as a high-accuracy second opinion after PaddleOCR.
    """
    global _parseq_model, _parseq_transform, _parseq_dead
    if _parseq_model is None:
        if _parseq_dead:
            raise RuntimeError("PARSeq disabled (earlier load failed — "
                               "install pytorch-lightning + timm)")
        print("[OCR] Initialising PARSeq model ...")
        import contextlib
        import io
        # torch.hub prints "Using cache found in ..." (stderr) on every load
        # and Python block-buffers piped stdout — together they bury real logs.
        # Singleton keeps this to one load; redirection keeps it silent.
        try:
            import torch
            with contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                try:
                    _parseq_model = torch.hub.load(
                        "baudm/parseq", "parseq", pretrained=True, trust_repo=True
                    )
                except Exception:
                    # Fallback: some torch versions need explicit repo type
                    _parseq_model = torch.hub.load(
                        "baudm/parseq", "parseq", pretrained=True,
                        trust_repo=True, source="github",
                    )
        except Exception as e:
            _parseq_dead = True
            raise RuntimeError(
                f"PARSeq load failed ({type(e).__name__}: {str(e)[:140]})"
            ) from e
        _parseq_model = _parseq_model.eval().to(device)
        # Build the transform pipeline PARSeq expects
        from torchvision import transforms as T
        _parseq_transform = T.Compose([
            T.ToPILImage(),
            T.Resize((32, 128)),
            T.ToTensor(),
            T.Normalize(0.5, 0.5),
        ])
        print("[OCR] PARSeq ready.")
    # Always (re)seat the cached model on the requested device: callers mix
    # 'cpu' (probe warm-up) and 'cuda' (inference). .to() is a no-op when
    # already there; skipping it caused cuda-tensor/cpu-weight mismatch.
    _parseq_model = _parseq_model.to(device)
    return _parseq_model, _parseq_transform


def normalize_plate(text: str) -> str:
    """Uppercase, strip spaces/dashes/dots. Pure — safe to unit test."""
    if not text:
        return ""
    t = text.upper().replace(" ", "").replace("-", "").replace(".", "")
    return re.sub(r"[^A-Z0-9]", "", t)


def confusion_fix(text: str) -> str:
    """Positional confusion fix for standard 10-char private plates.

    Layout: LL DD L{1,3} DDDD. Letters in digit slots → digit map,
    digits in letter slots → letter map. Non-standard lengths: light
    global fix (O→0 only when obviously digit-like) else passthrough.
    Pure — safe to unit test.
    """
    t = normalize_plate(text)
    if not t:
        return ""
    # Standard private-plate shape: 2L 2D 1-3L 4D
    m = re.match(r"^([A-Z0-9]{2})([A-Z0-9]{2})([A-Z0-9]{1,3})([A-Z0-9]{4})$", t)
    if not m:
        return t
    state, dist, series, num = m.groups()
    state = "".join(_CONFUSE_TO_LETTER.get(c, c) if c.isdigit() else c for c in state)
    dist = "".join(_CONFUSE_TO_DIGIT.get(c, c) if c.isalpha() else c for c in dist)
    series = "".join(_CONFUSE_TO_LETTER.get(c, c) if c.isdigit() else c for c in series)
    num = "".join(_CONFUSE_TO_DIGIT.get(c, c) if c.isalpha() else c for c in num)
    return state + dist + series + num


def validate_plate(text: str) -> str:
    """Return 'confirmed' if a standard or BH-series Indian plate, else 'unreadable'.

    Standard: 2L 2D 1-3L 4D (e.g. GJ01AB1234). BH series: 2D BH 4D 1-2L
    (e.g. 22BH1234AB). Pure — safe to unit test.
    """
    return "confirmed" if _is_plausible_plate(text) else "unreadable"


def rectify_plate(crop: np.ndarray) -> np.ndarray:
    """Perspective-rectify plate quad → frontal rectangle.

    Finds largest 4-point contour, orders corners, warps to (300x100-ish)
    keeping aspect. Falls back to input on any failure (never raises).
    """
    try:
        if crop is None or crop.size == 0:
            return crop
        h, w = crop.shape[:2]
        if h < 10 or w < 10:
            return crop
        # Small plate crops are the norm; contour warp on them is unreliable
        # (it often latches onto an inner text box and squashes the plate —
        # e.g. 102x55 → 120x40, destroying two-line plates). Leave them be.
        if max(w, h) < 160:
            return crop
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return crop
        cnt = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt) < (h * w * 0.45):
            return crop  # quad too small — probably an inner text box
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4:
            return crop
        pts = approx.reshape(4, 2).astype(np.float32)
        # order: tl, tr, br, bl via sum/diff trick
        s = pts.sum(axis=1)
        d = np.diff(pts, axis=1).ravel()
        tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
        tr, bl = pts[np.argmin(d)], pts[np.argmax(d)]
        width  = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        # Use the true vertical edge lengths (left & right sides) for height — not a
        # fraction of the horizontal width, which shrinks badly at steep viewing angles.
        height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
        # Reject warps that drastically change the crop (sign of a bad quad).
        if not (0.75 <= width / max(1, w) <= 1.35 and
                0.75 <= height / max(1, h) <= 1.35):
            return crop
        if not (1.1 <= width / max(1, height) <= 4.5):
            return crop
        width, height = min(width, 800), min(height, 400)
        dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
        M = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], np.float32), dst)
        return cv2.warpPerspective(crop, M, (width, height), flags=cv2.INTER_CUBIC)
    except Exception:
        return crop


def enhance_lowlight(crop: np.ndarray) -> np.ndarray:
    """CLAHE on LAB L-channel + mild gamma lift. Never raises."""
    try:
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        merged = cv2.merge((l, a, b))
        out = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        # gamma 0.8 lift for dark plates
        lut = np.array([((i / 255.0) ** 0.8) * 255 for i in range(256)], np.uint8)
        return cv2.LUT(out, lut)
    except Exception:
        return crop


def _clahe_color(img: np.ndarray) -> np.ndarray:
    """CLAHE on the LAB L-channel, keeping colour (helps low-contrast plates)."""
    try:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    except Exception:
        return img


def _sharpen(img: np.ndarray) -> np.ndarray:
    """Unsharp mask — motion-blurred plate photos need this for OCR."""
    try:
        blur = cv2.GaussianBlur(img, (0, 0), 1.0)
        return cv2.addWeighted(img, 1.7, blur, -0.7, 0)
    except Exception:
        return img


def _deskew(img: np.ndarray) -> np.ndarray:
    """Rotate small tilts (|angle| <= 20°) using the plate's bright blob."""
    try:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        s, v = hsv[:, :, 1], hsv[:, :, 2]
        mask = ((s < 90) & (v > 120)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                np.ones((5, 5), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return img
        cnt = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt) < 0.12 * img.shape[0] * img.shape[1]:
            return img
        angle = cv2.minAreaRect(cnt)[-1]
        if angle > 45:
            angle -= 90
        if abs(angle) < 1.0 or abs(angle) > 20.0:
            return img
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    except Exception:
        return img


def _scale_up(img: np.ndarray, target_h: float = 160.0) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max(2.0, target_h / max(1, h))
    scale = min(scale, 1000.0 / max(1, w))
    return cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                      interpolation=cv2.INTER_CUBIC)


def _surface_crop(crop: np.ndarray):
    """Crop to the largest bright blob (the plate surface), or None.

    Helps plates sitting inside a large padded crop with dark bike body around
    them; skipped when the blob already fills the crop.
    """
    try:
        h, w = crop.shape[:2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        s, v, hch = hsv[:, :, 1], hsv[:, :, 2], hsv[:, :, 0]
        light = (((s < 90) & (v > 120)) |
                 ((hch >= 15) & (hch <= 40) & (s > 70) & (v > 110)))
        m = (light.astype(np.uint8) * 255)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             np.ones((5, 5), np.uint8), iterations=2)
        n, _lab, st, _c = cv2.connectedComponentsWithStats(m, 8)
        if n <= 1:
            return None
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        x, y = int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP])
        bw, bh = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])
        if bw < 24 or bh < 12:
            return None
        if (bw * bh) / float(max(1, h * w)) >= 0.80:
            return None  # already tight
        px, py = int(bw * 0.06), int(bh * 0.10)
        return crop[max(0, y - py):min(h, y + bh + py),
                    max(0, x - px):min(w, x + bw + px)]
    except Exception:
        return None


def _preprocess_variants(crop: np.ndarray) -> list:
    """Return OCR-ready variants of a plate crop.

    Colour variants come **first** because PaddleOCR reads colour far better
    than binarised images; threshold versions follow for hard cases. Small
    plates are upscaled once (aspect preserved) instead of being warped, and
    dark crops get a low-light lift. Order matters: callers try v0-v2 first.
    """
    base = rectify_plate(crop)
    try:
        if cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).mean() < 100:
            base = enhance_lowlight(base)
    except Exception:
        pass

    up = _scale_up(base)
    color = _sharpen(up)

    surf = _surface_crop(base)
    surf_color = _sharpen(_scale_up(surf)) if surf is not None else None

    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    otsu_blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, otsu = cv2.threshold(otsu_blur, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 15, 4)
    bil = cv2.bilateralFilter(gray, 5, 50, 50)
    _, otsu_bil = cv2.threshold(bil, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    variants = [color]             # v0 Paddle primary (colour + sharpened)
    if surf_color is not None and getattr(surf_color, "size", 0):
        variants.append(surf_color)   # v1 tighter plate-surface colour
    variants.append(_clahe_color(up))  # v2 colour with CLAHE
    variants.extend([
        gray,                      # grayscale
        adapt,                     # adaptive threshold
        otsu,                      # Otsu
        otsu_bil,                  # denoised Otsu
        cv2.bitwise_not(otsu),     # inverted (light text on dark)
    ])
    desk = _deskew(color)
    if desk is not color and desk is not None and desk.size:
        variants.append(desk)      # v7 deskewed colour
    return variants


# ── PaddleOCR engine ─────────────────────────────────────────────────────────

def _pairs_from_3x(item) -> list:
    """Extract (text, conf) pairs from one PaddleOCR 3.x result item.

    3.x `predict()` yields per-image dicts with 'rec_texts'/'rec_scores'
    (plus box/polys keys we ignore). Pure — unit-test with fake dicts.
    """
    out = []
    try:
        if isinstance(item, dict):
            texts = item.get("rec_texts") or []
            confs = item.get("rec_scores") or []
            for i, t in enumerate(texts):
                c = float(confs[i]) if i < len(confs) else 0.0
                if t and c > 0.1:
                    out.append((str(t), c))
            return out
    except Exception:
        pass
    return out


def _pairs_legacy(lines) -> list:
    """Extract (text, conf) pairs from 2.x-style [(box, (text, conf))] lines."""
    out = []
    try:
        for line in lines or []:
            if line and len(line) >= 2:
                txt, conf = line[1]
                if conf > 0.1:
                    out.append((str(txt), float(conf)))
    except Exception:
        pass
    return out


def _paddle_read(img: np.ndarray, gpu: bool = False) -> tuple:
    """Run PaddleOCR 3.x on a single preprocessed image.

    Returns (text, conf): concatenated recognised text + average confidence.
    Returns ("", 0.0) when the engine is session-disabled or on any failure.
    """
    try:
        reader = get_paddle_reader(gpu=gpu)
        if reader is None:
            return "", 0.0
        OCR_STATS["paddle_calls"] += 1
        if len(img.shape) == 2:
            img_input = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            img_input = img

        res = _silenced(reader.predict, img_input)
        if hasattr(res, "__iter__") and not isinstance(res, (list, dict)):
            res = list(res)
        if isinstance(res, dict):
            res = [res]

        texts, confs = [], []
        if res:
            first = res[0]
            pairs = _pairs_from_3x(first)
            if not pairs and isinstance(first, (list, tuple)):
                pairs = _pairs_legacy(first)  # legacy .ocr() shape fallback
            for txt, conf in pairs:
                texts.append(txt)
                confs.append(conf)

        if not texts:
            _dbg("paddle: no texts above 0.1")
            return "", 0.0
        # Two-line plates are often returned as separate text items and can
        # arrive out of order (bottom/top). combine_lines tries all orders and
        # keeps the most plate-like concatenation.
        combined = _combine_lines(texts)
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        _dbg(f"paddle raw={combined!r} conf={avg_conf:.2f} lines={texts!r}")
        return combined, avg_conf

    except Exception as e:
        _dbg(f"paddle FAIL {type(e).__name__}: {str(e)[:200]}")
        return "", 0.0


# ── PARSeq engine ────────────────────────────────────────────────────────────

def _parseq_read(img: np.ndarray) -> tuple:
    """Run PARSeq on a single preprocessed image.

    PARSeq is a recognition-only model — it expects an already-cropped
    text region. Returns (text, conf). Exceptions are logged under
    OCR_DEBUG=1 and collapse to ("", 0.0) otherwise.
    """
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, transform = get_parseq_model(device=device)

        # PARSeq expects RGB input; convert grayscale → BGR → RGB
        if len(img.shape) == 2:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Apply PARSeq transform and create batch
        tensor = transform(img_rgb).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(tensor)
            text, conf = _decode_parseq(model, pred)
        try:
            conf = float(conf)
        except Exception:
            conf = 0.8 if text else 0.0
        _dbg(f"parseq raw={text!r} conf={conf:.2f}")
        return (text, conf) if text else ("", 0.0)

    except Exception as e:
        _dbg(f"parseq FAIL {type(e).__name__}: {str(e)[:200]}")
        return "", 0.0


def _parseq_read_batch(imgs: list, batch_size: int = 8) -> tuple:
    """Run PARSeq on many variants in ONE batched forward pass.

    Previously ``_parseq_read_variants`` called the model once per variant
    (7 forwards per plate) and per-image forward overhead dominated CPU time.
    Batching cuts that to a single forward while keeping the same ranking.
    Falls back to per-image reads if the batch call errors.
    """
    if not imgs or PARSEQ_DISABLED:
        return "", 0.0
    try:
        import torch
        OCR_STATS["parseq_calls"] += 1
        OCR_STATS["parseq_images"] += len(imgs)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, transform = get_parseq_model(device=device)
        best, best_conf = "", 0.0
        for start in range(0, len(imgs), batch_size):
            chunk = imgs[start:start + batch_size]
            tensors = []
            for img in chunk:
                if img is None or getattr(img, "size", 0) == 0:
                    continue
                if len(img.shape) == 2:
                    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                else:
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                tensors.append(transform(rgb))
            if not tensors:
                continue
            batch = torch.stack(tensors).to(device)
            with torch.no_grad():
                preds = model(batch)
            for j in range(len(tensors)):
                text, conf = _decode_parseq(model, preds[j:j + 1])
                try:
                    conf = float(conf)
                except Exception:
                    conf = 0.8 if text else 0.0
                if _read_key(text, conf) > _read_key(best, best_conf):
                    best, best_conf = text, conf
        if best:
            _dbg(f"parseq batch best={best!r} conf={best_conf:.2f} n={len(imgs)}")
        return best, best_conf
    except Exception as e:
        _dbg(f"parseq batch FAIL {type(e).__name__}: {str(e)[:160]}")
        best, best_conf = "", 0.0
        for img in imgs:  # per-image fallback (no recursion into batch)
            text, conf = _parseq_read(img)
            if _read_key(text, conf) > _read_key(best, best_conf):
                best, best_conf = text, conf
        return best, best_conf


def _read_key(text: str, conf: float) -> tuple:
    """Ranking key for OCR reads: valid format > plate-likeness > length > conf.

    Using format score (not raw length) stops long watermark/logo strings from
    beating a shorter but genuine plate read (P0 fix).
    """
    norm = normalize_plate(text)
    fixed = confusion_fix(norm)
    return (_is_plausible_plate(fixed), _is_valid_plate(fixed),
            _is_strict_plate(fixed), _format_score(fixed),
            len(norm), float(conf or 0.0))


def _parseq_read_variants(variants: list) -> tuple:
    """Run PARSeq across all variants (batched), return best (text, conf)."""
    return _parseq_read_batch(variants)


# ── Dual-engine combiner ────────────────────────────────────────────────────

def _pick_best(paddle_text: str, paddle_conf: float,
               parseq_text: str, parseq_conf: float) -> tuple:
    """Pick the best result between PaddleOCR and PARSeq.

    Priority (P0 fix — plate-likeness before length):
      1. Indian-format confirmed (standard or BH) wins over unconfirmed
      2. Higher format_score wins (a real plate with an OCR typo beats a logo)
      3. Longer normalised text wins
      4. Higher confidence breaks ties
    """
    pn = normalize_plate(paddle_text)
    qn = normalize_plate(parseq_text)
    pf = confusion_fix(pn)
    qf = confusion_fix(qn)

    p_ok = _is_plausible_plate(pf)
    q_ok = _is_plausible_plate(qf)
    p_alnum = sum(c.isalnum() for c in pf)
    q_alnum = sum(c.isalnum() for c in qf)
    p_score = _format_score(pf)
    q_score = _format_score(qf)

    # PaddleOCR is a plate/document recogniser; PARSeq is scene-text and
    # hallucinates Indian plates (constant fake 0.8 conf). So Paddle wins
    # unless it is empty/short or clearly less plate-like.
    if p_ok and not q_ok:
        return paddle_text, paddle_conf
    if q_ok and not p_ok:
        if p_alnum < 6 or p_score + 10 < q_score:
            return parseq_text, parseq_conf
        return paddle_text, paddle_conf
    if p_ok and q_ok:
        pk = (_is_strict_plate(pf), p_score, float(paddle_conf or 0.0))
        qk = (_is_strict_plate(qf), q_score, float(parseq_conf or 0.0))
        return ((paddle_text, paddle_conf) if pk >= qk
                else (parseq_text, parseq_conf))

    # Neither is a plausible plate: keep Paddle unless PARSeq is markedly
    # more plate-shaped and not a short fragment.
    if p_alnum >= 4:
        if q_alnum >= 6 and q_score > p_score + 15:
            return parseq_text, parseq_conf
        return paddle_text, paddle_conf
    if q_alnum > p_alnum:
        return parseq_text, parseq_conf
    return paddle_text, paddle_conf


# ── Plate-likeness colour gate (P0) ─────────────────────────────────────────

def plate_likeness(crop: np.ndarray) -> tuple:
    """Heuristic "is this crop actually a plate?" gate.

    Indian plates are white/yellow (and occasionally green) backgrounds with
    dark text. Watermarks/logos that the detector mistakes for plates are
    usually dark/colourful with a low plate-background fraction. Returns
    ``(ok, stats)``; **fail-open** on any error so OCR never breaks.
    """
    stats: dict = {}
    try:
        if crop is None or getattr(crop, "size", 0) == 0:
            return False, {"reason": "empty"}
        h, w = crop.shape[:2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hch, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        n = float(max(1, h * w))
        white = (s < 90) & (v > 120)
        yellow = (hch >= 15) & (hch <= 40) & (s > 70) & (v > 110)
        green = (hch >= 40) & (hch <= 90) & (s > 60) & (v > 90)
        light = white | yellow | green
        bg_frac = float(light.sum()) / n
        dark_frac = float((v < 70).sum()) / n
        mean_v = float(v.mean())
        std = float(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std())

        # A real plate is ONE big light surface with dark text. The seller
        # sticker is a dark bike body with light text, so its light pixels
        # form many small fragments (largest component is tiny).
        m = (light.astype(np.uint8) * 255)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             np.ones((5, 5), np.uint8), iterations=2)
        big = 0.0
        try:
            ncomp, _lab, cstats, _cent = cv2.connectedComponentsWithStats(m, 8)
            if ncomp > 1:
                big = float(cstats[1:, cv2.CC_STAT_AREA].max()) / n
        except Exception:
            big = bg_frac

        stats = {"w": int(w), "h": int(h), "bg_frac": round(bg_frac, 3),
                 "dark_frac": round(dark_frac, 3), "big": round(big, 3),
                 "mean_v": round(mean_v, 1), "std": round(std, 1)}
        # Require one large light surface AND not a mostly-dark crop, which
        # is exactly the dark-bike + light-text sticker false positive.
        ok = (big >= 0.20 and bg_frac >= 0.25 and dark_frac <= 0.60)
        return bool(ok), stats
    except Exception as e:  # never block OCR on a gate bug
        return True, {"error": f"{type(e).__name__}: {str(e)[:80]}"}


# ── Optional EasyOCR fallback (only if installed) ───────────────────────────

def get_easyocr_reader(gpu: bool = False):
    """Lazy EasyOCR reader used only when PaddleOCR is unavailable."""
    global _easyocr_reader, _easyocr_dead
    if _easyocr_reader is None and not _easyocr_dead:
        try:
            import easyocr
            _easyocr_reader = _silenced(easyocr.Reader, ["en"], gpu=gpu)
            print("[OCR] EasyOCR fallback ready.")
        except Exception:
            _easyocr_dead = True
            return None
    return _easyocr_reader


def _easyocr_read(img: np.ndarray) -> tuple:
    """Run EasyOCR on one image. Returns (text, conf) or ("", 0.0)."""
    try:
        reader = get_easyocr_reader()
        if reader is None:
            return "", 0.0
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        res = _silenced(reader.readtext, img, detail=1)
        texts, confs = [], []
        for item in res or []:
            if len(item) >= 3 and item[1] and float(item[2]) > 0.1:
                texts.append(str(item[1]))
                confs.append(float(item[2]))
        if not texts:
            return "", 0.0
        return " ".join(texts), sum(confs) / len(confs)
    except Exception as e:
        _dbg(f"easyocr FAIL {type(e).__name__}: {str(e)[:160]}")
        return "", 0.0


def _easyocr_read_variants(variants: list) -> tuple:
    best, best_conf = "", 0.0
    for img in variants:
        text, conf = _easyocr_read(img)
        if _read_key(text, conf) > _read_key(best, best_conf):
            best, best_conf = text, conf
    return best, best_conf


def ocr_engine_status() -> dict:
    """Report which OCR engines/deps are importable (no model download).

    Safe to call at startup. ``paddle_session_ok`` is None until the reader
    has been probed; True/False afterwards.
    """
    import importlib.util
    def _has(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is not None
        except Exception:
            return False
    return {
        "paddleocr": _has("paddleocr"),
        "paddle_session_ok": _paddle_usable,
        "easyocr": _has("easyocr"),
        "parseq_deps": _has("torch") and _has("pytorch_lightning") and _has("timm"),
    }


def ensure_ocr_engines(log: bool = True) -> dict:
    """Log a one-line OCR engine availability summary; return the status dict."""
    st = ocr_engine_status()
    if log:
        live = [k for k in ("paddleocr", "easyocr", "parseq_deps") if st.get(k)]
        if not live:
            print("[OCR] WARNING: no OCR engine importable — plates will stay empty.")
        else:
            print(f"[OCR] engines available: {', '.join(live)}")
    return st


# ── Public API (unchanged signatures) ───────────────────────────────────────

def _ocr_core(crop: np.ndarray, gpu: bool = False,
              line: bool = False) -> tuple:
    """OCR one crop; rec-only fast path first, full pipeline as fallback.

    ``line=True`` means the crop is a single text row (a split half): return
    the recognition result immediately, even if it is only a partial plate
    (the caller joins the rows). ``line=False`` means a full plate crop: keep
    going until something plausible or the full detect+rec pipeline has run.
    """
    variants = _preprocess_variants(crop)

    # ── Fast path: recognition-only (no detection) on colour variants ────
    rec_text, rec_conf = "", 0.0
    for img in variants[:3]:
        t, c = _paddle_rec_read(img)
        if _read_key(t, c) > _read_key(rec_text, rec_conf):
            rec_text, rec_conf = t, c
        if line and len(normalize_plate(t)) >= 3:
            return t, c
        if (not line and _is_plausible_plate(confusion_fix(t))
                and c >= 0.4):
            _dbg(f"rec-only {t!r} ({c:.2f})")
            return t, c
    if line:
        return rec_text, rec_conf

    # ── Fallback: full detect+rec pipeline (complex/noisy crop) ──────────
    # One variant only — rec-only already covers the common case, so this is
    # a bounded last resort (~1 s) for crops the recogniser can't handle.
    paddle_text, paddle_conf = rec_text, rec_conf
    _rec_alnum = len(normalize_plate(rec_text))
    # A long-but-invalid read is almost always a different plate/bad state
    # code, not something detection will fix — skip the ~1 s fallback.
    if (not _is_plausible_plate(confusion_fix(paddle_text))
            and _rec_alnum < 8):
        for img in variants[:1]:
            try:
                t, c = _paddle_read(img, gpu=gpu)
                if _read_key(t, c) > _read_key(paddle_text, paddle_conf):
                    paddle_text, paddle_conf = t, c
            except Exception:
                pass

    # ── EasyOCR fallback (only when Paddle is unavailable) ──────────────
    if not paddle_text:
        try:
            if get_paddle_reader(gpu=gpu) is None:
                paddle_text, paddle_conf = _easyocr_read_variants(variants)
        except Exception:
            pass

    # ── PARSeq (opt-in; disabled by default — hallucinates plates) ──────
    parseq_text, parseq_conf = "", 0.0
    _p_alnum = sum(c.isalnum() for c in confusion_fix(paddle_text))
    _first_ok = (_is_plausible_plate(confusion_fix(paddle_text))
                 and paddle_conf >= 0.55)
    if not _first_ok and _p_alnum < 8 and not PARSEQ_DISABLED:
        try:
            parseq_text, parseq_conf = _parseq_read_variants(
                variants[:max(1, PARSEQ_MAX_VARIANTS)])
        except Exception:
            pass
    return _pick_best(paddle_text, paddle_conf, parseq_text, parseq_conf)


def _looks_two_line(crop: np.ndarray) -> bool:
    """True when the crop is too tall/narrow for a single-row plate.

    Single-row Indian plates are wide (roughly >= 2.6:1); two-row plates sit
    around 1.4-2.2:1.
    """
    try:
        h, w = crop.shape[:2]
        return h >= 12 and (w / max(h, 1)) < 2.6
    except Exception:
        return False


def _line_split_y(crop: np.ndarray):
    """Find the y of the blank gap between two text rows (projection profile).

    Returns None when no clear gap exists. Uses the horizontal ink profile so
    the split lands between rows instead of cutting through characters.
    """
    try:
        gray = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                if crop.ndim == 3 else crop)
        h, w = gray.shape[:2]
        if h < 16 or w < 16:
            return None
        g = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        _, bw = cv2.threshold(g, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # "ink" = text pixels (the minority Otsu class)
        ink = (255 - bw) if bw.mean() > 127 else bw
        row = ink.sum(axis=1).astype(np.float64)
        m = row.max()
        if m <= 0:
            return None
        row /= m
        H = len(row)
        lo, hi = int(H * 0.30), int(H * 0.70)
        if hi <= lo:
            return None
        idx = int(np.argmin(row[lo:hi])) + lo
        above = row[:max(1, idx - 1)].max()
        below = row[min(H - 1, idx + 1):].max()
        if row[idx] < 0.25 and above > 0.35 and below > 0.35:
            return int(round(idx * h / float(H)))
        return None
    except Exception:
        return None


def _read_two_line(crop: np.ndarray, gpu: bool = False) -> tuple:
    """Split a two-line plate at the inter-row gap, OCR each row, recombine.

    PARSeq is single-line and Paddle sometimes returns only the clearer row,
    so OCR each row separately and try all concatenation orders, keeping the
    most plate-like result.
    """
    try:
        h, w = crop.shape[:2]
        if h < 12:
            return "", 0.0
        y = _line_split_y(crop)
        if y is None:
            y = h // 2
        pad = max(2, int(h * 0.06))
        halves = [crop[:min(h, y + pad), :], crop[max(0, y - pad):, :]]
        parts = []
        for half in halves:
            if half is None or half.size == 0:
                continue
            t, c = _ocr_core(half, gpu=gpu, line=True)
            t = normalize_plate(t)
            if t:
                parts.append((t, float(c or 0.0)))
        if len(parts) < 2:
            return "", 0.0
        best = _combine_lines([p[0] for p in parts])
        conf = sum(p[1] for p in parts) / len(parts)
        _dbg(f"two-line split_y={y} parts={parts} -> {best!r}")
        return best, conf
    except Exception as e:
        _dbg(f"two-line FAIL {type(e).__name__}: {str(e)[:120]}")
        return "", 0.0


def read_plate_with_conf(crop: np.ndarray, gpu: bool = False) -> tuple:
    """OCR + confusion fix + validation. Returns (text, conf, status).

    Runs PaddleOCR and PARSeq across preprocessing variants, picks the best
    result, applies confusion fix + normalisation. If the crop looks like a
    two-line plate and the single-line read is not valid, retries on the
    top/bottom halves and recombines them. Never raises — returns
    ('', 0.0, 'unreadable') on failure.
    """
    if crop is None or getattr(crop, "size", 0) == 0:
        return "", 0.0, "unreadable"

    two_line = _looks_two_line(crop)
    if two_line:
        # Two-row plate: split at the gap and recognise each row separately
        # (much faster and more accurate than feeding both rows as one line).
        best, best_conf = _read_two_line(crop, gpu=gpu)
        fixed = confusion_fix(best)
        # Fallback: let the detector read both rows as a block.
        if not _is_plausible_plate(fixed):
            t2, c2 = _ocr_core(crop, gpu=gpu, line=False)
            if _read_key(confusion_fix(t2), c2) > _read_key(fixed, best_conf):
                fixed, best_conf = confusion_fix(t2), c2
    else:
        best, best_conf = _ocr_core(crop, gpu=gpu, line=False)
        fixed = confusion_fix(best)

    alnum = sum(c.isalnum() for c in fixed)
    if len(fixed) < 4 or alnum < 2:
        return "", 0.0, "unreadable"
    return fixed, best_conf, validate_plate(fixed)


def read_plate_checked(crop: np.ndarray, gpu: bool = False, gate: bool = True,
                       min_format_score: int = 25) -> tuple:
    """Timed wrapper around ``_read_plate_checked_impl`` (see OCR_STATS)."""
    _t0 = time.perf_counter()
    try:
        out = _read_plate_checked_impl(crop, gpu=gpu, gate=gate,
                                       min_format_score=min_format_score)
        if out and out[3] == "ok":
            OCR_STATS["ok"] += 1
        return out
    finally:
        OCR_STATS["read_secs"] += time.perf_counter() - _t0
        OCR_STATS["read_calls"] += 1


def _read_plate_checked_impl(crop: np.ndarray, gpu: bool = False, gate: bool = True,
                             min_format_score: int = 25) -> tuple:
    """OCR with plate-quality gates. Returns ``(text, conf, status, reason)``.

    Adds on top of ``read_plate_with_conf`` (which is left unchanged):
      1. geometry gate on the crop (min 40px wide, plate-like aspect)
      2. colour gate (white/yellow/green background) — kills logo/watermark
         false positives; disable with ``gate=False``
      3. plausibility gate on the OCR text (format_score >= min_format_score)
    Any rejected read returns ``("", 0.0, "unreadable", reason)``.
    Never raises.
    """
    try:
        if crop is None or getattr(crop, "size", 0) == 0:
            return "", 0.0, "unreadable", "empty"
        if gate:
            h, w = crop.shape[:2]
            gok, greason = _plate_geometry_ok(
                (0, 0, w, h), min_width=40, min_height=10,
                min_aspect=1.2, max_aspect=4.2)
            if not gok:
                return "", 0.0, "unreadable", f"geometry:{greason}"
            like, _stats = plate_likeness(crop)
            if not like:
                return "", 0.0, "unreadable", "not_plate_like"
        text, conf, status = read_plate_with_conf(crop, gpu=gpu)
        if not text:
            return "", 0.0, "unreadable", "no_text"
        if gate:
            score = _format_score(text)
            if score < min_format_score and not _is_valid_plate(text):
                return "", 0.0, "unreadable", f"implausible(score={score})"
        return text, conf, status, "ok"
    except Exception as e:
        _dbg(f"read_plate_checked FAIL {type(e).__name__}: {str(e)[:160]}")
        return "", 0.0, "unreadable", "error"


def read_plate(crop: np.ndarray, gpu: bool = False) -> str:
    """
    Extract text from a license plate crop (compat wrapper).
    Now delegates to read_plate_with_conf() so rectify + confusion fix apply.
    Uses PaddleOCR + PARSeq dual engine for best accuracy.

    Args:
        crop : BGR image of the plate region
        gpu  : whether to use GPU for PaddleOCR

    Returns:
        Plate text string, or '' if nothing found
    """
    text, _, _ = read_plate_with_conf(crop, gpu=gpu)
    return text


# ── Legacy compat: get_reader shim ──────────────────────────────────────────
# Some old code may import get_reader; provide a shim that returns the paddle
# reader so those imports don't crash.

def get_reader(gpu: bool = False):
    """Legacy shim — returns the PaddleOCR reader for backwards compatibility."""
    return get_paddle_reader(gpu=gpu)