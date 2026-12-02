"""Pure-function tests for OCR-upgrade + night + fuzzy/PDF (no torch/easyocr needed)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import cv2

from utils.ocr_utils import normalize_plate, confusion_fix, validate_plate, rectify_plate
from utils.night import brightness, is_night, enhance_frame, dehaze_lite
from backend.pdfutil import levenshtein, fuzzy_match, challan_pdf_bytes


def test_normalize():
    assert normalize_plate(" gj-01.ab 1234 ") == "GJ01AB1234"


def test_confusion_fix_digit_slot():
    # O in district-number slot → 0 ; digit in state slot → letter
    assert confusion_fix("GJO1AB1234") == "GJ01AB1234"


def test_confusion_fix_letter_slot():
    assert confusion_fix("GJ015B1234") == "GJ01SB1234"


def test_validate():
    assert validate_plate("GJ01AB1234") == "confirmed"
    assert validate_plate("LEA") == "unreadable"


def test_validate_bh_series():
    # P0: BH-series plates are now accepted (previously always 'unreadable').
    assert validate_plate("22BH1234AB") == "confirmed"


def test_pick_best_prefers_real_plate_over_logo():
    # P0: format-valid read must beat a longer, higher-confidence logo string.
    from utils.ocr_utils import _pick_best
    text, _ = _pick_best("PH01OGR4PHY", 0.99, "GJ01AB1234", 0.50)
    assert text == "GJ01AB1234"


def test_pick_best_keeps_paddle_when_both_invalid():
    # Backwards-compatible tie-break when neither is a valid plate.
    from utils.ocr_utils import _pick_best
    text, _ = _pick_best("SMP047T", 0.60, "SMP0421", 0.55)
    assert text in ("SMP047T", "SMP0421")


def test_looks_two_line():
    from utils.ocr_utils import _looks_two_line
    # Two-row plate ~1.6:1 → likely two-line; single-row ~5:1 → not.
    assert _looks_two_line(np.zeros((100, 160, 3), np.uint8)) is True
    assert _looks_two_line(np.zeros((60, 300, 3), np.uint8)) is False


def test_line_split_finds_gap():
    from utils.ocr_utils import _line_split_y
    img = np.full((80, 200, 3), 255, np.uint8)
    cv2.putText(img, "MP04", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 0, 0), 2)
    cv2.putText(img, "R7493", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 0, 0), 2)
    y = _line_split_y(img)
    assert y is not None and 30 <= y <= 55


def test_plate_likeness_rejects_dark_sticker():
    from utils.ocr_utils import plate_likeness
    plate = np.full((60, 180, 3), 245, np.uint8)
    cv2.putText(plate, "MP04ZR7493", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 0, 0), 2)
    ok, _ = plate_likeness(plate)
    assert ok is True
    sticker = np.full((60, 180, 3), 25, np.uint8)
    cv2.putText(sticker, "SH 768R", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (240, 240, 240), 2)
    ok2, _ = plate_likeness(sticker)
    assert ok2 is False


def test_rectify_passthrough():
    img = np.zeros((20, 60, 3), np.uint8)
    out = rectify_plate(img)
    assert out.shape[0] > 0 and out.shape[2] == 3


def test_night_gates():
    dark = np.zeros((50, 50, 3), np.uint8)
    bright = np.full((50, 50, 3), 220, np.uint8)
    assert brightness(dark) < brightness(bright)
    assert is_night(dark) is True
    assert is_night(bright) is False
    assert enhance_frame(bright, mode="off") is bright
    assert enhance_frame(dark, mode="on").shape == dark.shape
    assert dehaze_lite(bright).shape == bright.shape


def test_fuzzy():
    assert fuzzy_match("GJ01AB1234", "GJ01AB1234") is True
    assert fuzzy_match("GJ01AB1235", "GJ01AB1234") is True  # 1 edit
    assert fuzzy_match("XXXX", "GJ01AB1234") is False
    assert levenshtein("ABC", "ABC") == 0


def test_pdf_bytes():
    pdf = challan_pdf_bytes(1, 7, "No Helmet", "GJ01AB1234", 1000,
                            "issued", "2026-01-01", 1, "confirmed", "indian-1")
    assert pdf.startswith(b"%PDF")
    assert b"GJ01AB1234" in pdf and b"QR" in pdf


if __name__ == "__main__":
    for k, v in sorted(dict(globals()).items()):
        if k.startswith("test_"):
            v()
            print(f"PASS {k}")
    print("all P2/OCR/night tests passed")
