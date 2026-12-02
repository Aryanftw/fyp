"""
tests/test_violation_logic.py
=============================
Unit tests for the single-model violation rules (direct detection).
No models, no images — just box coordinates and expected outcomes.

Run with:  python -m pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from detection.violation_logic import check_violations


def b(x1, y1, x2, y2):
    """Shorthand box constructor."""
    return (x1, y1, x2, y2)


# Crop 500x500; bike fills most of it (crop coords)
BIKE = b(50, 100, 450, 480)


def test_no_violation_helmeted_only():
    r = check_violations(helmet_boxes=[b(100, 110, 150, 170)], bike_box_crop=BIKE,
                         crop_h=500, crop_w=500)
    assert r.violations == [], f"got {r.violations}"


def test_no_violation_empty():
    r = check_violations(bike_box_crop=BIKE, crop_h=500, crop_w=500)
    assert r.violations == []
    assert r.nohelmet_count == 0 and r.triple_count == 0 and r.mobile_count == 0


def test_no_helmet_bare_head():
    r = check_violations(nohelmet_boxes=[b(100, 110, 150, 170)], bike_box_crop=BIKE,
                         crop_h=500, crop_w=500)
    assert r.violations == ["No Helmet"]
    assert r.unhelmeted_count == 1


def test_no_helmet_mixed_riders():
    r = check_violations(helmet_boxes=[b(100, 110, 150, 170)],
                         nohelmet_boxes=[b(200, 120, 250, 180)],
                         bike_box_crop=BIKE, crop_h=500, crop_w=500)
    assert "No Helmet" in r.violations
    assert r.valid_helmet_count == 1


def test_triple_riding_associated():
    # Triple box ~ bike box → IoU high → counts
    r = check_violations(triple_boxes=[b(60, 110, 440, 470)], bike_box_crop=BIKE,
                         crop_h=500, crop_w=500)
    assert r.violations == ["Triple Riding"]
    assert r.triple_count == 1


def test_triple_riding_neighbour_rejected():
    # Triple box far from this bike → IoU ~0 → not ours
    r = check_violations(triple_boxes=[b(600, 600, 700, 700)], bike_box_crop=BIKE,
                         crop_h=1000, crop_w=1000)
    assert "Triple Riding" not in r.violations
    assert r.triple_count == 0


def test_triple_riding_no_bike_box():
    # Without bike ref, any triple counts (crop scoping)
    r = check_violations(triple_boxes=[b(60, 110, 440, 470)], crop_h=500, crop_w=500)
    assert "Triple Riding" in r.violations


def test_mobile_use():
    r = check_violations(mobile_boxes=[b(100, 110, 140, 160)], bike_box_crop=BIKE,
                         crop_h=500, crop_w=500)
    assert r.violations == ["Mobile Use"]


def test_all_three():
    r = check_violations(nohelmet_boxes=[b(100, 110, 150, 170)],
                         triple_boxes=[b(60, 110, 440, 470)],
                         mobile_boxes=[b(200, 120, 230, 170)],
                         bike_box_crop=BIKE, crop_h=500, crop_w=500)
    assert r.violations == ["No Helmet", "Triple Riding", "Mobile Use"]


if __name__ == "__main__":
    tests = [
        test_no_violation_helmeted_only,
        test_no_violation_empty,
        test_no_helmet_bare_head,
        test_no_helmet_mixed_riders,
        test_triple_riding_associated,
        test_triple_riding_neighbour_rejected,
        test_triple_riding_no_bike_box,
        test_mobile_use,
        test_all_three,
    ]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"  ✓ {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  ✗ {t.__name__}  →  {e}")
    print(f"\n{passed}/{len(tests)} tests passed.")
