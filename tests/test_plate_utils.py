"""Pure tests for utils/plate_utils.py (P0 plate fixes).

No cv2/torch/numpy needed — safe to run anywhere:
    python tests/test_plate_utils.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.plate_utils import (
    clean,
    combine_lines,
    format_score,
    is_valid_plate,
    is_strict_plate,
    is_plausible_plate,
    state_code_ok,
    plate_geometry_ok,
    pick_associated_plate,
    plate_consensus,
)


def test_clean():
    assert clean(" gj-01.ab 1234 ") == "GJ01AB1234"
    assert clean("") == ""
    assert clean(None) == ""


def test_valid_standard_and_bh():
    assert is_valid_plate("GJ01AB1234") is True
    assert is_valid_plate("gj-01-ab-1234") is True
    assert is_valid_plate("22BH1234AB") is True
    assert is_valid_plate("LEA") is False
    assert is_valid_plate("") is False


def test_format_score_orders_real_above_logo():
    real = format_score("GJ01AB1234")
    typo = format_score("GJO1AB1234")
    logo1 = format_score("BERGERS")
    logo2 = format_score("PH01OGR4PHY")
    assert real == 100
    assert typo >= 60
    assert logo1 == 0
    assert logo2 < 40
    assert real > typo > logo2 >= logo1


def test_geometry_rejects_tiny_and_square():
    ok, _ = plate_geometry_ok((0, 0, 46, 24))
    assert ok is True
    ok, reason = plate_geometry_ok((0, 0, 17, 17))
    assert ok is False and "narrow" in reason
    ok, _ = plate_geometry_ok((0, 0, 60, 60))  # square → not a plate
    assert ok is False


def test_association_picks_bike_plate_not_neighbour():
    bike = (100, 100, 400, 500)
    candidates = [
        ((500, 500, 560, 530), 0.95),   # neighbour, outside bike
        ((180, 380, 300, 420), 0.60),   # inside lower half of THIS bike
    ]
    idx, score = pick_associated_plate(candidates, bike)
    assert idx == 1
    assert score > 0


def test_association_rejects_plate_in_top_quarter():
    bike = (100, 100, 400, 500)
    idx, _ = pick_associated_plate([((180, 110, 300, 140), 0.9)], bike)
    assert idx == -1


def test_consensus_exact_majority():
    reads = [("KA01AB1234", 0.8, 100), ("KA01AB1234", 0.7, 50),
             ("KA01AB1235", 0.6, 80)]
    text, conf = plate_consensus(reads)
    assert text == "KA01AB1234"
    assert 0.0 <= conf <= 1.0


def test_consensus_beats_logo():
    reads = [("GJ01AB1234", 0.9, 200), ("SH1MP0R1M", 0.95, 10),
             ("GJ01AB1234", 0.6, 40)]
    text, _ = plate_consensus(reads)
    assert text == "GJ01AB1234"


def test_consensus_single_read():
    text, conf = plate_consensus([{"text": "MH12DE1433", "conf": 0.7,
                                   "sharpness": 120}])
    assert text == "MH12DE1433"
    assert abs(conf - 0.7) < 1e-6


def test_consensus_empty():
    assert plate_consensus([]) == ("", 0.0)


def test_combine_two_lines_top_bottom():
    assert combine_lines(["GJ01", "AB1234"]) == "GJ01AB1234"


def test_combine_two_lines_bottom_first():
    # OCR often returns the bottom row first; must reorder into a valid plate.
    assert combine_lines(["AB1234", "GJ01"]) == "GJ01AB1234"


def test_combine_drops_ind_strip():
    # Two-line plate plus a vertical "IND" strip returned as a 3rd item.
    assert combine_lines(["IND", "GJ01", "AB1234"]) == "GJ01AB1234"


def test_combine_single_line_and_empty():
    assert combine_lines(["GJ01AB1234"]) == "GJ01AB1234"
    assert combine_lines([]) == ""


def test_strict_two_plus_two_plus_two_plus_four():
    assert is_strict_plate("GJ01AB1234")
    # 1-letter series is a real old plate but not the modern strict layout.
    assert is_valid_plate("GJ01A1234")
    assert not is_strict_plate("GJ01A1234")
    assert format_score("GJ01AB1234") > format_score("GJ01A1234")


def test_state_code_validation_rejects_fake_state():
    assert state_code_ok("GJ01AB1234")
    assert state_code_ok("22BH1234AB")
    assert not state_code_ok("IB88O4211")       # IB is not an Indian RTO
    assert is_valid_plate("IB88O4211")          # structurally fine...
    assert not is_plausible_plate("IB88O4211")  # ...but implausible state


if __name__ == "__main__":
    tests = [
        test_clean,
        test_valid_standard_and_bh,
        test_format_score_orders_real_above_logo,
        test_geometry_rejects_tiny_and_square,
        test_association_picks_bike_plate_not_neighbour,
        test_association_rejects_plate_in_top_quarter,
        test_consensus_exact_majority,
        test_consensus_beats_logo,
        test_consensus_single_read,
        test_consensus_empty,
        test_combine_two_lines_top_bottom,
        test_combine_two_lines_bottom_first,
        test_combine_drops_ind_strip,
        test_combine_single_line_and_empty,
        test_strict_two_plus_two_plus_two_plus_four,
        test_state_code_validation_rejects_fake_state,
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
