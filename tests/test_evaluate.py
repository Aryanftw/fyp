"""Pure tests for evaluate.py (clip-level plate/violation metrics).

No cv2/torch needed:
    python tests/test_evaluate.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import evaluate as ev


def _pred(plate, count, violations, conf=0.9):
    return {
        "plate": plate, "count": count, "violations": set(violations),
        "mean_conf": conf, "statuses": {"confirmed"},
    }


def _gt(text, violations=("No Helmet",)):
    return {"text": text, "violations": set(violations)}


def test_cer_identical_and_edit():
    assert ev.cer("MP04ZR7493", "MP04ZR7493") == 0.0
    assert abs(ev.cer("MP04ZR7493", "MP04ZR7293") - 0.1) < 1e-9
    assert abs(ev.cer("ABC", "ABCD") - 0.25) < 1e-9
    assert ev.cer("", "") == 0.0


def test_split_and_canon_violations():
    assert ev.split_violations("No Helmet; Triple Riding") == {
        "No Helmet", "Triple Riding"}
    assert ev.split_violations("no-helmet") == {"No Helmet"}
    assert ev.split_violations("") == set()
    assert ev.canon_type("using mobile") == "Mobile Use"
    assert ev.canon_type("Triple-Riding") == "Triple Riding"


def test_match_plates_exact_and_fuzzy():
    gt = [_gt("MP04ZR7493")]
    exact = ev.match_plates(gt, {"MP04ZR7493": _pred("MP04ZR7493", 10,
                                                     ["No Helmet"])})
    assert len(exact["matches"]) == 1
    assert exact["matches"][0]["exact"] is True

    fuzzy = ev.match_plates(gt, {"MP04ZR7293": _pred("MP04ZR7293", 10,
                                                     ["No Helmet"])})
    assert len(fuzzy["matches"]) == 1
    assert fuzzy["matches"][0]["exact"] is False
    assert abs(fuzzy["matches"][0]["cer"] - 0.1) < 1e-9


def test_match_plates_rejects_unrelated():
    out = ev.match_plates([_gt("MP04ZR7493")],
                          {"BERGERS": _pred("BERGERS", 50, ["No Helmet"])})
    assert out["matches"] == []
    assert len(out["unmatched_gt"]) == 1
    assert len(out["unmatched_pred"]) == 1


def test_plate_metrics_precision_recall():
    matched = {"matches": [{"gt": _gt("MP04ZR7493"),
                            "pred": _pred("MP04ZR7493", 10, ["No Helmet"]),
                            "cer": 0.0, "exact": True}],
               "unmatched_gt": [_gt("MP04YK0621")],
               "unmatched_pred": []}
    m = ev.plate_metrics(matched, n_gt=2, n_pred=1)
    assert m["exact"] == 1
    assert abs(m["exact_rate"] - 0.5) < 1e-9
    assert abs(m["precision"] - 1.0) < 1e-9
    assert abs(m["recall"] - 0.5) < 1e-9


def test_violation_metrics_tp_fp_fn():
    matched = {
        "matches": [
            {"gt": _gt("A", ["No Helmet"]),
             "pred": _pred("A", 5, ["No Helmet"]), "cer": 0.0, "exact": True},
            {"gt": _gt("B", ["No Helmet", "Triple Riding"]),
             "pred": _pred("B", 5, ["No Helmet"]), "cer": 0.0, "exact": True},
        ],
        "unmatched_gt": [],
        "unmatched_pred": [_pred("C", 5, ["Mobile Use"])],
    }
    pred_groups = {p["plate"]: p for p in
                   [x["pred"] for x in matched["matches"]] +
                   matched["unmatched_pred"]}
    v = ev.violation_metrics(matched, {"No Helmet"}, pred_groups)
    nh = v["per_type"]["No Helmet"]
    assert (nh["tp"], nh["fp"], nh["fn"]) == (2, 0, 0)
    tr = v["per_type"]["Triple Riding"]
    assert (tr["tp"], tr["fp"], tr["fn"]) == (0, 0, 1)
    mu = v["micro"]
    assert (mu["tp"], mu["fp"], mu["fn"]) == (2, 1, 1)
    assert "Mobile Use" in v["unexpected_types"]


def _write_csv(path, rows):
    header = ev.CSV_FIELDS
    with open(path, "w", newline="", encoding="utf-8") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for plate, violations, status in rows:
            w.writerow({
                "timestamp": "t", "run_id": "r", "frame_id": "1",
                "track_id": "0", "violations": violations,
                "plate_text": plate, "plate_status": status,
                "plate_conf": "0.9", "helmet_count": "0", "face_count": "0",
                "valid_helmet_count": "0", "unhelmeted_count": "1",
                "confidence": "0.5", "model_version": "test",
                "camera_id": "1", "violation_image": "",
                "plate_image": "",
            })


def test_evaluate_run_from_csv():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        csv_path = d / "violations_log.csv"
        _write_csv(csv_path, [
            ("MP04ZR7493", "No Helmet", "confirmed") for _ in range(5)
        ] + [
            ("MP04YK0621", "No Helmet", "confirmed") for _ in range(5)
        ] + [
            ("BERGERS", "No Helmet", "confirmed") for _ in range(5)
        ] + [
            ("junk", "No Helmet", "unreadable") for _ in range(5)
        ])
        gt = {
            "video": "clip.mp4", "notes": "test",
            "plates": [
                {"text": "MP04ZR7493", "violations": ["No Helmet"]},
                {"text": "MP04YK0621", "violations": ["No Helmet"]},
            ],
            "expected_violation_types": ["No Helmet"],
        }
        gt_path = d / "gt.json"
        gt_path.write_text(json.dumps(gt), encoding="utf-8")
        prof = {"frames": 100, "elapsed_s": 50.0, "detect_all_s": 5,
                "process_s": 30, "write_s": 5, "other_s": 10,
                "ocr": {"read_calls": 10, "read_secs": 5,
                        "paddle_calls": 20, "parseq_calls": 0}}
        prof_path = d / "profile.json"
        prof_path.write_text(json.dumps(prof), encoding="utf-8")

        loaded = ev.load_gt(gt_path)
        report = ev.evaluate_run(csv_path, loaded, profile_path=prof_path,
                                 min_rows=3)
        p = report["plates"]
        assert p["n_gt"] == 2 and p["matched"] == 2 and p["exact"] == 2
        assert p["exact_rate"] == 1.0
        assert abs(p["precision"] - 2 / 3) < 1e-9
        assert report["latency"]["fps"] == 2.0
        assert abs(report["latency"]["ms_per_read"] - 500.0) < 1e-6
        assert "## Plates" in ev.render_markdown(report)


def test_init_gt_template():
    with tempfile.TemporaryDirectory() as d:
        csv_path = Path(d) / "violations_log.csv"
        _write_csv(csv_path, [
            ("MP04ZR7493", "No Helmet", "confirmed") for _ in range(8)
        ] + [
            ("MP04YK0621", "No Helmet", "confirmed") for _ in range(3)
        ])
        gt = ev.init_gt(csv_path, video="clip.mp4", top_k=2, min_count=1)
        assert gt["video"] == "clip.mp4"
        assert [p["text"] for p in gt["plates"]] == [
            "MP04ZR7493", "MP04YK0621"]
        assert gt["plates"][0]["violations"] == ["No Helmet"]


def test_load_gt_videos_wrapper():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "gt.json"
        path.write_text(json.dumps({"videos": {
            "video-2.mp4": {"plates": ["MP04ZR7493"],
                            "expected_violation_types": ["No Helmet"]}
        }}), encoding="utf-8")
        gt = ev.load_gt(path, video="video-2.mp4")
        assert gt["plates"][0]["text"] == "MP04ZR7493"
        assert "No Helmet" in gt["expected_violation_types"]



def _write_tracks_csv(path, rows):
    """rows: (track_id, frame_id, plate, violations, status)."""
    header = ev.CSV_FIELDS
    with open(path, "w", newline="", encoding="utf-8") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for track_id, frame_id, plate, violations, status in rows:
            w.writerow({
                "timestamp": "t", "run_id": "r", "frame_id": str(frame_id),
                "track_id": str(track_id), "violations": violations,
                "plate_text": plate, "plate_status": status,
                "plate_conf": "0.9", "helmet_count": "0", "face_count": "0",
                "valid_helmet_count": "0", "unhelmeted_count": "1",
                "confidence": "0.5", "model_version": "test",
                "camera_id": "1", "violation_image": "", "plate_image": "",
            })


def test_has_persistent_tracks_heuristic():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "new.csv"
        _write_tracks_csv(path, [
            (tid, frame, f"MP04ZR{tid:04d}", "No Helmet", "confirmed")
            for tid in range(1, 11) for frame in (1, 2)
        ])
        assert ev.has_persistent_tracks(ev.read_rows(path)) is True

        old = Path(d) / "old.csv"
        _write_tracks_csv(old, [
            (tid, frame, "MP04ZR7493", "No Helmet", "confirmed")
            for frame in range(1, 21) for tid in range(3)
        ])
        assert ev.has_persistent_tracks(ev.read_rows(old)) is False


def test_aggregate_tracks_and_dedup():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "t.csv"
        _write_tracks_csv(path, [
            (1, 1, "MP04ZR7493", "No Helmet", "confirmed"),
            (1, 2, "MP04ZR7493", "Triple Riding", "confirmed"),
            (2, 5, "MP04YK0621", "No Helmet", "confirmed"),
        ])
        rows = ev.read_rows(path)
        tracks = ev.aggregate_tracks(rows)
        assert tracks["1"]["violations"] == {"No Helmet", "Triple Riding"}
        assert tracks["1"]["rows"] == 2
        assert tracks["1"]["frame_start"] == 1
        assert tracks["1"]["frame_end"] == 2
        assert tracks["2"]["plate"] == "MP04YK0621"
        assert ev.dedup_metrics(rows)["dedup_ok"] is True

        dup = ev.dedup_metrics(rows + [rows[0]])
        assert dup["duplicate_rows"] == 1
        assert dup["dedup_ok"] is False


def test_track_metrics_id_and_plate_match():
    gt = [
        {"track_id": 1, "text": "MP04ZR7493",
         "violations": {"No Helmet"}, "frame_start": 1, "frame_end": 10},
        {"track_id": 2, "text": "MP04YK0621",
         "violations": {"No Helmet"}, "frame_start": 20, "frame_end": 30},
    ]
    pred = {
        "1": {"track_id": "1", "plate": "MP04ZR7493",
              "violations": {"No Helmet"}, "rows": 1, "mean_conf": 0.9,
              "frame_start": 1, "frame_end": 10},
        "2": {"track_id": "2", "plate": "MP04YK0621",
              "violations": {"No Helmet"}, "rows": 1, "mean_conf": 0.9,
              "frame_start": 20, "frame_end": 30},
    }
    m = ev.track_metrics(gt, pred)
    assert m["matched"] == 2 and m["id_matched"] == 2
    assert m["plate_exact"] == 2
    assert m["violations"]["micro"]["tp"] == 2


def test_load_gt_tracks_only():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "gt.json"
        path.write_text(json.dumps({
            "video": "clip.mp4",
            "tracks": [
                {"track_id": 3, "text": "MP04ZR7493",
                 "violations": ["No Helmet"], "frame_start": 1,
                 "frame_end": 9},
            ],
        }), encoding="utf-8")
        gt = ev.load_gt(path)
        assert gt["has_tracks"] is True
        assert gt["tracks"][0]["track_id"] == 3
        assert gt["plates"][0]["text"] == "MP04ZR7493"
        assert "No Helmet" in gt["expected_violation_types"]


def test_evaluate_run_track_mode():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        csv_path = d / "tracks.csv"
        rows = []
        for tid in range(1, 7):
            rows.append((tid, tid, f"MP04ZR{7490 + tid}", "No Helmet",
                         "confirmed"))
        _write_tracks_csv(csv_path, rows)
        gt = {
            "video": "clip.mp4", "notes": "test",
            "tracks": [
                {"track_id": tid, "text": f"MP04ZR{7490 + tid}",
                 "violations": ["No Helmet"]}
                for tid in range(1, 4)
            ],
            "expected_violation_types": ["No Helmet"],
        }
        report = ev.evaluate_run(csv_path, gt, group_by="track")
        assert report["settings"]["group_by"] == "track"
        assert report["dedup"]["dedup_ok"] is True
        assert report["tracks"]["id_matched"] == 3
        assert report["tracks"]["n_pred"] == 6
        assert "## Tracks" in ev.render_markdown(report)


if __name__ == "__main__":
    tests = [
        test_cer_identical_and_edit,
        test_split_and_canon_violations,
        test_match_plates_exact_and_fuzzy,
        test_match_plates_rejects_unrelated,
        test_plate_metrics_precision_recall,
        test_violation_metrics_tp_fp_fn,
        test_evaluate_run_from_csv,
        test_init_gt_template,
        test_load_gt_videos_wrapper,
        test_has_persistent_tracks_heuristic,
        test_aggregate_tracks_and_dedup,
        test_track_metrics_id_and_plate_match,
        test_load_gt_tracks_only,
        test_evaluate_run_track_mode,
    ]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL {t.__name__}  ->  {e}")
    print(f"\n{passed}/{len(tests)} tests passed.")
    raise SystemExit(0 if passed == len(tests) else 1)
