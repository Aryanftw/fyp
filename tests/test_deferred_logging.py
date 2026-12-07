"""Deferred plate-gated logging tests (D36).

The emission helper is pure Python given a fake logger/config, so no model or
video is needed:
    python tests/test_deferred_logging.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detection import runner
from detection.runner import _emit_track
from detection.tracker import BikeTrack


class FakeLogger:
    def __init__(self):
        self.rows = []

    def save(self, **kw):
        self.rows.append(kw)
        return len(self.rows)


CFG = SimpleNamespace(plate_log_conf=0.50, model_version="test",
                      camera_id=1)


def snap(frame, violations):
    return {
        "frame": frame,
        "moto_idx": 0,
        "violations": list(violations),
        "helmet_count": 0,
        "face_count": 0,
        "valid_helmet_count": 0,
        "unhelmeted_count": 1,
        "moto_crop": None,
        "plate_crop": None,
        "plate_text": "",
        "plate_conf": 0.0,
    }


def new_track(max_snapshots=12):
    return BikeTrack((0, 0, 100, 100), 5, track_id=1,
                     max_snapshots=max_snapshots)


def test_waits_for_plate_then_emits_original_frame():
    t = new_track()
    t.add_snapshot(snap(10, ["No Helmet"]))
    logger = FakeLogger()
    assert _emit_track(t, CFG, logger, [], {}, {}, allow_blank=False) == 0
    assert logger.rows == []
    assert t.pending() == {"No Helmet"}

    t.update_plate("KA01AB1234", 0.92, frame_id=18)
    rows, track_rows, track_plate = [], {}, {}
    assert _emit_track(t, CFG, logger, rows, track_rows, track_plate,
                       allow_blank=False) == 1
    assert len(logger.rows) == 1
    assert logger.rows[0]["frame_id"] == 10
    assert logger.rows[0]["plate_text"] == "KA01AB1234"
    assert rows[0]["frame"] == 10
    assert track_rows[1][0] is rows[0]
    assert track_plate[1] == "KA01AB1234"
    assert t.pending() == set()


def test_picks_nearest_violating_snapshot_to_plate_frame():
    t = new_track()
    for f in (10, 20, 30):
        t.add_snapshot(snap(f, ["No Helmet"]))
    t.update_plate("KA01AB1234", 0.92, frame_id=26)
    logger = FakeLogger()
    _emit_track(t, CFG, logger, [], {}, {}, allow_blank=False)
    assert len(logger.rows) == 1
    assert logger.rows[0]["frame_id"] == 30


def test_multiple_violation_types_emit_once_each():
    t = new_track()
    t.add_snapshot(snap(10, ["No Helmet"]))
    t.add_snapshot(snap(12, ["Triple Riding"]))
    t.update_plate("KA01AB1234", 0.92, frame_id=11)
    logger = FakeLogger()
    _emit_track(t, CFG, logger, [], {}, {}, allow_blank=False)
    assert len(logger.rows) == 2
    assert {r["frame_id"] for r in logger.rows} == {10, 12}
    assert t.pending() == set()
    # A second call must not duplicate rows.
    _emit_track(t, CFG, logger, [], {}, {}, allow_blank=False)
    assert len(logger.rows) == 2


def test_blank_row_only_on_final_flush():
    t = new_track()
    t.add_snapshot(snap(5, ["No Helmet"]))
    logger = FakeLogger()
    assert _emit_track(t, CFG, logger, [], {}, {}, allow_blank=False) == 0
    assert logger.rows == []
    assert _emit_track(t, CFG, logger, [], {}, {}, allow_blank=True,
                       final=True) == 1
    assert logger.rows[0]["plate_text"] == ""
    assert logger.rows[0]["frame_id"] == 5
    assert t.flushed is True


def test_drop_unplated_does_not_emit_blank():
    t = new_track()
    t.add_snapshot(snap(5, ["No Helmet"]))
    logger = FakeLogger()
    assert _emit_track(t, CFG, logger, [], {}, {}, allow_blank=False,
                       final=True) == 0
    assert logger.rows == []
    assert t.flushed is True


def test_anchor_keeps_first_frame_after_deque_eviction():
    t = new_track(max_snapshots=2)
    t.add_snapshot(snap(1, ["No Helmet"]))
    for f in (2, 3, 4):
        t.add_snapshot(snap(f, ["Triple Riding"]))
    assert t.nearest_snapshot("No Helmet", 4)["frame"] == 1


def test_isolated_weak_hit_on_mature_track_does_not_emit():
    track = new_track()
    for violations in ([], [], ["No Helmet"], [], []):
        track.observe_violations(violations)
    track.add_snapshot(snap(3, ["No Helmet"]), confirmed=False)
    logger = FakeLogger()
    assert _emit_track(track, CFG, logger, [], {}, {}, allow_blank=True, final=True) == 0
    assert logger.rows == []


@pytest.mark.parametrize("tracker", ["iou", "none"])
def test_runner_recovers_sparse_hits_and_keeps_later_plate(monkeypatch, tracker):
    frames = [np.full((160, 160, 3), n, np.uint8) for n in range(1, 8)]

    class Capture:
        def isOpened(self):
            return True

        def get(self, prop):
            return 160

        def read(self):
            frame = next(self.frames, None)
            return frame is not None, frame

        def release(self):
            pass

    capture = Capture()
    capture.frames = iter(frames)
    monkeypatch.setattr(runner.cv2, "VideoCapture", lambda source: capture)
    bike = SimpleNamespace(box=(10, 10, 150, 150), conf=0.9)
    plate = SimpleNamespace(box=(55, 90, 105, 110), conf=0.9)
    model = SimpleNamespace(conf=0.35, detect_all=lambda frame: {
        "bikes": [bike], "plates": [plate] if int(frame[0, 0, 0]) == 7 else []})

    def process(frame, frame_id, **kwargs):
        raw = ["No Helmet"] if frame_id in (3, 5) else []
        text = "KA01AB1234" if frame_id == 3 else ""
        return dict(annotated_frame=frame.copy(), raw_violations=raw, violations=raw,
                    has_violation=bool(raw), moto_crop=frame.copy(), frame_heads={},
                    result=SimpleNamespace(helmet_count=0, face_count=0, valid_helmet_count=0,
                                           unhelmeted_count=1, valid_nohelmet_count=1),
                    plate_text=text, plate_conf=0.65 if text else 0.0,
                    plate_crop=frame[:4, :4] if text else None, plate_sharpness=0.0,
                    plate_reason="ok" if text else "no_plate")

    late_reads = []

    def read(crop, **kwargs):
        late_reads.append(int(crop[0, 0, 0]))
        return "KA01AB1234", 0.95, "confirmed", "ok"

    monkeypatch.setattr(runner, "process_motorcycle", process)
    monkeypatch.setattr(runner, "read_plate_checked", read)
    logger = FakeLogger()
    result = runner.run_video("sample", model, logger=logger, config=runner.RunnerConfig(
        tracker=tracker, ocr_every=1, night="off", no_orphans=True))
    if tracker == "none":
        assert late_reads == []
        assert [row["frame_id"] for row in logger.rows] == [3, 5]
        assert all(row["track_id"] is None for row in logger.rows)
        assert result["rows_with_plate"] == 1
    else:
        assert late_reads == [7]
        assert len(logger.rows) == 1
        row = logger.rows[0]
        assert row["frame_id"] == 5
        assert row["plate_text"] == "KA01AB1234"
        assert row["plate_conf"] == 0.95
        assert row["moto_crop"][0, 0, 0] == 5
        assert row["plate_crop"][0, 0, 0] == 7


if __name__ == "__main__":
    tests = [
        test_waits_for_plate_then_emits_original_frame,
        test_picks_nearest_violating_snapshot_to_plate_frame,
        test_multiple_violation_types_emit_once_each,
        test_blank_row_only_on_final_flush,
        test_drop_unplated_does_not_emit_blank,
        test_anchor_keeps_first_frame_after_deque_eviction,
        test_isolated_weak_hit_on_mature_track_does_not_emit,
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
