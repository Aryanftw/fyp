"""Pure tests for the bike tracker (ByteTrack adapter + IoU fallback).

No model weights are needed:
    python tests/test_tracker.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detection.tracker import BikeTrack, TrackManager, match_tracks


def test_verdict_majority():
    t = BikeTrack((0, 0, 10, 10), window=5)
    for vs in (["No Helmet"], [], ["No Helmet"], ["No Helmet"]):
        t.history.append(vs)
    assert t.verdict() == ["No Helmet"]


def test_verdict_too_young_is_raw():
    t = BikeTrack((0, 0, 10, 10), window=5)
    t.history.append(["No Helmet"])
    assert t.verdict() is None


def test_match_tracks_greedy_iou():
    tracks = [BikeTrack((0, 0, 10, 10), 5, track_id=1),
              BikeTrack((100, 100, 110, 110), 5, track_id=2)]
    matched, unmatched = match_tracks(
        tracks, [(0, 0, 10, 10), (500, 500, 510, 510)], iou_thresh=0.3)
    assert matched[0].track_id == 1
    assert unmatched == [1]


def test_iou_manager_keeps_ids():
    tm = TrackManager(mode="iou", window=3, missed=2)
    seen = []
    for f in range(1, 5):
        off = 2 * (f - 1)
        m = tm.update([(10 + off, 10, 110 + off, 160),
                       (300, 20, 400, 180)], [0.9, 0.8], f)
        seen.append({i: t.track_id for i, t in m.items()})
    assert tm.mode == "iou"
    assert seen[0] == {0: 1, 1: 2}
    assert seen[-1] == {0: 1, 1: 2}
    assert tm.tracks_seen() == 2
    assert tm.active() == 2


def test_bytetrack_manager_keeps_ids():
    tm = TrackManager(mode="bytetrack", window=3, missed=3)
    seen = []
    for f in range(1, 6):
        off = 2 * (f - 1)
        m = tm.update([(10 + off, 10, 110 + off, 160),
                       (300, 20, 400, 180)], [0.9, 0.8], f)
        seen.append({i: t.track_id for i, t in m.items()})
    assert seen[0] == {0: 1, 1: 2}
    assert seen[-1] == {0: 1, 1: 2}
    assert tm.tracks_seen() == 2


def test_new_box_gets_new_id():
    tm = TrackManager(mode="iou", window=3, missed=2)
    tm.update([(0, 0, 50, 100)], [0.9], 1)
    m = tm.update([(0, 0, 50, 100), (400, 400, 450, 500)], [0.9, 0.8], 2)
    assert m[0].track_id == 1
    assert m[1].track_id == 2


def test_bytetrack_fallback_ids_do_not_collide():
    class Stub:
        def update(self, boxes, confs):
            return {}

        def reset(self):
            pass

    tm = TrackManager(mode="bytetrack", window=3, missed=2)
    if tm.mode != "bytetrack":
        return
    tm._byte = Stub()
    t = tm.update([(0, 0, 50, 100)], [0.9], 1)[0]
    assert t.track_id < 0


def test_revived_bytetrack_id_reuses_state():
    class Stub:
        def __init__(self):
            self.mapping = {0: 7}

        def update(self, boxes, confs):
            return dict(self.mapping)

        def reset(self):
            pass

    tm = TrackManager(mode="bytetrack", window=3, missed=2)
    if tm.mode != "bytetrack":
        return
    tm._byte = Stub()
    box = (0, 0, 50, 100)
    first = tm.update([box], [0.9], 1)[0]
    assert first.track_id == 7
    first.logged.add("No Helmet")
    first.flushed = True

    tm._byte.mapping = {}
    for f in range(2, 5):
        tm.update([], [], f)
    assert tm.pop_retired() == [first]

    tm._byte.mapping = {0: 7}
    again = tm.update([box], [0.9], 5)[0]
    assert again is first
    assert again.flushed is False
    assert again.logged == {"No Helmet"}
    assert tm.tracks_seen() == 1


def test_native_assignment_reserved_before_fallback():
    class Stub:
        mapping = {0: 7}

        def update(self, boxes, confs):
            return self.mapping

    tm = TrackManager(mode="iou")
    tm.mode, tm._byte = "bytetrack", Stub()
    box = (0, 0, 100, 100)
    first = tm.update([box], [0.9], 1)[0]
    tm._byte.mapping = {1: 7}
    tracks = tm.update([(10, 0, 110, 100), box], [0.5, 0.9], 2)
    assert tracks[0] is not first
    assert tracks[1] is first


def test_native_confirmation_keeps_provisional_evidence_across_gap():
    class Stub:
        mapping = {}

        def update(self, boxes, confs):
            return self.mapping

    tm = TrackManager(mode="iou", missed=1, retain_byte_tracks=True)
    tm.mode, tm._byte = "bytetrack", Stub()
    box = (0, 0, 100, 100)
    first = tm.update([box], [0.8], 1)[0]
    first.update_plate("KA01AB1234", 0.9)
    tm._byte.mapping = {0: 7}
    assert tm.update([box], [0.8], 2)[0] is first
    tm._byte.mapping = {}
    for frame in range(3, 9):
        assert tm.update([], [], frame) == {}
    assert tm.pop_retired() == []
    tm._byte.mapping = {0: 7}
    assert tm.update([box], [0.8], 9)[0] is first
    assert tm.tracks_seen() == 1


def test_plate_evidence_matches_consensus_and_prefers_sharper_crop():
    t = BikeTrack((0, 0, 100, 100), 5)
    t.update_plate("KA01AB1234", 0.92, 20, frame_id=1, crop="blurry")
    t.update_plate("KA01AB1234", 0.85, 500, frame_id=2, crop="sharp")
    t.update_plate("KA01AB1235", 0.99, 900, frame_id=3, crop="different read")
    assert t.loggable_plate() == ("KA01AB1234", 0.85, 2, "sharp")


if __name__ == "__main__":
    tests = [
        test_verdict_majority,
        test_verdict_too_young_is_raw,
        test_match_tracks_greedy_iou,
        test_iou_manager_keeps_ids,
        test_bytetrack_manager_keeps_ids,
        test_new_box_gets_new_id,
        test_bytetrack_fallback_ids_do_not_collide,
        test_revived_bytetrack_id_reuses_state,
        test_native_assignment_reserved_before_fallback,
        test_native_confirmation_keeps_provisional_evidence_across_gap,
        test_plate_evidence_matches_consensus_and_prefers_sharper_crop,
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
