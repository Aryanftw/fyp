"""Bike tracking for the video loop.

Two layers:

* :class:`ByteTracker` — thin adapter over Ultralytics' native ByteTrack
  implementation. It associates the bike boxes produced by the single YOLO
  pass, so no extra inference is required.
* :class:`TrackManager` — owns per-track state (:class:`BikeTrack`), provides
  a greedy-IoU fallback when ByteTrack is unavailable, and exposes persistent
  ``track_id`` values for dedup + evaluation.

``BikeTrack`` also keeps the existing violation-smoothing behaviour (majority
vote over the last N frames, carry-forward rider heads, best-plate consensus).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from utils.box_utils import iou as _box_iou
from utils.plate_utils import clean, is_plausible_plate, plate_consensus


class BikeTrack:
    """Per-bike state for violation smoothing and plate voting.

    Bikes are matched frame-to-frame by ByteTrack (or IoU fallback). Each track
    keeps a sliding window of the last N raw per-frame violation sets; the
    displayed verdict is the strict-majority vote. This hides single-frame
    flicker (helmet↔nohelmet flips, 2-6 frame detection gaps). New tracks
    (< 2 frames of history) show the raw verdict so onset stays responsive.
    """

    CARRY_MAX_AGE = 3
    CARRY_DECAY = 0.90

    def __init__(self, box, window: int, track_id: int | None = None,
                 max_snapshots: int = 12):
        self.box = box
        self.track_id = track_id
        self.history: deque = deque(maxlen=max(1, int(window)))
        self.missed = 0
        # Carry-forward head boxes: [(box, conf, age)] in FRAME coords.
        # Refresh on fresh detection, age out after CARRY_MAX_AGE gap frames.
        self.carry_h: list = []
        self.carry_n: list = []
        # Best plate read seen on this track: (text, conf). Per-frame OCR
        # flickers ('4696' → '464696' → ''); the logged row carries the
        # best-so-far so one sharp frame rescues blurry neighbours.
        self.best_plate: tuple = ("", 0.0)
        # Raw per-frame reads feed a consensus vote (P0): exact majority wins,
        # otherwise Levenshtein clustering; sharp frames weigh more. This is
        # more robust than "keep the longest string", which favoured logos.
        self.plate_reads: list = []
        # Last source-frame index on which OCR actually ran (throttling).
        self.last_ocr_frame: int = -10 ** 9
        # Violation types already written for this track (once-per-track dedup).
        self.logged: set[str] = set()
        # Deferred logging holds bounded frame evidence until the track ends.
        self.snapshots: deque = deque(maxlen=max(1, int(max_snapshots)))
        # Keep one anchor per violation type so a long wait cannot evict every
        # proof frame before the plate becomes readable.
        self.anchor_snapshots: dict[str, dict] = {}
        self.pending_types: set[str] = set()
        self.observations = 0
        self.observed_types: set[str] = set()
        self.flushed: bool = False
        # Frame span (used by per-track evaluation / GT export).
        self.first_frame: int = 0
        self.last_frame: int = 0

    def touch(self, frame_id: int):
        """Record that this track was seen on ``frame_id``."""
        if not self.first_frame:
            self.first_frame = frame_id
        self.last_frame = frame_id

    def update_plate(self, text: str, conf: float, sharpness: float = 0.0,
                     frame_id: int = 0, crop=None):
        """Append this frame's read and recompute the consensus best plate.

        Store the crop with its read so the winning text can only use
        evidence from a frame that actually returned that text.
        """
        if not text:
            return
        self.plate_reads.append({
            "text": clean(text),
            "conf": float(conf or 0.0),
            "sharpness": float(sharpness or 0.0),
            "frame": int(frame_id or 0),
            "crop": crop,
        })
        if len(self.plate_reads) > 30:      # bounded memory on long tracks
            self.plate_reads = self.plate_reads[-30:]
        best_text, best_conf = plate_consensus(self.plate_reads)
        if best_text:
            self.best_plate = (best_text, float(best_conf))

    def pending(self) -> set[str]:
        """Violation types seen but not yet written for this track."""
        return set(self.pending_types - self.logged)

    def add_snapshot(self, snapshot: dict, *, confirmed=True):
        """Remember a violating frame until a plate is available."""
        if not snapshot.get("violations"):
            return
        self.snapshots.append(snapshot)
        for violation in snapshot["violations"]:
            self.anchor_snapshots.setdefault(violation, snapshot)
        if confirmed:
            self.pending_types.update(snapshot["violations"])

    def observe_violations(self, violations, strong=()):
        """Confirm a fresh strong observation or two hits in the recent window."""
        self.observations += 1
        self.history.append(violations)
        self.observed_types.update(violations)
        self.pending_types.update(
            v for v in violations if v in strong or self.history.maxlen == 1
            or sum(v in observed for observed in self.history) >= 2)

    def loggable_plate(self, min_conf: float = 0.50):
        """Return ``(text, conf, frame, crop)`` for an accepted plate."""
        accepted = [read for read in self.plate_reads
                    if read["conf"] >= min_conf and is_plausible_plate(read["text"])]
        if not accepted:
            return ("", 0.0, 0, None)
        text, _ = plate_consensus(accepted)
        best = max((read for read in accepted if read["text"] == text),
                   key=lambda read: (read["crop"] is not None,
                                     read["conf"] * (1 + min(read["sharpness"], 1000) / 500)))
        return (text, best["conf"], best["frame"] or self.last_frame, best["crop"])

    def needs_plate(self, min_conf: float = 0.50) -> bool:
        """True while a pending violation still lacks an acceptable plate."""
        return bool(self.pending()) and not any(
            read["conf"] >= min_conf and is_plausible_plate(read["text"])
            for read in self.plate_reads)

    def nearest_snapshot(self, violation: str, frame_id: int):
        """Closest violating snapshot to the plate-read frame."""
        cands = [s for s in self.snapshots
                 if violation in s.get("violations", ())
                 and violation not in self.logged]
        if not cands:
            return self.anchor_snapshots.get(violation)
        target = int(frame_id or self.last_frame or 0)
        return min(cands, key=lambda s: (abs(int(s["frame"]) - target),
                                         int(s["frame"])))

    def mark_logged(self, violations):
        self.logged.update(violations)

    def plate_locked(self, min_reads: int = 3, min_conf: float = 0.82) -> bool:
        """True once this track has a stable, plausible plate.

        Callers can slow down OCR once multiple reads agree on the same text.
        """
        text, conf = self.best_plate
        return (sum(read["text"] == text for read in self.plate_reads) >= min_reads
                and bool(text) and conf >= min_conf
                and is_plausible_plate(text))

    def get_carry(self):
        """Recent head boxes as frame-coord Detections (conf-decayed by age).

        Ages the store by one frame; drops items older than CARRY_MAX_AGE.
        """
        from detection.model_inference import Detection

        out = {"helmets": [], "nohelmets": []}
        for key, attr in (("helmets", "carry_h"), ("nohelmets", "carry_n")):
            kept = []
            for box, conf, age in getattr(self, attr):
                age += 1
                if age > self.CARRY_MAX_AGE:
                    continue
                kept.append((box, conf, age))
                cls = "with helmet" if key == "helmets" else "without helmet"
                out[key].append(Detection(
                    cls=cls, conf=conf * (self.CARRY_DECAY ** age), box=box))
            setattr(self, attr, kept)
        return out

    def refresh_carry(self, frame_heads: dict):
        """Replace carry with fresh dets (age 0); keep aging gaps untouched."""
        fresh = frame_heads.get("helmets", [])
        if fresh:
            self.carry_h = [(d.box, d.conf, 0) for d in fresh]
        fresh = frame_heads.get("nohelmets", [])
        if fresh:
            self.carry_n = [(d.box, d.conf, 0) for d in fresh]

    def verdict(self):
        if len(self.history) < 2:
            return None  # too young — caller shows raw
        counts: dict = {}
        for vs in self.history:
            for v in vs:
                counts[v] = counts.get(v, 0) + 1
        n = len(self.history)
        return sorted([v for v, c in counts.items() if c * 2 > n])


def match_tracks(tracks: list, boxes: list, iou_thresh: float = 0.30):
    """Greedy IoU matching: returns {box_idx: track} + list of unmatched box idx."""
    assigned_t, matched_b = {}, set()
    order = sorted(range(len(boxes)),
                   key=lambda i: (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]),
                   reverse=True)  # big boxes pick first (stable anchors)
    for i in order:
        best, best_ov = None, iou_thresh
        for t in tracks:
            if t in assigned_t.values():
                continue
            try:
                ov = _box_iou(boxes[i], t.box)
            except Exception:
                ov = 0.0
            if ov > best_ov:
                best, best_ov = t, ov
        if best is not None:
            assigned_t[i] = best
            matched_b.add(i)
    return assigned_t, [i for i in range(len(boxes)) if i not in matched_b]


class _Boxes:
    """Minimal Results-like adapter understood by Ultralytics' BYTETracker."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        x1, y1, x2, y2 = self.xyxy.T
        self.xywh = np.stack(
            [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return _Boxes(self.xyxy[idx], self.conf[idx], self.cls[idx])


class ByteTracker:
    """Adapter around ``ultralytics.trackers.byte_tracker.BYTETracker``.

    The stock tracker is tuned for person detection (high=0.25/low=0.10). We
    lower the thresholds to the bike detector's operating range so every box
    that reaches the pipeline is associated immediately; no extra YOLO pass is
    performed.
    """

    def __init__(self, high: float = 0.10, low: float = 0.05,
                 new: float = 0.10, buffer: int = 60, match: float = 0.80):
        from types import SimpleNamespace
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(
            track_high_thresh=float(high),
            track_low_thresh=float(low),
            new_track_thresh=float(new),
            track_buffer=int(buffer),
            match_thresh=float(match),
            fuse_score=True,
        )
        self._tracker = BYTETracker(args)

    def update(self, boxes, confs, frame=None) -> dict:
        """Return ``{detection_index: track_id}`` for the current frame."""
        if not boxes:
            out = self._tracker.update(_Boxes([], [], []), frame)
        else:
            out = self._tracker.update(
                _Boxes(boxes, confs, [0] * len(boxes)), frame)
        mapping = {}
        arr = np.asarray(out)
        if arr.size == 0:
            return mapping
        for row in arr.reshape(-1, arr.shape[-1]):
            if row.shape[0] < 8:
                continue
            idx, tid = int(row[7]), int(row[4])
            mapping[idx] = tid
        return mapping

    def reset(self):
        self._tracker.reset()


class TrackManager:
    """Owns persistent bike tracks and their smoothing/plate state.

    ``mode='bytetrack'`` uses Ultralytics ByteTrack; ``mode='iou'`` uses the
    greedy IoU matcher; ``mode='none'`` disables tracking (dedup then falls
    back to per-frame logging).
    """

    def __init__(self, mode: str = "bytetrack", window: int = 5,
                 iou_thresh: float = 0.30, missed: int = 5,
                 high_thresh: float = 0.10, low_thresh: float = 0.05,
                 new_thresh: float = 0.10, max_snapshots: int = 12,
                 retain_byte_tracks: bool = False):
        self.requested_mode = mode
        self.window = max(1, int(window))
        self.max_snapshots = max(1, int(max_snapshots))
        self.iou_thresh = float(iou_thresh)
        self.max_missed = max(1, int(missed))
        self._next_id = 1
        # ByteTrack owns the positive ID space. Manual fallback IDs must not
        # collide with IDs ByteTrack will hand out later, so keep them negative.
        self._next_fallback_id = -1
        self._updates = 0
        self._seen_ids: set[int] = set()
        self._states: dict[int, BikeTrack] = {}
        self._iou_tracks: list[BikeTrack] = []
        self._retired: list[BikeTrack] = []
        # ByteTrack can return an ID again after our shorter miss threshold
        # retired it. Keep the old state briefly so a revival reuses the same
        # object (and therefore the same logged/pending sets).
        self._retired_states: dict[int, BikeTrack] = {}
        self._native_ids: dict[int, int] = {}
        self._byte_buffer = max(30, self.max_missed * 5)
        self._retain_byte_tracks = retain_byte_tracks
        self._byte = None
        if mode == "bytetrack":
            try:
                self._byte = ByteTracker(
                    high=high_thresh, low=low_thresh, new=new_thresh,
                    buffer=self._byte_buffer)
            except Exception:
                self._byte = None
        if self._byte is not None:
            self.mode = "bytetrack"
        elif mode in ("iou", "none"):
            self.mode = mode
        else:
            self.mode = "iou"

    def _new_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    def _new_fallback_id(self) -> int:
        tid = self._next_fallback_id
        self._next_fallback_id -= 1
        return tid

    def _state(self, track_id: int, box) -> BikeTrack:
        st = self._states.get(track_id)
        if st is None:
            retired = self._retired_states.pop(track_id, None)
            if retired is None:
                st = BikeTrack(box, self.window, track_id=track_id,
                               max_snapshots=self.max_snapshots)
            else:
                st, _retired_at = retired
                # Same identity came back: allow new violation types (or a
                # dropped unplated row) to emit, while already-logged types
                # stay deduped.
                st.flushed = False
                self._retired = [t for t in self._retired if t is not st]
            self._states[track_id] = st
        self._seen_ids.add(track_id)
        return st

    def _fallback_id(self, box, used: set) -> int | None:
        """IoU-match a detection that ByteTrack did not return this frame."""
        best, best_ov = None, self.iou_thresh
        for tid, st in self._states.items():
            if tid in used or st.missed > 1:
                continue
            try:
                ov = _box_iou(box, st.box)
            except Exception:
                ov = 0.0
            if ov > best_ov:
                best, best_ov = tid, ov
        return best

    def update(self, boxes, confs, frame_id: int) -> dict:
        """Associate boxes; return ``{box_index: BikeTrack}``."""
        if self.mode == "none":
            return {}

        if self.mode == "bytetrack":
            self._updates += 1
            native = self._byte.update(boxes, confs)
            mapping = {i: self._native_ids.get(tid, tid) for i, tid in native.items()}
            # Reserve native assignments before considering unassigned boxes.
            # Otherwise a fallback earlier in detection order can steal a bike.
            used = set(mapping.values())
            promoted = set(self._native_ids.values())
            for i, tid in native.items():
                if tid in self._native_ids or tid in self._states or tid in self._retired_states:
                    continue
                # A provisional negative ID can precede native confirmation.
                # Preserve its evidence only when the overlap is unambiguous.
                candidates = [st for key, st in self._states.items()
                              if key < 0 and key not in used and st.missed <= 1
                              and key not in promoted
                              and _box_iou(st.box, boxes[i]) >= 0.50]
                if len(candidates) == 1:
                    st = candidates[0]
                    if sum(_box_iou(st.box, box) >= 0.50 for box in boxes) == 1:
                        self._native_ids[tid] = mapping[i] = st.track_id
                        used.add(st.track_id)
                        promoted.add(st.track_id)
            out = {}
            for i, box in enumerate(boxes):
                tid = mapping.get(i)
                if tid is None:
                    tid = self._fallback_id(box, used)
                if tid is None:
                    tid = self._new_fallback_id()
                used.add(tid)
                st = self._state(tid, box)
                st.box = box
                st.missed = 0
                st.touch(frame_id)
                out[i] = st
            for tid, st in list(self._states.items()):
                if tid not in used:
                    st.missed += 1
                keep_missed = self.max_missed
                if self._retain_byte_tracks and (tid > 0 or tid in promoted):
                    keep_missed = self._byte_buffer
                if st.missed > keep_missed:
                    del self._states[tid]
                    self._retired.append(st)
                    self._retired_states[tid] = (st, self._updates)
            # Drop tombstones older than ByteTrack's own retention window
            # (measured in processed frames, not source frame ids); they can
            # no longer revive, and snapshots can be large.
            keep = max(60, self.max_missed * 10)
            for tid, (_st, retired_at) in list(self._retired_states.items()):
                if self._updates - retired_at > keep:
                    del self._retired_states[tid]
            self._native_ids = {native_id: stable for native_id, stable in self._native_ids.items()
                                if stable in self._states or stable in self._retired_states}
            return out

        # Greedy IoU fallback (original behaviour) with persistent ids.
        matched, unmatched = match_tracks(
            self._iou_tracks, boxes, self.iou_thresh)
        hit = set(matched.values())
        for t in self._iou_tracks:
            t.missed = 0 if t in hit else t.missed + 1
        for t in self._iou_tracks:
            if t.missed > self.max_missed:
                self._retired.append(t)
        self._iou_tracks = [t for t in self._iou_tracks
                            if t.missed <= self.max_missed]
        for i, t in matched.items():
            if t.missed > self.max_missed:
                continue
            t.box = boxes[i]
            t.touch(frame_id)
        for i in unmatched:
            t = BikeTrack(boxes[i], self.window, track_id=self._new_id(),
                          max_snapshots=self.max_snapshots)
            t.touch(frame_id)
            self._iou_tracks.append(t)
            self._seen_ids.add(t.track_id)
            matched[i] = t
        for i in [i for i, t in matched.items() if t not in self._iou_tracks]:
            t = BikeTrack(boxes[i], self.window, track_id=self._new_id(),
                          max_snapshots=self.max_snapshots)
            t.touch(frame_id)
            self._iou_tracks.append(t)
            self._seen_ids.add(t.track_id)
            matched[i] = t
        for t in self._iou_tracks:
            self._states[t.track_id] = t
        return matched

    def tracks_seen(self) -> int:
        """Number of distinct track identities seen so far."""
        return len(self._seen_ids)

    def pop_retired(self) -> list[BikeTrack]:
        """Tracks that just expired; caller flushes pending violations."""
        out, self._retired = self._retired, []
        return out

    def all_tracks(self) -> list[BikeTrack]:
        """Currently live tracks, for end-of-video flushing."""
        if self.mode == "iou":
            return list(self._iou_tracks)
        return list(self._states.values())

    def active(self) -> int:
        if self.mode == "iou":
            return len(self._iou_tracks)
        return sum(1 for st in self._states.values() if st.missed == 0)
