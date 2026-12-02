"""Live pub/sub hub for WS overlays (D24). In-process, fail-open.

- subscribe(camera_id) -> asyncio.Queue
- publish(camera_id, payload): fan-out to that camera's queues (drop-full)
- history per camera (last 20 payloads) so new WS clients get instant state
"""
import asyncio
from collections import defaultdict, deque

_subs: dict[int, set] = defaultdict(set)
_hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=20))


def history(camera_id: int) -> list:
    return list(_hist.get(int(camera_id), []))


def subscribe(camera_id: int) -> "asyncio.Queue":
    q: asyncio.Queue = asyncio.Queue(maxsize=50)
    _subs[int(camera_id)].add(q)
    return q


def unsubscribe(camera_id: int, q: "asyncio.Queue") -> None:
    try:
        _subs[int(camera_id)].discard(q)
    except Exception:
        pass


def publish(camera_id: int, payload: dict) -> int:
    cid = int(camera_id)
    _hist[cid].append(payload)
    n = 0
    for q in list(_subs.get(cid, set())):
        try:
            q.put_nowait(payload)
            n += 1
        except asyncio.QueueFull:
            pass
        except Exception:
            pass
    return n
