"""Optional native Redis cache. Disabled when REDIS_URL empty or Redis down.

Never raises: every helper fails open (returns None / False) so the API works
identically with SQLite-only zero-setup.
"""
import json
from .config import CACHE_TTL_S, REDIS_URL

_client = None
_tried = False


def _conn():
    global _client, _tried
    if _tried:
        return _client
    _tried = True
    if not REDIS_URL:
        return None
    try:
        import redis
        _client = redis.Redis.from_url(REDIS_URL, socket_connect_timeout=2,
                                       socket_timeout=2, decode_responses=True)
        _client.ping()
    except Exception:
        _client = None
    return _client


def enabled() -> bool:
    return _conn() is not None


def get_json(key: str):
    c = _conn()
    if not c:
        return None
    try:
        raw = c.get(key)
        return json.loads(raw) if raw else None
    except Exception:
        return None


def set_json(key: str, value, ttl: int = CACHE_TTL_S) -> bool:
    c = _conn()
    if not c:
        return False
    try:
        c.setex(key, ttl, json.dumps(value, default=str))
        return True
    except Exception:
        return False


def invalidate_prefix(prefix: str) -> None:
    c = _conn()
    if not c:
        return
    try:
        for k in c.scan_iter(f"{prefix}*", count=200):
            c.delete(k)
    except Exception:
        pass
