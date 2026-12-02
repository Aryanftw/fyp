"""Evidence storage: local disk only (no Docker, per project decision)."""
import os
from .config import EVIDENCE_DIR

_init = False


def save_bytes(name: str, data: bytes) -> str:
    """Save bytes under EVIDENCE_DIR, return local path."""
    global _init
    if not _init:
        os.makedirs(EVIDENCE_DIR, exist_ok=True)
        _init = True
    path = os.path.join(EVIDENCE_DIR, name)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path
