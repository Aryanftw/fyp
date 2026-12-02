"""Backend smoke tests (no server needed, uses SQLite).
Skips gracefully if backend deps aren't installed (pip install -r backend/requirements.txt)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

try:
    from backend.database import Base, engine, SessionLocal
    from backend.models import Violation
    from backend.routers.violations import _plate_status
    _DEPS = True
except ModuleNotFoundError as e:
    print(f"  SKIP (install backend/requirements.txt): {e}")
    _DEPS = False


def test_plate_status():
    assert _plate_status("GJ01AB1234") == "confirmed"
    assert _plate_status("LEA") == "unreadable"
    assert _plate_status("") == "unreadable"


def test_violation_crud():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    v = Violation(violation_type="No Helmet", plate_text="GJ01AB1234",
                  track_id=7, model_version="test")
    db.add(v)
    db.commit()
    assert v.id is not None
    assert db.get(Violation, v.id).track_id == 7
    db.close()


if __name__ == "__main__":
    if not _DEPS:
        raise SystemExit(0)
    for t in (test_plate_status, test_violation_crud):
        try:
            t()
            print(f"  ✓ {t.__name__}")
        except AssertionError as e:
            print(f"  ✗ {t.__name__} → {e}")
