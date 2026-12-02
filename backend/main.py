"""FastAPI app. Run: uvicorn backend.main:app --reload (SQLite default, no Docker)."""
from fastapi import FastAPI
from . import cache
from .config import DATABASE_URL, REDIS_URL
from .database import Base, SessionLocal, engine
from .models import User  # noqa: F401 (register tables)
from . import models  # noqa: F401
from .auth import hash_pw
from .routers import ops, p2, violations
from .routers import infer as infer_router

app = FastAPI(title="Traffic Violation API (P0 3.2 + P2)")
app.include_router(violations.r)
app.include_router(ops.r)
app.include_router(p2.r)
app.include_router(infer_router.r)


@app.on_event("startup")
def _startup():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        if not db.query(User).filter_by(username="admin").first():
            db.add(User(username="admin", password_hash=hash_pw("admin123"), role="admin"))
            db.commit()
    finally:
        db.close()

    # Warm the inference stack in the background so the first upload doesn't
    # pay model/OCR init. Set INFER_WARMUP=0 to disable.
    import os as _os
    if _os.environ.get("INFER_WARMUP", "1") != "0":
        import threading as _th
        def _warm():
            try:
                from .infer import warmup
                warmup()
            except Exception:
                pass
        _th.Thread(target=_warm, daemon=True).start()


@app.get("/health")
def health():
    backend = "postgres" if DATABASE_URL.startswith("postgres") else "sqlite"
    return {"ok": True, "db": backend,
            "redis": "on" if REDIS_URL and cache.enabled() else "off"}


# Dashboard (ROADMAP 4): dependency-free static SPA, no build step.
# Visit http://localhost:8000/dashboard/ after `uvicorn backend.main:app`.
try:
    import os as _os
    from fastapi.responses import FileResponse as _FileResponse
    from fastapi.staticfiles import StaticFiles as _StaticFiles
    _FE = _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "frontend")
    if _os.path.isdir(_FE):
        app.mount("/static", _StaticFiles(directory=_FE), name="static")

        @app.get("/dashboard/", include_in_schema=False)
        def dashboard():
            return _FileResponse(_os.path.join(_FE, "index.html"))
    # Evidence images (output/violations, output/backend_evidence) for dashboard <img>.
    _OUT = _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "output")
    if _os.path.isdir(_OUT):
        app.mount("/output", _StaticFiles(directory=_OUT), name="output")
except Exception:
    pass
