"""Backend config (ROADMAP 3.2). No Docker — native services only.

Defaults run zero-setup (SQLite + local disk). To use native Postgres/Redis
(installed directly on host, NOT via Docker), set the URLs in .env:
  DATABASE_URL=postgresql+psycopg://traffic:traffic@localhost:5432/traffic
  REDIS_URL=redis://localhost:6379/0
"""
import os

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./violations.db")
JWT_SECRET = os.getenv("JWT_SECRET", "dev-secret-change-me")
JWT_ALG = "HS256"
JWT_EXPIRE_MIN = int(os.getenv("JWT_EXPIRE_MIN", "720"))

# Evidence storage: local disk only.
EVIDENCE_DIR = os.getenv("EVIDENCE_DIR", "./output/backend_evidence")

# Optional native Redis (frame queue / search cache). Empty = disabled.
REDIS_URL = os.getenv("REDIS_URL", "")
CACHE_TTL_S = int(os.getenv("CACHE_TTL_S", "30"))
