"""JWT auth + RBAC (admin|officer|viewer). bcrypt used directly (passlib is
unmaintained and breaks against bcrypt>=4 — see D19)."""
import datetime as dt
import bcrypt
import jwt
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session
from .config import JWT_ALG, JWT_EXPIRE_MIN, JWT_SECRET
from .database import get_db
from .models import User

oauth2 = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


def hash_pw(p: str) -> str:
    return bcrypt.hashpw(p.encode()[:72], bcrypt.gensalt()).decode()


def verify_pw(p: str, h: str) -> bool:
    try:
        return bcrypt.checkpw(p.encode()[:72], h.encode())
    except Exception:
        return False


def make_token(username: str, role: str) -> str:
    exp = dt.datetime.utcnow() + dt.timedelta(minutes=JWT_EXPIRE_MIN)
    return jwt.encode({"sub": username, "role": role, "exp": exp}, JWT_SECRET, algorithm=JWT_ALG)


def current_user(db: Session = Depends(get_db), token: str = Depends(oauth2)) -> User:
    try:
        data = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])
    except jwt.PyJWTError:
        raise HTTPException(401, "invalid token")
    u = db.query(User).filter_by(username=data.get("sub")).first()
    if not u:
        raise HTTPException(401, "unknown user")
    return u


def require(*roles: str):
    def _dep(u: User = Depends(current_user)) -> User:
        if u.role not in roles and u.role != "admin":
            raise HTTPException(403, "forbidden")
        return u
    return _dep
