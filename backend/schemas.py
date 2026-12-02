"""Pydantic schemas."""
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class ViolationIn(BaseModel):
    model_config = ConfigDict(protected_namespaces=())  # allow `model_version` field name

    camera_id: int | None = None
    track_id: int | None = None
    violation_type: str
    plate_text: str = ""
    helmet_count: int = 0
    face_count: int = 0
    valid_helmet_count: int = 0
    unhelmeted_count: int = 0
    confidence: float = 0.0
    model_version: str = ""
    evidence_image: str = ""
    plate_image: str = ""


class ViolationOut(ViolationIn):
    id: int
    ts: datetime
    plate_status: str = ""
    status: str = ""


class VerifyIn(BaseModel):
    status: str = Field(pattern="^(verified|false_positive)$")
    plate_text: str | None = None  # officer OCR correction


class ChallanIn(BaseModel):
    violation_id: int
    amount: int = 1000


class UserCreate(BaseModel):
    username: str
    password: str
    role: str = "viewer"


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
