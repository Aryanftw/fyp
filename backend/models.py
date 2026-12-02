"""DB entities (ROADMAP 3.2). Track-aware + model-versioned so 3.1/detector
iterations don't force schema rewrites."""
import datetime as dt
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text
from .database import Base


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String(64), unique=True, nullable=False)
    password_hash = Column(String(256), nullable=False)
    role = Column(String(16), nullable=False, default="viewer")  # admin|officer|viewer


class Camera(Base):
    __tablename__ = "cameras"
    id = Column(Integer, primary_key=True)
    name = Column(String(128), nullable=False)
    source = Column(String(512), nullable=False, default="0")  # RTSP/file/webcam index
    location = Column(String(256), default="")


class Vehicle(Base):
    __tablename__ = "vehicles"
    id = Column(Integer, primary_key=True)
    plate_text = Column(String(32), unique=True, nullable=False)
    owner = Column(String(128), default="")  # mock RTO for demo


class Violation(Base):
    __tablename__ = "violations"
    id = Column(Integer, primary_key=True)
    ts = Column(DateTime, default=dt.datetime.utcnow, nullable=False)
    camera_id = Column(Integer, ForeignKey("cameras.id"), nullable=True)
    track_id = Column(Integer, nullable=True)  # from 3.1 ByteTrack; null until then
    violation_type = Column(String(32), nullable=False)  # No Helmet|Triple Riding (+P1)
    plate_text = Column(String(32), default="")
    plate_status = Column(String(16), default="unreadable")  # confirmed|unreadable
    helmet_count = Column(Integer, default=0)
    face_count = Column(Integer, default=0)
    valid_helmet_count = Column(Integer, default=0)
    unhelmeted_count = Column(Integer, default=0)
    confidence = Column(Float, default=0.0)
    model_version = Column(String(64), default="")  # e.g. helmet_enhanced-2|face_enhanced
    status = Column(String(16), default="detected")  # detected|verified|false_positive
    evidence_image = Column(Text, default="")  # storage key/path
    plate_image = Column(Text, default="")


class Challan(Base):
    __tablename__ = "challans"
    id = Column(Integer, primary_key=True)
    violation_id = Column(Integer, ForeignKey("violations.id"), nullable=False)
    amount = Column(Integer, nullable=False, default=1000)
    status = Column(String(16), default="issued")  # issued|paid|contested|closed
    pdf_path = Column(Text, default="")
    created = Column(DateTime, default=dt.datetime.utcnow, nullable=False)


class Watchlist(Base):
    """P2 stolen/suspect plates (D26). Checked on ingest, fail-open."""
    __tablename__ = "watchlist"
    id = Column(Integer, primary_key=True)
    plate_text = Column(String(32), unique=True, nullable=False)
    note = Column(String(256), default="")
    created = Column(DateTime, default=dt.datetime.utcnow, nullable=False)


class CitizenReport(Base):
    """P2 citizen uploads (D26). Officer reviews → optional violation."""
    __tablename__ = "citizen_reports"
    id = Column(Integer, primary_key=True)
    plate_text = Column(String(32), default="")
    location = Column(String(256), default="")
    image_path = Column(Text, default="")
    status = Column(String(16), default="pending")  # pending|accepted|rejected
    ts = Column(DateTime, default=dt.datetime.utcnow, nullable=False)
