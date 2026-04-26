"""
SQLAlchemy ORM models for the Behavioral Biometrics system.
"""

from sqlalchemy import (
    Column, Integer, String, Float, Boolean, DateTime, Text, LargeBinary, ForeignKey, JSON
)
from sqlalchemy.orm import relationship
from datetime import datetime, timezone
from app.database import Base


class User(Base):
    """Registered user with biometric profile."""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(100), unique=True, index=True, nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)  # For initial account creation only
    is_enrolled = Column(Boolean, default=False)
    enrollment_count = Column(Integer, default=0)
    is_trained = Column(Boolean, default=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc),
                       onupdate=lambda: datetime.now(timezone.utc))

    # Per-user authentication threshold (dynamic)
    auth_threshold = Column(Float, default=0.5)
    # Feature centroid for drift detection (JSON serialized)
    feature_centroid = Column(Text, nullable=True)
    # Golden baseline from enrollment (cannot be overwritten)
    golden_baseline = Column(Text, nullable=True)

    # Relationships
    keystroke_samples = relationship("KeystrokeSample", back_populates="user", cascade="all, delete-orphan")
    trained_models = relationship("TrainedModel", back_populates="user", cascade="all, delete-orphan")
    auth_logs = relationship("AuthLog", back_populates="user", cascade="all, delete-orphan")
    sessions = relationship("SessionState", back_populates="user", cascade="all, delete-orphan")


class KeystrokeSample(Base):
    """Stored keystroke timing data (encrypted)."""
    __tablename__ = "keystroke_samples"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    # Encrypted feature vector (AES-256-GCM)
    encrypted_features = Column(LargeBinary, nullable=False)
    # Feature hash for template protection (irreversible)
    feature_hash = Column(String(128), nullable=True)
    # Metadata
    phrase_type = Column(String(20), default="fixed")  # "fixed" or "free"
    sample_quality_score = Column(Float, default=1.0)
    is_baseline = Column(Boolean, default=False)  # Part of golden baseline
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    # Number of keystrokes in this sample
    keystroke_count = Column(Integer, default=0)

    user = relationship("User", back_populates="keystroke_samples")


class TrainedModel(Base):
    """Serialized ML model for a user."""
    __tablename__ = "trained_models"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    model_type = Column(String(50), nullable=False)  # "svm", "rf", "gbm", "ensemble"
    model_blob = Column(LargeBinary, nullable=False)  # joblib serialized
    # Performance metrics from training
    accuracy = Column(Float, nullable=True)
    far = Column(Float, nullable=True)  # False Accept Rate
    frr = Column(Float, nullable=True)  # False Reject Rate
    eer = Column(Float, nullable=True)  # Equal Error Rate
    ensemble_weight = Column(Float, default=1.0)
    # Feature importance (JSON)
    feature_importance = Column(Text, nullable=True)
    # Training metadata
    training_samples = Column(Integer, default=0)
    version = Column(Integer, default=1)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    user = relationship("User", back_populates="trained_models")


class AuthLog(Base):
    """Authentication attempt log for audit and metrics."""
    __tablename__ = "auth_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    auth_type = Column(String(20), nullable=False)  # "verification", "continuous", "enrollment"
    confidence_score = Column(Float, nullable=False)
    threshold_used = Column(Float, nullable=False)
    decision = Column(String(20), nullable=False)  # "ACCEPT", "REJECT", "CHALLENGE", "WARN"
    ip_address = Column(String(45), nullable=True)
    user_agent = Column(String(500), nullable=True)
    # Feature summary for analysis
    feature_summary = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    user = relationship("User", back_populates="auth_logs")


class SessionState(Base):
    """Active session state for continuous authentication."""
    __tablename__ = "session_states"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    session_token = Column(String(128), unique=True, nullable=False)
    # Sliding window of recent scores
    recent_scores = Column(Text, default="[]")  # JSON array of floats
    # CUSUM state
    cusum_value = Column(Float, default=0.0)
    # Current confidence level (decays over time)
    current_confidence = Column(Float, default=1.0)
    last_keystroke_at = Column(DateTime, nullable=True)
    # Session status
    status = Column(String(20), default="active")  # "active", "warned", "challenged", "locked"
    challenge_count = Column(Integer, default=0)
    keystroke_buffer_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc),
                       onupdate=lambda: datetime.now(timezone.utc))

    user = relationship("User", back_populates="sessions")
