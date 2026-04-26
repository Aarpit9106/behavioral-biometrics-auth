"""
Pydantic schemas for request/response validation.
"""

from pydantic import BaseModel, Field, EmailStr
from typing import Optional, List
from datetime import datetime


# ── Auth Schemas ─────────────────────────────────────────────────

class UserCreate(BaseModel):
    username: str = Field(..., min_length=3, max_length=100)
    email: str = Field(..., max_length=255)
    password: str = Field(..., min_length=8)


class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    is_enrolled: bool
    enrollment_count: int
    is_trained: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    user: UserResponse


class LoginRequest(BaseModel):
    username: str
    password: str


# ── Keystroke Schemas ────────────────────────────────────────────

class KeystrokeEvent(BaseModel):
    """Single keystroke event from the frontend."""
    key: str = Field(..., description="The key that was pressed")
    event_type: str = Field(..., pattern="^(keydown|keyup)$")
    timestamp: float = Field(..., description="High-resolution timestamp (ms)")


class KeystrokeSubmission(BaseModel):
    """Batch of keystroke events for processing."""
    events: List[KeystrokeEvent] = Field(..., min_length=10)
    phrase_type: str = Field(default="fixed", pattern="^(fixed|free)$")
    nonce: str = Field(..., min_length=16, max_length=64)
    client_timestamp: float = Field(..., description="Submission timestamp for replay prevention")
    hmac_signature: str = Field(..., description="HMAC of the events payload")


# ── Enrollment Schemas ───────────────────────────────────────────

class EnrollmentResponse(BaseModel):
    success: bool
    message: str
    samples_collected: int
    samples_required: int
    is_ready_to_train: bool
    quality_score: Optional[float] = None


# ── Verification Schemas ─────────────────────────────────────────

class VerificationResponse(BaseModel):
    decision: str = Field(..., description="ACCEPT, REJECT, or CHALLENGE")
    confidence: float = Field(..., ge=0.0, le=1.0)
    threshold: float
    session_token: Optional[str] = None
    model_scores: Optional[dict] = None


class ContinuousAuthResponse(BaseModel):
    status: str = Field(..., description="CONTINUE, WARN, CHALLENGE, or LOCK")
    confidence: float = Field(..., ge=0.0, le=1.0)
    cusum_value: float
    drift_detected: bool
    message: str


# ── Training Schemas ─────────────────────────────────────────────

class TrainingResponse(BaseModel):
    success: bool
    message: str
    metrics: Optional[dict] = None
    feature_importance: Optional[dict] = None
    threshold: Optional[float] = None


# ── Metrics Schemas ──────────────────────────────────────────────

class MetricsResponse(BaseModel):
    user_id: int
    accuracy: Optional[float] = None
    far: Optional[float] = None
    frr: Optional[float] = None
    eer: Optional[float] = None
    total_auth_attempts: int = 0
    successful_auths: int = 0
    failed_auths: int = 0
    roc_data: Optional[dict] = None
    confusion_matrix: Optional[dict] = None
    feature_importance: Optional[dict] = None
    auth_history: Optional[List[dict]] = None


class DriftStatusResponse(BaseModel):
    user_id: int
    session_id: Optional[int] = None
    current_confidence: float
    cusum_value: float
    status: str
    drift_detected: bool
    recent_scores: List[float]
    recommendation: str
