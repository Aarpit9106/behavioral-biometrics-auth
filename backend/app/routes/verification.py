"""
Verification routes — /verify and /continuous-verify.
"""

import json
import numpy as np
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.database_models import User, AuthLog, SessionState
from app.models.schemas import (
    KeystrokeSubmission, VerificationResponse, ContinuousAuthResponse
)
from app.services.feature_engineering import FeatureEngineer
from app.services.ml_pipeline import KeystrokeMLPipeline
from app.services.auth_engine import AuthenticationEngine
from app.services.continuous_auth import ContinuousAuthService
from app.services.adaptive_learning import AdaptiveLearningService
from app.services.security import get_current_user, replay_protection, generate_session_token
from app.utils.crypto import crypto_service
from app.utils.validators import validate_keystroke_events
from app.config import settings

import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/verification", tags=["Verification"])

feature_engineer = FeatureEngineer()
auth_engine = AuthenticationEngine()
continuous_auth_service = ContinuousAuthService()
adaptive_learning = AdaptiveLearningService()


@router.post("/verify", response_model=VerificationResponse)
async def verify(
    submission: KeystrokeSubmission,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Verify a user's identity via keystroke dynamics.
    
    Process:
    1. Validate input and check for replay attacks
    2. Extract features from keystroke events
    3. Load user's trained ML model
    4. Get ensemble prediction score
    5. Apply dynamic threshold for accept/reject decision
    6. Log authentication attempt
    7. Optionally trigger adaptive learning update
    """
    # Check user is trained
    if not current_user.is_trained:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Model not trained. Complete enrollment and training first.",
        )

    # Replay protection
    if not replay_protection.validate(submission.nonce, submission.client_timestamp):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Replay attack detected",
        )

    # Validate events
    events_dicts = [e.model_dump() for e in submission.events]
    is_valid, error = validate_keystroke_events(events_dicts)
    if not is_valid:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=error)

    # Extract features
    try:
        feature_vector = feature_engineer.extract_features(events_dicts)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    # Load trained pipeline
    try:
        pipeline = KeystrokeMLPipeline.load(settings.MODEL_STORAGE_PATH, current_user.id)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No trained model found for this user",
        )

    # Get prediction
    prediction = pipeline.predict(feature_vector.features)
    score = prediction["score"]
    model_scores = prediction["model_scores"]

    # Make decision
    decision_result = auth_engine.make_decision(
        ensemble_score=score,
        model_scores=model_scores,
        threshold=current_user.auth_threshold,
    )

    # Generate session token on accept
    session_token = None
    if decision_result["decision"] == "ACCEPT":
        session_token = generate_session_token()

        # Create session state for continuous auth
        session = SessionState(
            user_id=current_user.id,
            session_token=session_token,
            current_confidence=decision_result["confidence"],
            last_keystroke_at=datetime.now(timezone.utc),
        )
        db.add(session)

        # Adaptive learning: update profile if high confidence
        should_update, reason = adaptive_learning.should_update(
            confidence_score=decision_result["confidence"],
            threshold=current_user.auth_threshold,
            session_update_count=0,
        )

        if should_update and current_user.feature_centroid:
            current_centroid = np.array(json.loads(current_user.feature_centroid))
            golden = np.array(json.loads(current_user.golden_baseline))[0] if current_user.golden_baseline else None

            is_valid_update, validation_reason, _ = adaptive_learning.validate_update(
                feature_vector.features, current_centroid, golden
            )

            if is_valid_update:
                new_centroid = adaptive_learning.compute_updated_centroid(
                    current_centroid, feature_vector.features, current_user.enrollment_count
                )
                current_user.feature_centroid = json.dumps(new_centroid.tolist())

                # Store new sample for future retraining
                encrypted = crypto_service.encrypt(feature_vector.features.tolist())
                from app.models.database_models import KeystrokeSample
                new_sample = KeystrokeSample(
                    user_id=current_user.id,
                    encrypted_features=encrypted,
                    phrase_type=submission.phrase_type,
                    sample_quality_score=feature_vector.quality_score,
                    keystroke_count=feature_vector.keystroke_count,
                )
                db.add(new_sample)
                current_user.enrollment_count += 1

    # Log authentication attempt
    auth_log = AuthLog(
        user_id=current_user.id,
        auth_type="verification",
        confidence_score=decision_result["confidence"],
        threshold_used=current_user.auth_threshold,
        decision=decision_result["decision"],
        feature_summary=json.dumps(feature_vector.raw_stats),
    )
    db.add(auth_log)
    db.commit()

    logger.info(
        f"Verification for user {current_user.id}: "
        f"decision={decision_result['decision']}, "
        f"confidence={decision_result['confidence']:.3f}"
    )

    return VerificationResponse(
        decision=decision_result["decision"],
        confidence=decision_result["confidence"],
        threshold=current_user.auth_threshold,
        session_token=session_token,
        model_scores=model_scores,
    )


@router.post("/continuous-verify", response_model=ContinuousAuthResponse)
async def continuous_verify(
    submission: KeystrokeSubmission,
    session_token: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Continuous authentication check during an active session.
    
    Called periodically with recent keystrokes from free typing.
    Updates session confidence and detects identity drift.
    """
    # Find active session
    session = db.query(SessionState).filter(
        SessionState.session_token == session_token,
        SessionState.user_id == current_user.id,
        SessionState.status != "locked",
    ).first()

    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active session found",
        )

    # Extract features from free typing
    events_dicts = [e.model_dump() for e in submission.events]
    is_valid, error = validate_keystroke_events(events_dicts)
    if not is_valid:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=error)

    try:
        feature_vector = feature_engineer.extract_features(events_dicts)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    # Get prediction
    try:
        pipeline = KeystrokeMLPipeline.load(settings.MODEL_STORAGE_PATH, current_user.id)
    except FileNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No model found")

    prediction = pipeline.predict(feature_vector.features)
    new_score = prediction["score"]

    # Process through continuous auth service
    recent_scores = json.loads(session.recent_scores) if session.recent_scores else []

    snapshot = continuous_auth_service.process_score(
        new_score=new_score,
        recent_scores=recent_scores,
        cusum_value=session.cusum_value,
        current_confidence=session.current_confidence,
        current_status=session.status,
        challenge_count=session.challenge_count,
        last_keystroke_time=session.last_keystroke_at,
    )

    # Update session state
    session.recent_scores = json.dumps(snapshot.recent_scores)
    session.cusum_value = snapshot.cusum_value
    session.current_confidence = snapshot.confidence
    session.status = snapshot.status
    session.last_keystroke_at = datetime.now(timezone.utc)
    session.keystroke_buffer_count += len(submission.events)

    if snapshot.status == "challenged":
        session.challenge_count += 1

    # Log
    auth_log = AuthLog(
        user_id=current_user.id,
        auth_type="continuous",
        confidence_score=snapshot.confidence,
        threshold_used=current_user.auth_threshold,
        decision=snapshot.status.upper(),
    )
    db.add(auth_log)
    db.commit()

    return ContinuousAuthResponse(
        status=snapshot.status,
        confidence=snapshot.confidence,
        cusum_value=snapshot.cusum_value,
        drift_detected=snapshot.drift_detected,
        message=snapshot.recommendation,
    )
