"""
Enrollment routes — collect keystroke samples and manage enrollment status.
"""

import json
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.database_models import User, KeystrokeSample
from app.models.schemas import KeystrokeSubmission, EnrollmentResponse
from app.services.feature_engineering import FeatureEngineer
from app.services.security import get_current_user, replay_protection
from app.utils.crypto import crypto_service, template_protection
from app.utils.validators import validate_keystroke_events, validate_phrase_match
from app.config import settings

import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/enrollment", tags=["Enrollment"])

feature_engineer = FeatureEngineer()


@router.post("/collect", response_model=EnrollmentResponse)
async def collect_sample(
    submission: KeystrokeSubmission,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Collect a keystroke sample for enrollment.
    
    The user types the enrollment phrase, and we:
    1. Validate the submission (replay protection, input validation)
    2. Extract features from the keystroke events
    3. Encrypt and store the feature vector
    4. Generate a biometric template hash
    """
    # Replay protection
    if not replay_protection.validate(submission.nonce, submission.client_timestamp):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Replay attack detected or timestamp too old",
        )

    # Validate keystroke events
    events_dicts = [e.model_dump() for e in submission.events]
    is_valid, error = validate_keystroke_events(events_dicts)
    if not is_valid:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=error)

    # Validate phrase match (for fixed phrase enrollment)
    if submission.phrase_type == "fixed":
        if not validate_phrase_match(events_dicts, settings.TYPING_PHRASE):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Typed text does not match the enrollment phrase",
            )

    # Check enrollment limit
    if current_user.enrollment_count >= settings.MAX_ENROLLMENT_SAMPLES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Maximum enrollment samples ({settings.MAX_ENROLLMENT_SAMPLES}) reached",
        )

    # Extract features
    try:
        feature_vector = feature_engineer.extract_features(events_dicts)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    # Encrypt features for storage
    encrypted = crypto_service.encrypt(feature_vector.features.tolist())

    # Generate biometric template hash
    template_hash = template_protection.generate_template_hash(
        feature_vector.features.tolist(),
        f"user_{current_user.id}_{current_user.username}",
    )

    # Store sample
    is_baseline = current_user.enrollment_count < settings.MIN_ENROLLMENT_SAMPLES
    sample = KeystrokeSample(
        user_id=current_user.id,
        encrypted_features=encrypted,
        feature_hash=template_hash,
        phrase_type=submission.phrase_type,
        sample_quality_score=feature_vector.quality_score,
        is_baseline=is_baseline,
        keystroke_count=feature_vector.keystroke_count,
    )
    db.add(sample)

    # Update enrollment count
    current_user.enrollment_count += 1
    is_ready = current_user.enrollment_count >= settings.MIN_ENROLLMENT_SAMPLES

    if is_ready and not current_user.is_enrolled:
        current_user.is_enrolled = True

    db.commit()

    logger.info(
        f"Enrollment sample collected for user {current_user.id}: "
        f"quality={feature_vector.quality_score:.2f}, "
        f"count={current_user.enrollment_count}/{settings.MIN_ENROLLMENT_SAMPLES}"
    )

    return EnrollmentResponse(
        success=True,
        message=f"Sample {current_user.enrollment_count} collected successfully",
        samples_collected=current_user.enrollment_count,
        samples_required=settings.MIN_ENROLLMENT_SAMPLES,
        is_ready_to_train=is_ready,
        quality_score=feature_vector.quality_score,
    )


@router.get("/status", response_model=EnrollmentResponse)
async def get_enrollment_status(
    current_user: User = Depends(get_current_user),
):
    """Get current enrollment status for the user."""
    return EnrollmentResponse(
        success=True,
        message="Enrollment status retrieved",
        samples_collected=current_user.enrollment_count,
        samples_required=settings.MIN_ENROLLMENT_SAMPLES,
        is_ready_to_train=current_user.enrollment_count >= settings.MIN_ENROLLMENT_SAMPLES,
    )


@router.delete("/reset")
async def reset_enrollment(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Reset enrollment data for a user (deletes all samples)."""
    db.query(KeystrokeSample).filter(
        KeystrokeSample.user_id == current_user.id
    ).delete()

    current_user.enrollment_count = 0
    current_user.is_enrolled = False
    current_user.is_trained = False
    current_user.feature_centroid = None
    current_user.golden_baseline = None

    db.commit()

    logger.info(f"Enrollment reset for user {current_user.id}")

    return {"message": "Enrollment data reset successfully"}
