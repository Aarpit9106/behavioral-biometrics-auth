"""
Admin and metrics routes — /metrics, /drift-status, admin dashboard.
"""

import json
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.database import get_db
from app.models.database_models import User, AuthLog, TrainedModel, SessionState
from app.models.schemas import MetricsResponse, DriftStatusResponse
from app.services.security import get_current_user
from app.services.continuous_auth import ContinuousAuthService

import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["Admin & Metrics"])

continuous_auth_service = ContinuousAuthService()


@router.get("/metrics", response_model=MetricsResponse)
async def get_user_metrics(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Get comprehensive metrics for the current user.
    
    Returns accuracy, FAR, FRR, EER, ROC data, confusion matrix,
    feature importance, and authentication history.
    """
    # Get trained model metrics
    model = db.query(TrainedModel).filter(
        TrainedModel.user_id == current_user.id,
        TrainedModel.model_type == "ensemble"
    ).first()

    # Get auth log stats
    total = db.query(func.count(AuthLog.id)).filter(
        AuthLog.user_id == current_user.id
    ).scalar() or 0

    accepted = db.query(func.count(AuthLog.id)).filter(
        AuthLog.user_id == current_user.id,
        AuthLog.decision == "ACCEPT"
    ).scalar() or 0

    rejected = db.query(func.count(AuthLog.id)).filter(
        AuthLog.user_id == current_user.id,
        AuthLog.decision.in_(["REJECT", "LOCK"])
    ).scalar() or 0

    # Get recent auth history
    recent_logs = db.query(AuthLog).filter(
        AuthLog.user_id == current_user.id
    ).order_by(AuthLog.created_at.desc()).limit(50).all()

    auth_history = [
        {
            "id": log.id,
            "type": log.auth_type,
            "confidence": log.confidence_score,
            "threshold": log.threshold_used,
            "decision": log.decision,
            "timestamp": log.created_at.isoformat() if log.created_at else None,
        }
        for log in recent_logs
    ]

    # Parse model metrics
    roc_data = None
    confusion_matrix = None
    feature_importance = None

    if model:
        if model.feature_importance:
            try:
                feature_importance = json.loads(model.feature_importance)
            except (json.JSONDecodeError, TypeError):
                pass

    return MetricsResponse(
        user_id=current_user.id,
        accuracy=model.accuracy if model else None,
        far=model.far if model else None,
        frr=model.frr if model else None,
        eer=model.eer if model else None,
        total_auth_attempts=total,
        successful_auths=accepted,
        failed_auths=rejected,
        roc_data=roc_data,
        confusion_matrix=confusion_matrix,
        feature_importance=feature_importance,
        auth_history=auth_history,
    )


@router.get("/drift-status", response_model=DriftStatusResponse)
async def get_drift_status(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Get current drift detection status for the user's active session.
    """
    session = db.query(SessionState).filter(
        SessionState.user_id == current_user.id,
        SessionState.status != "locked",
    ).order_by(SessionState.created_at.desc()).first()

    if not session:
        return DriftStatusResponse(
            user_id=current_user.id,
            current_confidence=0.0,
            cusum_value=0.0,
            status="no_session",
            drift_detected=False,
            recent_scores=[],
            recommendation="No active session. Please verify to start a session.",
        )

    recent_scores = json.loads(session.recent_scores) if session.recent_scores else []
    drift_detected = session.cusum_value > 5.0

    health = continuous_auth_service.get_session_health(recent_scores)

    return DriftStatusResponse(
        user_id=current_user.id,
        session_id=session.id,
        current_confidence=session.current_confidence,
        cusum_value=session.cusum_value,
        status=session.status,
        drift_detected=drift_detected,
        recent_scores=recent_scores[-20:],  # Last 20 scores
        recommendation=health.get("trend", "unknown"),
    )


@router.get("/system-stats")
async def get_system_stats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Admin endpoint: system-wide statistics."""
    total_users = db.query(func.count(User.id)).scalar() or 0
    enrolled_users = db.query(func.count(User.id)).filter(User.is_enrolled == True).scalar() or 0
    trained_users = db.query(func.count(User.id)).filter(User.is_trained == True).scalar() or 0
    total_auths = db.query(func.count(AuthLog.id)).scalar() or 0
    active_sessions = db.query(func.count(SessionState.id)).filter(
        SessionState.status == "active"
    ).scalar() or 0

    avg_accuracy = db.query(func.avg(TrainedModel.accuracy)).filter(
        TrainedModel.model_type == "ensemble"
    ).scalar()

    avg_eer = db.query(func.avg(TrainedModel.eer)).filter(
        TrainedModel.model_type == "ensemble"
    ).scalar()

    return {
        "total_users": total_users,
        "enrolled_users": enrolled_users,
        "trained_users": trained_users,
        "total_auth_attempts": total_auths,
        "active_sessions": active_sessions,
        "avg_model_accuracy": float(avg_accuracy) if avg_accuracy else None,
        "avg_eer": float(avg_eer) if avg_eer else None,
    }
