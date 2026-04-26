"""
Training routes — trigger model training for enrolled users.
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.database_models import User
from app.models.schemas import TrainingResponse
from app.services.security import get_current_user
from app.pipelines.training_pipeline import TrainingPipeline
from app.config import settings

import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/training", tags=["Training"])


@router.post("/train", response_model=TrainingResponse)
async def train_model(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Train the ML model for the current user.
    
    Prerequisites:
    - User must have at least MIN_ENROLLMENT_SAMPLES collected
    
    This endpoint:
    1. Loads encrypted enrollment samples
    2. Generates impostor/attack samples
    3. Trains SVM + RF + GBM ensemble with hyperparameter tuning
    4. Computes EER, FAR, FRR, ROC curve
    5. Sets per-user dynamic threshold
    """
    if current_user.enrollment_count < settings.MIN_ENROLLMENT_SAMPLES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Need at least {settings.MIN_ENROLLMENT_SAMPLES} enrollment samples. "
                f"Currently have {current_user.enrollment_count}."
            ),
        )

    try:
        pipeline = TrainingPipeline()
        result = pipeline.train_user_model(current_user, db)

        return TrainingResponse(
            success=True,
            message="Model trained successfully",
            metrics={
                "accuracy": result["accuracy"],
                "far": result["far"],
                "frr": result["frr"],
                "eer": result["eer"],
                "auc": result["roc_data"].get("auc", 0),
                "training_samples": result["training_samples"],
                "impostor_samples": result["impostor_samples"],
                "ensemble_weights": result["ensemble_weights"],
                "roc_data": result["roc_data"],
                "confusion_matrix": result["confusion_matrix"],
            },
            feature_importance=result["feature_importance"],
            threshold=result["threshold"],
        )

    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"Training failed for user {current_user.id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Training failed: {str(e)}",
        )
