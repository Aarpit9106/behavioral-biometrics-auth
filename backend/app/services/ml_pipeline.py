"""
Production ML Pipeline for Keystroke Dynamics Authentication.

Implements a robust ensemble system:
- SVM (RBF kernel) with Nu-SVM variant
- Random Forest with feature importance
- Gradient Boosting for sequential error correction

Ensemble Strategy: Weighted averaging with calibrated probabilities.
Includes hyperparameter tuning, cross-validation, and class imbalance handling.
"""

import numpy as np
import json
import os
import joblib
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, roc_curve, auc, confusion_matrix,
    classification_report, roc_auc_score
)
from scipy.stats import uniform, randint

from app.config import settings
from app.services.feature_engineering import FeatureEngineer

import logging

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """Result of model training."""
    accuracy: float
    far: float  # False Accept Rate
    frr: float  # False Reject Rate
    eer: float  # Equal Error Rate
    roc_data: Dict  # {fpr, tpr, thresholds}
    confusion_matrix: Dict
    feature_importance: Dict
    ensemble_weights: Dict
    threshold: float


class KeystrokeMLPipeline:
    """
    Production ML pipeline for keystroke dynamics.
    
    Architecture:
    1. StandardScaler normalizes features per user
    2. Three models trained independently with hyperparameter tuning
    3. Each model's probabilities calibrated via Platt scaling
    4. Weighted average produces final score
    5. Dynamic threshold determines accept/reject decision
    
    Why weighted averaging over stacking:
    - Enrollment typically has only 5-10 genuine samples
    - Stacking requires a separate hold-out set to train the meta-learner
    - Weighted averaging is robust with small datasets
    - Weights are determined by per-model CV performance, so poor models
      are automatically downweighted
    """

    # Hyperparameter search spaces
    SVM_PARAMS = {
        "C": uniform(0.1, 100),
        "gamma": ["scale", "auto"] + list(np.logspace(-4, 1, 10)),
        "kernel": ["rbf"],
    }

    RF_PARAMS = {
        "n_estimators": randint(50, 300),
        "max_depth": [None, 5, 10, 15, 20],
        "min_samples_split": randint(2, 10),
        "min_samples_leaf": randint(1, 5),
        "max_features": ["sqrt", "log2", None],
    }

    GBM_PARAMS = {
        "n_estimators": randint(50, 200),
        "max_depth": randint(3, 10),
        "learning_rate": uniform(0.01, 0.3),
        "subsample": uniform(0.6, 0.4),
        "min_samples_split": randint(2, 10),
    }

    def __init__(self):
        self.scaler = StandardScaler()
        self.svm_model = None
        self.rf_model = None
        self.gbm_model = None
        self.ensemble_weights = {"svm": 0.35, "rf": 0.35, "gbm": 0.30}
        self.feature_importance = {}
        self.is_trained = False

    def train(
        self,
        genuine_features: np.ndarray,
        impostor_features: np.ndarray,
        feature_names: List[str] = None,
        n_cv_folds: int = 3,
        n_iter_search: int = 20,
    ) -> TrainingResult:
        """
        Train the ensemble pipeline on genuine + impostor features.
        
        Args:
            genuine_features: (n_genuine, n_features) array of genuine user samples
            impostor_features: (n_impostor, n_features) array of impostor samples
            feature_names: names for feature importance reporting
            n_cv_folds: number of cross-validation folds
            n_iter_search: number of randomized search iterations
            
        Returns:
            TrainingResult with all metrics
        """
        logger.info(
            f"Training pipeline: {len(genuine_features)} genuine, "
            f"{len(impostor_features)} impostor samples"
        )

        # Prepare labels: 1 = genuine, 0 = impostor
        X = np.vstack([genuine_features, impostor_features])
        y = np.concatenate([
            np.ones(len(genuine_features)),
            np.zeros(len(impostor_features))
        ])

        # Replace NaN/Inf
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        # Fit scaler
        X_scaled = self.scaler.fit_transform(X)

        # Determine CV strategy
        n_splits = min(n_cv_folds, min(len(genuine_features), len(impostor_features)))
        n_splits = max(2, n_splits)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        # Train each model with hyperparameter tuning
        logger.info("Training SVM (RBF kernel)...")
        self.svm_model, svm_score = self._train_model(
            SVC(probability=True, class_weight="balanced"),
            self.SVM_PARAMS, X_scaled, y, cv,
            n_iter=min(n_iter_search, 15),
        )

        logger.info("Training Random Forest...")
        self.rf_model, rf_score = self._train_model(
            RandomForestClassifier(class_weight="balanced", random_state=42),
            self.RF_PARAMS, X_scaled, y, cv,
            n_iter=n_iter_search,
        )

        logger.info("Training Gradient Boosting...")
        self.gbm_model, gbm_score = self._train_model(
            GradientBoostingClassifier(random_state=42),
            self.GBM_PARAMS, X_scaled, y, cv,
            n_iter=n_iter_search,
        )

        # Calibrate probabilities via Platt scaling
        logger.info("Calibrating model probabilities...")
        self.svm_model = CalibratedClassifierCV(self.svm_model, cv=n_splits, method="sigmoid")
        self.svm_model.fit(X_scaled, y)

        self.rf_model = CalibratedClassifierCV(self.rf_model, cv=n_splits, method="sigmoid")
        self.rf_model.fit(X_scaled, y)

        self.gbm_model = CalibratedClassifierCV(self.gbm_model, cv=n_splits, method="sigmoid")
        self.gbm_model.fit(X_scaled, y)

        # Compute ensemble weights based on CV scores
        total_score = svm_score + rf_score + gbm_score
        if total_score > 0:
            self.ensemble_weights = {
                "svm": svm_score / total_score,
                "rf": rf_score / total_score,
                "gbm": gbm_score / total_score,
            }

        # Get ensemble predictions for metrics
        y_scores = self._ensemble_predict_proba(X_scaled)
        y_pred = (y_scores >= 0.5).astype(int)

        # Compute metrics
        metrics = self._compute_metrics(y, y_scores, y_pred, feature_names)

        self.is_trained = True
        logger.info(
            f"Training complete. Accuracy: {metrics.accuracy:.3f}, "
            f"EER: {metrics.eer:.3f}, Weights: {self.ensemble_weights}"
        )

        return metrics

    def predict(self, features: np.ndarray) -> Dict:
        """
        Predict on a new sample.
        
        Returns:
            {
                "score": float (0-1 confidence),
                "model_scores": {"svm": float, "rf": float, "gbm": float},
            }
        """
        if not self.is_trained:
            raise RuntimeError("Pipeline not trained. Call train() first.")

        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        if features.ndim == 1:
            features = features.reshape(1, -1)

        X_scaled = self.scaler.transform(features)

        # Get individual model scores
        svm_prob = float(self.svm_model.predict_proba(X_scaled)[0, 1])
        rf_prob = float(self.rf_model.predict_proba(X_scaled)[0, 1])
        gbm_prob = float(self.gbm_model.predict_proba(X_scaled)[0, 1])

        # Weighted ensemble score
        ensemble_score = (
            self.ensemble_weights["svm"] * svm_prob +
            self.ensemble_weights["rf"] * rf_prob +
            self.ensemble_weights["gbm"] * gbm_prob
        )

        return {
            "score": float(np.clip(ensemble_score, 0.0, 1.0)),
            "model_scores": {
                "svm": svm_prob,
                "rf": rf_prob,
                "gbm": gbm_prob,
            },
        }

    def _train_model(
        self, estimator, param_distributions, X, y, cv,
        n_iter: int = 20,
    ) -> Tuple[Any, float]:
        """Train a single model with randomized hyperparameter search."""
        try:
            search = RandomizedSearchCV(
                estimator,
                param_distributions=param_distributions,
                n_iter=n_iter,
                cv=cv,
                scoring="roc_auc",
                random_state=42,
                n_jobs=-1,
                error_score=0.0,
            )
            search.fit(X, y)
            logger.info(
                f"  Best params: {search.best_params_}, "
                f"Best score: {search.best_score_:.3f}"
            )
            return search.best_estimator_, search.best_score_
        except Exception as e:
            logger.warning(f"  Hyperparameter search failed: {e}. Using defaults.")
            estimator.fit(X, y)
            return estimator, 0.5

    def _ensemble_predict_proba(self, X_scaled: np.ndarray) -> np.ndarray:
        """Get weighted ensemble probability scores."""
        svm_probs = self.svm_model.predict_proba(X_scaled)[:, 1]
        rf_probs = self.rf_model.predict_proba(X_scaled)[:, 1]
        gbm_probs = self.gbm_model.predict_proba(X_scaled)[:, 1]

        return (
            self.ensemble_weights["svm"] * svm_probs +
            self.ensemble_weights["rf"] * rf_probs +
            self.ensemble_weights["gbm"] * gbm_probs
        )

    def _compute_metrics(
        self, y_true, y_scores, y_pred, feature_names=None,
    ) -> TrainingResult:
        """Compute comprehensive evaluation metrics."""
        accuracy = float(accuracy_score(y_true, y_pred))

        # ROC curve
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        roc_auc_val = float(auc(fpr, tpr))

        # FAR and FRR at default threshold (0.5)
        tn = int(np.sum((y_pred == 0) & (y_true == 0)))
        fp = int(np.sum((y_pred == 1) & (y_true == 0)))
        fn = int(np.sum((y_pred == 0) & (y_true == 1)))
        tp = int(np.sum((y_pred == 1) & (y_true == 1)))

        far = fp / max(fp + tn, 1)  # False Accept Rate
        frr = fn / max(fn + tp, 1)  # False Reject Rate

        # Equal Error Rate (EER) — point where FAR = FRR
        eer, eer_threshold = self._compute_eer(fpr, tpr, thresholds)

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)

        # Feature importance (from Random Forest)
        feature_imp = self._get_feature_importance(feature_names)

        return TrainingResult(
            accuracy=accuracy,
            far=far,
            frr=frr,
            eer=eer,
            roc_data={
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "thresholds": thresholds.tolist(),
                "auc": roc_auc_val,
            },
            confusion_matrix={
                "tn": int(cm[0, 0]) if cm.size >= 4 else 0,
                "fp": int(cm[0, 1]) if cm.size >= 4 else 0,
                "fn": int(cm[1, 0]) if cm.size >= 4 else 0,
                "tp": int(cm[1, 1]) if cm.size >= 4 else 0,
            },
            feature_importance=feature_imp,
            ensemble_weights=dict(self.ensemble_weights),
            threshold=float(eer_threshold),
        )

    def _compute_eer(
        self, fpr: np.ndarray, tpr: np.ndarray, thresholds: np.ndarray,
    ) -> Tuple[float, float]:
        """
        Compute Equal Error Rate (EER).
        
        EER is the point where FAR = FRR on the ROC curve.
        It's the most important single metric for biometric systems because
        it captures the inherent trade-off between security (FAR) and
        usability (FRR) in a single number.
        """
        fnr = 1 - tpr  # FRR = 1 - TPR

        # Find the point where FAR and FRR cross
        try:
            eer_index = np.nanargmin(np.abs(fpr - fnr))
            eer = float((fpr[eer_index] + fnr[eer_index]) / 2)
            eer_threshold = float(thresholds[eer_index]) if eer_index < len(thresholds) else 0.5
        except (ValueError, IndexError):
            eer = 0.5
            eer_threshold = 0.5

        return eer, eer_threshold

    def _get_feature_importance(self, feature_names: List[str] = None) -> Dict:
        """Extract feature importance from Random Forest (XAI)."""
        importance = {}

        try:
            # Try to get from the base estimator inside calibrated wrapper
            if hasattr(self.rf_model, 'estimator') and hasattr(self.rf_model.estimator, 'feature_importances_'):
                importances = self.rf_model.estimator.feature_importances_
            elif hasattr(self.rf_model, 'calibrated_classifiers_'):
                # CalibratedClassifierCV wraps the estimator
                base = self.rf_model.calibrated_classifiers_[0].estimator
                if hasattr(base, 'feature_importances_'):
                    importances = base.feature_importances_
                else:
                    return {}
            else:
                return {}

            if feature_names and len(feature_names) == len(importances):
                importance = {
                    name: float(imp)
                    for name, imp in sorted(
                        zip(feature_names, importances),
                        key=lambda x: x[1],
                        reverse=True,
                    )
                }
            else:
                importance = {
                    f"feature_{i}": float(imp)
                    for i, imp in enumerate(importances)
                }
        except Exception as e:
            logger.warning(f"Could not extract feature importance: {e}")

        return importance

    def save(self, path: str, user_id: int) -> str:
        """Serialize the pipeline to disk."""
        os.makedirs(path, exist_ok=True)
        filepath = os.path.join(path, f"pipeline_user_{user_id}.joblib")

        pipeline_data = {
            "scaler": self.scaler,
            "svm_model": self.svm_model,
            "rf_model": self.rf_model,
            "gbm_model": self.gbm_model,
            "ensemble_weights": self.ensemble_weights,
            "feature_importance": self.feature_importance,
            "is_trained": self.is_trained,
        }

        joblib.dump(pipeline_data, filepath)
        logger.info(f"Pipeline saved to {filepath}")
        return filepath

    @classmethod
    def load(cls, path: str, user_id: int) -> "KeystrokeMLPipeline":
        """Deserialize a pipeline from disk."""
        filepath = os.path.join(path, f"pipeline_user_{user_id}.joblib")

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"No trained pipeline for user {user_id}")

        data = joblib.load(filepath)
        pipeline = cls()
        pipeline.scaler = data["scaler"]
        pipeline.svm_model = data["svm_model"]
        pipeline.rf_model = data["rf_model"]
        pipeline.gbm_model = data["gbm_model"]
        pipeline.ensemble_weights = data["ensemble_weights"]
        pipeline.feature_importance = data.get("feature_importance", {})
        pipeline.is_trained = data["is_trained"]

        return pipeline
