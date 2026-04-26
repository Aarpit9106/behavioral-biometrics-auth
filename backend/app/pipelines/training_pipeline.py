"""
Training Pipeline Orchestrator.

Coordinates the end-to-end training flow:
1. Retrieve enrollment samples from database
2. Decrypt and extract features
3. Generate impostor/attack samples
4. Train ensemble ML pipeline
5. Compute and store metrics
6. Set per-user dynamic threshold
"""

import numpy as np
import json
from typing import Optional

from sqlalchemy.orm import Session

from app.config import settings
from app.models.database_models import User, KeystrokeSample, TrainedModel
from app.services.feature_engineering import FeatureEngineer
from app.services.ml_pipeline import KeystrokeMLPipeline
from app.services.auth_engine import AuthenticationEngine
from app.utils.crypto import crypto_service
from app.utils.dataset_generator import SyntheticDataGenerator, TYPIST_PROFILES

import logging

logger = logging.getLogger(__name__)


class TrainingPipeline:
    """
    Orchestrates the complete training workflow.
    
    This pipeline bridges the gap between raw encrypted samples stored in
    the database and a trained, ready-to-deploy ML model for the user.
    """

    def __init__(self):
        self.feature_engineer = FeatureEngineer()
        self.auth_engine = AuthenticationEngine()
        self.data_generator = SyntheticDataGenerator(seed=42)

    def train_user_model(
        self, user: User, db: Session
    ) -> dict:
        """
        Train a complete model for a specific user.
        
        Steps:
        1. Load and decrypt enrollment samples
        2. Extract feature vectors
        3. Generate impostor + attack samples
        4. Train ensemble pipeline
        5. Compute dynamic threshold
        6. Store model and metrics
        """
        logger.info(f"Starting training pipeline for user {user.id} ({user.username})")

        # Step 1: Load genuine samples
        samples = db.query(KeystrokeSample).filter(
            KeystrokeSample.user_id == user.id
        ).all()

        if len(samples) < settings.MIN_ENROLLMENT_SAMPLES:
            raise ValueError(
                f"Insufficient samples: {len(samples)} < {settings.MIN_ENROLLMENT_SAMPLES}"
            )

        # Step 2: Decrypt and extract features
        genuine_features = []
        feature_names = None

        for sample in samples:
            try:
                decrypted = crypto_service.decrypt_to_json(sample.encrypted_features)
                features = np.array(decrypted, dtype=np.float64)
                genuine_features.append(features)

                if feature_names is None:
                    feature_names = self.feature_engineer.feature_names
            except Exception as e:
                logger.warning(f"Failed to decrypt sample {sample.id}: {e}")
                continue

        if len(genuine_features) < settings.MIN_ENROLLMENT_SAMPLES:
            raise ValueError(
                f"Only {len(genuine_features)} valid samples after decryption"
            )

        genuine_array = np.array(genuine_features)
        logger.info(f"Loaded {len(genuine_array)} genuine samples, shape: {genuine_array.shape}")

        # Step 3: Generate impostor and attack samples
        impostor_features = self._generate_impostor_features(
            genuine_array, len(genuine_array) * 3
        )
        logger.info(f"Generated {len(impostor_features)} impostor samples")

        # Step 4: Train pipeline
        pipeline = KeystrokeMLPipeline()
        training_result = pipeline.train(
            genuine_features=genuine_array,
            impostor_features=impostor_features,
            feature_names=feature_names,
        )

        # Step 5: Compute genuine scores and dynamic threshold
        genuine_scores = []
        for features in genuine_array:
            pred = pipeline.predict(features)
            genuine_scores.append(pred["score"])

        genuine_scores_arr = np.array(genuine_scores)
        threshold = self.auth_engine.compute_dynamic_threshold(
            genuine_scores_arr, training_result.threshold
        )

        # Step 6: Save pipeline and update user
        pipeline.save(settings.MODEL_STORAGE_PATH, user.id)

        # Store centroid and baseline
        centroid = np.mean(genuine_array, axis=0)
        user.feature_centroid = json.dumps(centroid.tolist())
        user.golden_baseline = json.dumps(genuine_array[:settings.MIN_ENROLLMENT_SAMPLES].tolist())
        user.auth_threshold = threshold
        user.is_trained = True

        # Store/update trained model record
        existing_model = db.query(TrainedModel).filter(
            TrainedModel.user_id == user.id,
            TrainedModel.model_type == "ensemble"
        ).first()

        if existing_model:
            existing_model.accuracy = training_result.accuracy
            existing_model.far = training_result.far
            existing_model.frr = training_result.frr
            existing_model.eer = training_result.eer
            existing_model.feature_importance = json.dumps(training_result.feature_importance)
            existing_model.training_samples = len(genuine_array)
            existing_model.version += 1
            existing_model.ensemble_weight = 1.0
        else:
            model_record = TrainedModel(
                user_id=user.id,
                model_type="ensemble",
                model_blob=b"stored_on_disk",
                accuracy=training_result.accuracy,
                far=training_result.far,
                frr=training_result.frr,
                eer=training_result.eer,
                feature_importance=json.dumps(training_result.feature_importance),
                training_samples=len(genuine_array),
                ensemble_weight=1.0,
            )
            db.add(model_record)

        db.commit()

        result = {
            "accuracy": training_result.accuracy,
            "far": training_result.far,
            "frr": training_result.frr,
            "eer": training_result.eer,
            "roc_data": training_result.roc_data,
            "confusion_matrix": training_result.confusion_matrix,
            "feature_importance": training_result.feature_importance,
            "ensemble_weights": training_result.ensemble_weights,
            "threshold": threshold,
            "training_samples": len(genuine_array),
            "impostor_samples": len(impostor_features),
        }

        logger.info(
            f"Training complete for user {user.id}: "
            f"accuracy={training_result.accuracy:.3f}, "
            f"eer={training_result.eer:.3f}, "
            f"threshold={threshold:.3f}"
        )

        return result

    def _generate_impostor_features(
        self, genuine_features: np.ndarray, n_impostor: int
    ) -> np.ndarray:
        """
        Generate impostor feature vectors for training negative class.
        
        Strategy:
        1. Gaussian perturbation of genuine features (close impostors)
        2. Random feature generation (distant impostors)
        3. Statistical attack simulation (adversarial impostors)
        """
        impostor_features = []
        n_each = max(n_impostor // 3, 1)

        # Strategy 1: Gaussian perturbation
        for _ in range(n_each):
            idx = np.random.randint(len(genuine_features))
            base = genuine_features[idx]
            noise = np.random.normal(0, 0.5, size=base.shape) * np.abs(base)
            perturbed = base + noise
            impostor_features.append(perturbed)

        # Strategy 2: Random features within plausible range
        feature_min = np.min(genuine_features, axis=0) * 0.3
        feature_max = np.max(genuine_features, axis=0) * 2.0
        for _ in range(n_each):
            random_features = np.random.uniform(feature_min, feature_max)
            impostor_features.append(random_features)

        # Strategy 3: Shifted means (simulate different typist)
        genuine_mean = np.mean(genuine_features, axis=0)
        genuine_std = np.std(genuine_features, axis=0)
        for _ in range(n_each):
            shift_direction = np.random.choice([-1, 1], size=genuine_mean.shape)
            shift_magnitude = np.random.uniform(1.5, 3.0, size=genuine_mean.shape)
            shifted = genuine_mean + shift_direction * shift_magnitude * genuine_std
            noise = np.random.normal(0, 1, size=shifted.shape) * genuine_std * 0.5
            impostor_features.append(shifted + noise)

        return np.array(impostor_features)
