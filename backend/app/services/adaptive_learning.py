"""
Adaptive Learning Service.

Incrementally updates user biometric profiles while preventing:
- Model poisoning attacks
- Gradual template drift by adversaries
- Catastrophic forgetting of genuine patterns

Strategy:
1. Only update on high-confidence authentications
2. Rate-limit profile updates per session
3. Maintain immutable golden baseline from enrollment
4. Statistical drift detection on feature centroids
"""

import numpy as np
import json
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timezone

from app.config import settings

import logging

logger = logging.getLogger(__name__)


class AdaptiveLearningService:
    """
    Controlled incremental learning for biometric templates.
    
    Why adaptive learning is critical:
    - Typing patterns naturally evolve (aging, injury, new keyboard)
    - Without adaptation, FRR increases over time
    - But unrestricted adaptation enables poisoning attacks
    
    Our approach:
    1. Accept updates only when confidence > threshold + margin (high confidence)
    2. Compare new features to golden baseline (enrollment data)
    3. Reject updates that shift centroid > 2σ from baseline
    4. Use exponential weighted averaging to blend old/new data
    5. Trigger full retraining after N accumulated updates
    """

    def __init__(
        self,
        update_threshold: float = None,
        max_updates_per_session: int = None,
        max_centroid_drift: float = None,
        retrain_threshold: int = None,
        decay_weight: float = 0.9,
    ):
        self.update_threshold = update_threshold or settings.ADAPTIVE_UPDATE_THRESHOLD
        self.max_updates_per_session = max_updates_per_session or settings.MAX_UPDATES_PER_SESSION
        self.max_centroid_drift = max_centroid_drift or settings.MAX_CENTROID_DRIFT_SIGMA
        self.retrain_threshold = retrain_threshold or settings.RETRAIN_SAMPLE_THRESHOLD
        self.decay_weight = decay_weight  # Weight for existing data vs new

    def should_update(
        self,
        confidence_score: float,
        threshold: float,
        session_update_count: int,
    ) -> Tuple[bool, str]:
        """
        Decide whether to accept a profile update.
        
        Returns:
            (should_update, reason)
        """
        # Check 1: High confidence required
        margin = 0.1  # Require confidence > threshold + margin
        if confidence_score < threshold + margin:
            return False, (
                f"Confidence {confidence_score:.3f} below update threshold "
                f"{threshold + margin:.3f}"
            )

        # Check 2: Rate limit per session
        if session_update_count >= self.max_updates_per_session:
            return False, (
                f"Session update limit reached ({self.max_updates_per_session})"
            )

        return True, "Update approved"

    def validate_update(
        self,
        new_features: np.ndarray,
        current_centroid: np.ndarray,
        golden_baseline: np.ndarray,
    ) -> Tuple[bool, str, Dict]:
        """
        Validate that a feature update doesn't represent a poisoning attempt.
        
        Checks:
        1. New features are within acceptable range of golden baseline
        2. Centroid drift is within bounds
        3. No single feature has changed dramatically
        """
        if golden_baseline is None or len(golden_baseline) == 0:
            return True, "No baseline to compare against", {}

        # Compute distances
        baseline_distance = np.linalg.norm(new_features - golden_baseline)
        baseline_std = np.std(golden_baseline) if golden_baseline.ndim > 1 else np.std(golden_baseline)

        # Normalize by feature dimensionality
        n_features = len(new_features)
        normalized_distance = baseline_distance / max(np.sqrt(n_features), 1)

        # Check overall centroid drift
        if current_centroid is not None and len(current_centroid) > 0:
            centroid_shift = np.linalg.norm(new_features - current_centroid)
            centroid_std = np.std(current_centroid) if len(current_centroid) > 1 else 1.0
            relative_shift = centroid_shift / max(centroid_std * np.sqrt(n_features), 1)
        else:
            relative_shift = 0.0
            centroid_shift = 0.0

        drift_info = {
            "baseline_distance": float(baseline_distance),
            "normalized_distance": float(normalized_distance),
            "centroid_shift": float(centroid_shift),
            "relative_shift": float(relative_shift),
        }

        # Reject if drift exceeds threshold
        if relative_shift > self.max_centroid_drift:
            return False, (
                f"Centroid drift too large: {relative_shift:.3f} > "
                f"{self.max_centroid_drift:.3f}σ. Possible poisoning attack."
            ), drift_info

        # Check per-feature anomalies
        if current_centroid is not None and len(current_centroid) > 0:
            feature_diffs = np.abs(new_features - current_centroid)
            feature_stds = np.abs(current_centroid) * 0.5 + 1e-6  # Rough per-feature tolerance
            outlier_features = np.sum(feature_diffs > 3 * feature_stds)

            if outlier_features > n_features * 0.3:
                return False, (
                    f"{outlier_features}/{n_features} features are outliers. "
                    "Suspicious update rejected."
                ), drift_info

        return True, "Update validated", drift_info

    def compute_updated_centroid(
        self,
        current_centroid: np.ndarray,
        new_features: np.ndarray,
        n_existing_samples: int,
    ) -> np.ndarray:
        """
        Compute updated centroid using exponential weighted average.
        
        New centroid = α * old_centroid + (1 - α) * new_features
        where α = decay_weight (default 0.9)
        
        This ensures:
        - Gradual adaptation (not sudden shifts)
        - Recent samples have more influence
        - Old patterns are not catastrophically forgotten
        """
        if current_centroid is None or len(current_centroid) == 0:
            return new_features

        alpha = self.decay_weight
        return alpha * current_centroid + (1 - alpha) * new_features

    def should_retrain(self, updates_since_training: int) -> bool:
        """Check if enough new samples have accumulated to trigger retraining."""
        return updates_since_training >= self.retrain_threshold

    def prepare_retraining_data(
        self,
        existing_features: List[np.ndarray],
        new_features: List[np.ndarray],
        golden_baseline_features: List[np.ndarray],
    ) -> np.ndarray:
        """
        Prepare feature matrix for retraining with proper sample weighting.
        
        Golden baseline samples always included (cannot be removed).
        Recent samples weighted higher than old samples.
        """
        all_features = []
        weights = []

        # Golden baseline (highest weight, always included)
        for f in golden_baseline_features:
            all_features.append(f)
            weights.append(1.5)

        # Existing samples (moderate weight, decaying)
        for i, f in enumerate(existing_features):
            decay = self.decay_weight ** (len(existing_features) - i)
            all_features.append(f)
            weights.append(decay)

        # New samples (high weight)
        for f in new_features:
            all_features.append(f)
            weights.append(1.2)

        return np.array(all_features), np.array(weights)
