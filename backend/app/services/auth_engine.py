"""
Authentication Engine — Decision making for keystroke verification.

Implements:
- Dynamic per-user thresholds computed from enrollment distribution
- FAR/FRR balancing with configurable operating points
- Confidence scoring with model agreement analysis
"""

import numpy as np
from typing import Dict, Optional, Tuple
from app.config import settings

import logging

logger = logging.getLogger(__name__)


class AuthenticationEngine:
    """
    Robust verification decision system.
    
    Design:
    The engine takes ensemble scores and makes accept/reject decisions
    using per-user dynamic thresholds. The threshold is computed from
    the distribution of genuine scores during training, allowing each
    user to have a natural operating point based on their typing
    consistency.
    
    Threshold = μ(genuine_scores) - k × σ(genuine_scores)
    where k is tuned to achieve desired FAR.
    
    Default k=2.0 gives ~97.7% coverage of genuine users (assuming normal distribution).
    """

    # Operating point presets
    SECURITY_LEVELS = {
        "low": {"k": 3.0, "min_threshold": 0.3},      # Favors usability (low FRR)
        "medium": {"k": 2.0, "min_threshold": 0.45},   # Balanced
        "high": {"k": 1.5, "min_threshold": 0.6},      # Favors security (low FAR)
        "critical": {"k": 1.0, "min_threshold": 0.7},   # Maximum security
    }

    def __init__(self, security_level: str = "medium"):
        config = self.SECURITY_LEVELS.get(security_level, self.SECURITY_LEVELS["medium"])
        self.k = config["k"]
        self.min_threshold = config["min_threshold"]

    def compute_dynamic_threshold(
        self, genuine_scores: np.ndarray, eer_threshold: float = None
    ) -> float:
        """
        Compute per-user authentication threshold.
        
        Uses the distribution of genuine user scores to set a threshold
        that minimizes FRR while maintaining acceptable FAR.
        
        Args:
            genuine_scores: Array of scores from genuine enrollment samples
            eer_threshold: Optional EER-based threshold from training
            
        Returns:
            Threshold value (0-1)
        """
        if len(genuine_scores) < 2:
            return eer_threshold or 0.5

        mean_score = float(np.mean(genuine_scores))
        std_score = float(np.std(genuine_scores))

        # Dynamic threshold: mean - k * std
        threshold = mean_score - self.k * std_score

        # If EER threshold is available, blend it (weighted average)
        if eer_threshold is not None:
            threshold = 0.6 * threshold + 0.4 * eer_threshold

        # Enforce minimum threshold for security
        threshold = max(threshold, self.min_threshold)
        # Cap at reasonable maximum
        threshold = min(threshold, 0.95)

        logger.info(
            f"Dynamic threshold: {threshold:.3f} "
            f"(μ={mean_score:.3f}, σ={std_score:.3f}, k={self.k})"
        )

        return threshold

    def make_decision(
        self,
        ensemble_score: float,
        model_scores: Dict[str, float],
        threshold: float,
    ) -> Dict:
        """
        Make authentication decision with detailed reasoning.
        
        Args:
            ensemble_score: Weighted ensemble confidence score
            model_scores: Individual model scores for agreement analysis
            threshold: User-specific threshold
            
        Returns:
            {
                "decision": "ACCEPT" | "REJECT" | "CHALLENGE",
                "confidence": float,
                "threshold": float,
                "reasoning": str,
                "model_agreement": float,
            }
        """
        # Check model agreement (important for confidence)
        scores = list(model_scores.values())
        model_agreement = 1.0 - float(np.std(scores)) if len(scores) > 1 else 1.0

        # Adjust confidence based on model agreement
        adjusted_confidence = ensemble_score * (0.7 + 0.3 * model_agreement)

        # Decision logic
        if adjusted_confidence >= threshold:
            decision = "ACCEPT"
            reasoning = (
                f"Score {adjusted_confidence:.3f} ≥ threshold {threshold:.3f}. "
                f"Model agreement: {model_agreement:.2f}"
            )
        elif adjusted_confidence >= threshold * 0.85:
            # Within 15% of threshold — challenge for additional verification
            decision = "CHALLENGE"
            reasoning = (
                f"Score {adjusted_confidence:.3f} is close to threshold {threshold:.3f} "
                f"(within 15%). Requesting additional verification."
            )
        else:
            decision = "REJECT"
            reasoning = (
                f"Score {adjusted_confidence:.3f} < threshold {threshold:.3f}. "
                f"Model agreement: {model_agreement:.2f}"
            )

        # Low model agreement reduces confidence regardless of score
        if model_agreement < 0.5 and decision == "ACCEPT":
            decision = "CHALLENGE"
            reasoning += " Low model agreement triggers challenge."

        return {
            "decision": decision,
            "confidence": float(np.clip(adjusted_confidence, 0.0, 1.0)),
            "threshold": threshold,
            "reasoning": reasoning,
            "model_agreement": model_agreement,
        }

    @staticmethod
    def compute_far_frr_at_threshold(
        genuine_scores: np.ndarray,
        impostor_scores: np.ndarray,
        threshold: float,
    ) -> Dict:
        """
        Compute FAR and FRR at a specific threshold.
        
        Trade-off explanation:
        - Lowering threshold → fewer legitimate users rejected (lower FRR)
          but more impostors accepted (higher FAR) → better usability, worse security
        - Raising threshold → fewer impostors accepted (lower FAR)
          but more legitimate users rejected (higher FRR) → better security, worse usability
        """
        # FAR = proportion of impostor scores above threshold
        false_accepts = np.sum(impostor_scores >= threshold)
        far = float(false_accepts / max(len(impostor_scores), 1))

        # FRR = proportion of genuine scores below threshold
        false_rejects = np.sum(genuine_scores < threshold)
        frr = float(false_rejects / max(len(genuine_scores), 1))

        return {"far": far, "frr": frr, "threshold": threshold}
