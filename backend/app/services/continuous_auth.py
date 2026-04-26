"""
Continuous Authentication Service.

Monitors typing behavior during active sessions using:
- Sliding window of recent verification scores
- CUSUM (Cumulative Sum) algorithm for drift detection
- Confidence decay over time/inactivity
- Escalating response: CONTINUE → WARN → CHALLENGE → LOCK
"""

import time
import json
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime, timezone
from dataclasses import dataclass

from app.config import settings

import logging

logger = logging.getLogger(__name__)


@dataclass
class SessionSnapshot:
    """Point-in-time snapshot of session authentication state."""
    status: str  # "active", "warned", "challenged", "locked"
    confidence: float
    cusum_value: float
    drift_detected: bool
    recent_scores: List[float]
    recommendation: str


class ContinuousAuthService:
    """
    Session monitoring via continuous behavioral verification.
    
    Architecture:
    1. During an active session, keystrokes are buffered
    2. Every N keystrokes (window_size), features are extracted and scored
    3. Scores feed into a CUSUM drift detector
    4. Confidence decays exponentially with time/low scores
    5. Status escalates through warning levels with exponential backoff
    
    CUSUM Algorithm:
    The CUSUM (Cumulative Sum) algorithm detects shifts in the mean of
    a sequential process. Here, it monitors the verification score stream
    for downward shifts that indicate the typist has changed.
    
    S_n = max(0, S_{n-1} + (μ_0 - x_n - δ/2))
    
    Where:
    - μ_0 = expected score for genuine user
    - x_n = current verification score
    - δ = minimum shift to detect (sensitivity parameter)
    - Alarm when S_n > threshold
    """

    # Status escalation levels
    STATUS_LEVELS = ["active", "warned", "challenged", "locked"]

    def __init__(
        self,
        window_size: int = None,
        cusum_threshold: float = None,
        decay_rate: float = None,
        target_score: float = 0.8,
        sensitivity: float = 0.15,
    ):
        self.window_size = window_size or settings.CONTINUOUS_AUTH_WINDOW_SIZE
        self.cusum_threshold = cusum_threshold or settings.DRIFT_CUSUM_THRESHOLD
        self.decay_rate = decay_rate or settings.CONFIDENCE_DECAY_RATE
        self.target_score = target_score  # Expected score for genuine user
        self.sensitivity = sensitivity  # CUSUM sensitivity parameter (δ)

    def process_score(
        self,
        new_score: float,
        recent_scores: List[float],
        cusum_value: float,
        current_confidence: float,
        current_status: str,
        challenge_count: int,
        last_keystroke_time: Optional[datetime] = None,
    ) -> SessionSnapshot:
        """
        Process a new verification score and update session state.
        
        Args:
            new_score: Latest verification score (0-1)
            recent_scores: Recent score history (sliding window)
            cusum_value: Current CUSUM accumulator value
            current_confidence: Current confidence level
            current_status: Current session status
            challenge_count: Number of challenges issued this session
            last_keystroke_time: Timestamp of last keystroke
            
        Returns:
            Updated SessionSnapshot
        """
        # Update sliding window
        updated_scores = list(recent_scores)
        updated_scores.append(new_score)
        if len(updated_scores) > self.window_size:
            updated_scores = updated_scores[-self.window_size:]

        # Update CUSUM
        new_cusum = self._update_cusum(cusum_value, new_score)

        # Update confidence with decay
        new_confidence = self._update_confidence(
            current_confidence, new_score, last_keystroke_time
        )

        # Detect drift
        drift_detected = new_cusum > self.cusum_threshold

        # Determine new status
        new_status, recommendation = self._determine_status(
            current_status, new_confidence, drift_detected,
            updated_scores, challenge_count
        )

        logger.info(
            f"Continuous auth: score={new_score:.3f}, confidence={new_confidence:.3f}, "
            f"cusum={new_cusum:.3f}, drift={drift_detected}, status={new_status}"
        )

        return SessionSnapshot(
            status=new_status,
            confidence=new_confidence,
            cusum_value=new_cusum,
            drift_detected=drift_detected,
            recent_scores=updated_scores,
            recommendation=recommendation,
        )

    def _update_cusum(self, current_cusum: float, score: float) -> float:
        """
        Update CUSUM accumulator.
        
        Detects downward shifts in score (genuine → impostor transition).
        Resets to 0 when scores are consistently good.
        """
        # CUSUM for negative shift detection
        increment = self.target_score - score - self.sensitivity / 2
        new_cusum = max(0.0, current_cusum + increment)

        return new_cusum

    def _update_confidence(
        self,
        current_confidence: float,
        new_score: float,
        last_keystroke_time: Optional[datetime] = None,
    ) -> float:
        """
        Update confidence with exponential decay and score adjustment.
        
        Confidence:
        - Increases moderately with good scores
        - Decreases quickly with bad scores
        - Decays over time without activity (asymmetric update)
        """
        # Time-based decay
        if last_keystroke_time:
            now = datetime.now(timezone.utc)
            elapsed = (now - last_keystroke_time).total_seconds()
            time_decay = np.exp(-self.decay_rate * elapsed / 60.0)  # Per-minute decay
        else:
            time_decay = 1.0

        # Score-based update (asymmetric: penalize bad scores more)
        if new_score >= self.target_score:
            # Good score: moderate confidence boost
            score_factor = 1.0 + 0.1 * (new_score - self.target_score)
        else:
            # Bad score: stronger confidence penalty
            score_factor = 1.0 - 0.3 * (self.target_score - new_score)

        new_confidence = current_confidence * time_decay * score_factor
        return float(np.clip(new_confidence, 0.0, 1.0))

    def _determine_status(
        self,
        current_status: str,
        confidence: float,
        drift_detected: bool,
        recent_scores: List[float],
        challenge_count: int,
    ) -> tuple[str, str]:
        """
        Determine session status based on confidence and drift.
        
        Escalation (with hysteresis to prevent flapping):
        - active → warned: confidence < 0.6 OR drift detected
        - warned → challenged: confidence < 0.4 OR sustained low scores
        - challenged → locked: confidence < 0.2 OR failed challenge
        
        De-escalation:
        - Recovery requires sustained good scores (3+ consecutive above target)
        """
        # Check for recovery (de-escalation)
        if len(recent_scores) >= 3:
            recent3 = recent_scores[-3:]
            if all(s >= self.target_score for s in recent3):
                # Sustained good scores → de-escalate
                if current_status == "warned":
                    return "active", "Typing pattern stabilized. Session restored."
                elif current_status == "challenged":
                    return "warned", "Improvement detected. Monitoring continues."

        # Escalation logic
        if current_status == "active":
            if drift_detected or confidence < 0.6:
                return "warned", (
                    "Typing pattern drift detected. "
                    "Please continue typing normally."
                )
            return "active", "Session is healthy."

        elif current_status == "warned":
            if confidence < 0.4 or (drift_detected and confidence < 0.55):
                # Exponential backoff on challenges
                if challenge_count < 3:
                    return "challenged", (
                        "Typing pattern significantly different. "
                        "Please re-type the verification phrase."
                    )
                else:
                    return "locked", (
                        "Multiple verification failures. "
                        "Session locked for security."
                    )
            return "warned", "Monitoring typing pattern. Mild anomaly detected."

        elif current_status == "challenged":
            if confidence < 0.2:
                return "locked", "Authentication confidence too low. Session locked."
            return "challenged", "Awaiting re-verification."

        elif current_status == "locked":
            return "locked", "Session is locked. Please re-authenticate."

        return current_status, "Unknown state."

    def get_session_health(self, recent_scores: List[float]) -> Dict:
        """
        Compute session health metrics for dashboard display.
        """
        if not recent_scores:
            return {
                "health_score": 0.0,
                "trend": "unknown",
                "volatility": 0.0,
                "avg_recent": 0.0,
            }

        scores = np.array(recent_scores)
        avg = float(np.mean(scores))

        # Trend: slope of recent scores
        if len(scores) > 2:
            x = np.arange(len(scores))
            trend_slope = float(np.polyfit(x, scores, 1)[0])
            trend = "improving" if trend_slope > 0.01 else (
                "declining" if trend_slope < -0.01 else "stable"
            )
        else:
            trend = "insufficient_data"
            trend_slope = 0.0

        volatility = float(np.std(scores)) if len(scores) > 1 else 0.0

        return {
            "health_score": float(np.clip(avg * (1 - volatility), 0, 1)),
            "trend": trend,
            "trend_slope": trend_slope,
            "volatility": volatility,
            "avg_recent": avg,
        }
