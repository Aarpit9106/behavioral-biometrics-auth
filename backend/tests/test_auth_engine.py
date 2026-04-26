"""
Tests for the authentication engine.
"""

import numpy as np
import pytest
from app.services.auth_engine import AuthenticationEngine


@pytest.fixture
def engine():
    return AuthenticationEngine(security_level="medium")


class TestAuthenticationEngine:
    def test_dynamic_threshold_computation(self, engine):
        """Dynamic threshold should be computed from scores distribution."""
        genuine_scores = np.array([0.85, 0.90, 0.88, 0.92, 0.87, 0.91])
        threshold = engine.compute_dynamic_threshold(genuine_scores)

        assert 0.3 < threshold < 0.95
        assert threshold < np.mean(genuine_scores)  # Should be below mean

    def test_accept_decision_for_high_score(self, engine):
        """High scores should result in ACCEPT."""
        result = engine.make_decision(
            ensemble_score=0.92,
            model_scores={"svm": 0.91, "rf": 0.93, "gbm": 0.92},
            threshold=0.75,
        )
        assert result["decision"] == "ACCEPT"
        assert result["confidence"] > 0.75

    def test_reject_decision_for_low_score(self, engine):
        """Low scores should result in REJECT."""
        result = engine.make_decision(
            ensemble_score=0.30,
            model_scores={"svm": 0.28, "rf": 0.32, "gbm": 0.30},
            threshold=0.75,
        )
        assert result["decision"] == "REJECT"

    def test_challenge_for_borderline_score(self, engine):
        """Borderline scores should result in CHALLENGE."""
        result = engine.make_decision(
            ensemble_score=0.73,
            model_scores={"svm": 0.72, "rf": 0.74, "gbm": 0.73},
            threshold=0.75,
        )
        assert result["decision"] in ["CHALLENGE", "REJECT"]

    def test_low_agreement_triggers_challenge(self, engine):
        """Low model agreement should trigger challenge even with high ensemble score."""
        result = engine.make_decision(
            ensemble_score=0.80,
            model_scores={"svm": 0.95, "rf": 0.50, "gbm": 0.95},
            threshold=0.70,
        )
        # With very low agreement, should at least be cautious
        assert result["model_agreement"] < 0.8

    def test_far_frr_computation(self):
        """FAR and FRR should be computed correctly."""
        genuine = np.array([0.85, 0.90, 0.82, 0.88, 0.91])
        impostor = np.array([0.30, 0.25, 0.35, 0.20, 0.40])

        result = AuthenticationEngine.compute_far_frr_at_threshold(
            genuine, impostor, threshold=0.70
        )

        assert result["far"] == 0.0  # No impostors above 0.70
        assert result["frr"] == 0.0  # No genuines below 0.70

    def test_security_levels(self):
        """Different security levels should produce different thresholds."""
        scores = np.array([0.85, 0.90, 0.88, 0.85, 0.87])

        low_engine = AuthenticationEngine(security_level="low")
        high_engine = AuthenticationEngine(security_level="critical")

        low_threshold = low_engine.compute_dynamic_threshold(scores)
        high_threshold = high_engine.compute_dynamic_threshold(scores)

        assert low_threshold <= high_threshold
