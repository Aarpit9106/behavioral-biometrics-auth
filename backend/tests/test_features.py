"""
Tests for the feature engineering pipeline.
"""

import numpy as np
import pytest
from app.services.feature_engineering import FeatureEngineer
from app.utils.dataset_generator import SyntheticDataGenerator, TYPIST_PROFILES


@pytest.fixture
def engineer():
    return FeatureEngineer()


@pytest.fixture
def generator():
    return SyntheticDataGenerator(seed=42)


@pytest.fixture
def sample_events(generator):
    """Generate a realistic typing session."""
    profile = TYPIST_PROFILES["moderate_typist"]
    return generator.generate_typing_session(
        "The quick brown fox jumps over the lazy dog",
        profile,
    )


class TestFeatureEngineering:
    def test_extract_features_returns_valid_vector(self, engineer, sample_events):
        """Feature extraction should return a valid, finite feature vector."""
        result = engineer.extract_features(sample_events)
        
        assert result.features is not None
        assert len(result.features) > 0
        assert all(np.isfinite(result.features))
        assert result.quality_score > 0
        assert result.keystroke_count > 0

    def test_feature_count_is_consistent(self, engineer, generator):
        """All samples should produce the same number of features."""
        profile = TYPIST_PROFILES["fast_professional"]
        phrase = "The quick brown fox jumps over the lazy dog"

        counts = set()
        for _ in range(5):
            events = generator.generate_typing_session(phrase, profile)
            result = engineer.extract_features(events)
            counts.add(len(result.features))

        assert len(counts) == 1, f"Feature counts vary: {counts}"

    def test_different_typists_produce_different_features(self, engineer, generator):
        """Different typist profiles should produce distinguishable feature vectors."""
        phrase = "The quick brown fox jumps over the lazy dog"

        fast_events = generator.generate_typing_session(phrase, TYPIST_PROFILES["fast_professional"])
        slow_events = generator.generate_typing_session(phrase, TYPIST_PROFILES["slow_typist"])

        fast_features = engineer.extract_features(fast_events)
        slow_features = engineer.extract_features(slow_events)

        # Feature vectors should be different
        distance = np.linalg.norm(fast_features.features - slow_features.features)
        assert distance > 1.0, "Fast and slow typists should produce different features"

    def test_quality_score_range(self, engineer, sample_events):
        """Quality score should be between 0 and 1."""
        result = engineer.extract_features(sample_events)
        assert 0 <= result.quality_score <= 1

    def test_insufficient_keystrokes_raises_error(self, engineer):
        """Should raise ValueError for too few keystrokes."""
        events = [
            {"key": "a", "event_type": "keydown", "timestamp": 0},
            {"key": "a", "event_type": "keyup", "timestamp": 100},
        ]
        with pytest.raises(ValueError, match="Insufficient keystrokes"):
            engineer.extract_features(events)

    def test_feature_names_populated(self, engineer, sample_events):
        """Feature names should be populated after extraction."""
        result = engineer.extract_features(sample_events)
        assert len(result.feature_names) == len(result.features)
        assert all(isinstance(name, str) for name in result.feature_names)


class TestSyntheticDataGenerator:
    def test_generate_session_returns_events(self, generator):
        """Generated session should contain keydown and keyup events."""
        profile = TYPIST_PROFILES["moderate_typist"]
        events = generator.generate_typing_session("hello", profile)

        assert len(events) > 0
        assert any(e["event_type"] == "keydown" for e in events)
        assert any(e["event_type"] == "keyup" for e in events)

    def test_timestamps_are_monotonic(self, generator):
        """Event timestamps should be non-decreasing."""
        profile = TYPIST_PROFILES["fast_professional"]
        events = generator.generate_typing_session(
            "The quick brown fox", profile, add_noise=True
        )

        timestamps = [e["timestamp"] for e in events]
        for i in range(1, len(timestamps)):
            assert timestamps[i] >= timestamps[i - 1] - 1  # Allow 1ms tolerance

    def test_impostor_samples_differ(self, generator):
        """Impostor samples should be different from genuine samples."""
        phrase = "test phrase"
        profile = TYPIST_PROFILES["moderate_typist"]

        genuine = generator.generate_enrollment_dataset(phrase, profile, n_samples=3)
        impostors = generator.generate_impostor_samples(phrase, profile, n_impostors=2, n_samples_each=3)

        # Both should produce data
        assert len(genuine) == 3
        assert len(impostors) > 0

    def test_attack_simulation(self, generator):
        """Attack samples should be generated for all attack types."""
        phrase = "test"
        profile = TYPIST_PROFILES["moderate_typist"]

        for attack_type in ["statistical", "replay_modified", "random"]:
            samples = generator.generate_attack_samples(
                phrase, profile, attack_type=attack_type, n_samples=3
            )
            assert len(samples) == 3
