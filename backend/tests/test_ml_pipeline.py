"""
Tests for the ML pipeline.
"""

import numpy as np
import pytest
from app.services.feature_engineering import FeatureEngineer
from app.services.ml_pipeline import KeystrokeMLPipeline
from app.utils.dataset_generator import SyntheticDataGenerator, TYPIST_PROFILES


@pytest.fixture
def trained_pipeline():
    """Create and train a pipeline with synthetic data."""
    generator = SyntheticDataGenerator(seed=42)
    engineer = FeatureEngineer()
    
    phrase = "The quick brown fox jumps over the lazy dog"
    profile = TYPIST_PROFILES["moderate_typist"]

    # Generate genuine samples
    genuine_sessions = generator.generate_enrollment_dataset(phrase, profile, n_samples=10)
    genuine_features = []
    for session in genuine_sessions:
        fv = engineer.extract_features(session)
        genuine_features.append(fv.features)
    genuine_array = np.array(genuine_features)

    # Generate impostor samples
    impostor_sessions = generator.generate_impostor_samples(
        phrase, profile, n_impostors=3, n_samples_each=5
    )
    impostor_features = []
    for session in impostor_sessions:
        try:
            fv = engineer.extract_features(session)
            impostor_features.append(fv.features)
        except ValueError:
            continue
    impostor_array = np.array(impostor_features) if impostor_features else np.random.randn(15, genuine_array.shape[1])

    # Train pipeline
    pipeline = KeystrokeMLPipeline()
    result = pipeline.train(genuine_array, impostor_array)

    return pipeline, result, genuine_array, engineer


class TestMLPipeline:
    def test_training_completes(self, trained_pipeline):
        """Training should complete without errors."""
        pipeline, result, _, _ = trained_pipeline
        assert pipeline.is_trained
        assert result.accuracy > 0
        assert 0 <= result.eer <= 1

    def test_genuine_scores_high(self, trained_pipeline):
        """Genuine samples should score high."""
        pipeline, _, genuine_array, _ = trained_pipeline

        for features in genuine_array[:3]:
            pred = pipeline.predict(features)
            assert pred["score"] > 0.3, f"Genuine score too low: {pred['score']}"
            assert "svm" in pred["model_scores"]
            assert "rf" in pred["model_scores"]
            assert "gbm" in pred["model_scores"]

    def test_metrics_valid_ranges(self, trained_pipeline):
        """All metrics should be in valid ranges."""
        _, result, _, _ = trained_pipeline

        assert 0 <= result.accuracy <= 1
        assert 0 <= result.far <= 1
        assert 0 <= result.frr <= 1
        assert 0 <= result.eer <= 1
        assert result.roc_data is not None
        assert result.confusion_matrix is not None

    def test_ensemble_weights_sum_to_one(self, trained_pipeline):
        """Ensemble weights should approximately sum to 1."""
        _, result, _, _ = trained_pipeline
        total = sum(result.ensemble_weights.values())
        assert abs(total - 1.0) < 0.01, f"Weights sum to {total}, expected ~1.0"

    def test_roc_data_structure(self, trained_pipeline):
        """ROC data should have correct structure."""
        _, result, _, _ = trained_pipeline
        
        assert "fpr" in result.roc_data
        assert "tpr" in result.roc_data
        assert "auc" in result.roc_data
        assert 0 <= result.roc_data["auc"] <= 1

    def test_confusion_matrix_structure(self, trained_pipeline):
        """Confusion matrix should have all four quadrants."""
        _, result, _, _ = trained_pipeline
        cm = result.confusion_matrix
        
        assert "tp" in cm
        assert "tn" in cm
        assert "fp" in cm
        assert "fn" in cm
        assert all(v >= 0 for v in cm.values())
