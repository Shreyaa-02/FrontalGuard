import numpy as np
import pytest

from config import FEATURES
from src.explainability.shap_explainer import compute_shap_values
from src.models.fatigue_regressor import FatigueRegressor, train_loso


def test_model_learns_a_simple_pattern_and_stays_between_0_and_1(synthetic_training_data):
    X, y = synthetic_training_data
    model = FatigueRegressor()
    metrics = model.fit(X, y, feature_names=FEATURES)
    assert metrics["pearson_r"] > 0.8          # measured on the held-out last 20%
    extreme = model.predict(X * 100)
    assert np.isfinite(extreme).all()
    assert extreme.min() >= 0 and extreme.max() <= 1


def test_predicting_before_training_gives_a_clear_error():
    with pytest.raises(RuntimeError, match="not fitted"):
        FatigueRegressor().predict(np.zeros((1, 7)))


def test_loso_tests_each_subject_once(synthetic_training_data):
    X, y = synthetic_training_data
    subjects = np.repeat([1, 2, 3, 4], [80, 60, 40, 20])
    results, mean_r, _ = train_loso(X, y, subjects, FEATURES)
    assert [(r["subject"], r["n_windows"]) for r in results] == [(1, 80), (2, 60), (3, 40), (4, 20)]
    assert mean_r == pytest.approx(np.mean([r["pearson_r"] for r in results]))


def test_shap_values_add_up_to_the_prediction(synthetic_training_data):
    X, y = synthetic_training_data
    reg = FatigueRegressor()
    reg.fit(X, y, feature_names=FEATURES)
    values, explainer = compute_shap_values(reg.model, reg.scaler, X, FEATURES)
    assert values.shape == X.shape
    raw_prediction = reg.model.predict(reg.scaler.transform(X))
    np.testing.assert_allclose(values.sum(axis=1) + explainer.expected_value, raw_prediction, atol=1e-3)
