import numpy as np
import pytest

from config import BANDS, FEATURES, SFREQ
from src.features.extractor import (
    all_bandpowers, extract_features_one_window, extract_rolling_features,
    frontal_alpha_asymmetry,
)
from tests.conftest import sine


@pytest.mark.parametrize("freq_hz, expected_band", [(6, "theta"), (10, "alpha"), (20, "beta")])
def test_sine_wave_lands_in_the_right_band(freq_hz, expected_band):
    powers = all_bandpowers(sine(freq_hz), SFREQ)
    assert max(powers, key=powers.get) == expected_band


def test_alpha_asymmetry_is_positive_when_fp2_is_stronger():
    eeg = np.vstack([sine(10, amplitude=5), sine(10, amplitude=10), sine(10)])
    # Double the amplitude is four times the power, so the answer is ln(4)
    assert frontal_alpha_asymmetry(eeg, SFREQ) == pytest.approx(np.log(4), rel=1e-3)


def test_rolling_windows_have_expected_count_columns_and_times(synthetic_eeg):
    labels, label_times = np.array([0.1, 0.5, 0.9]), np.array([15.0, 60.0, 105.0])
    X, y, t, names = extract_rolling_features(synthetic_eeg, labels, perclos_times=label_times)
    # 120 s with 30 s windows every 15 s: (120 - 30) / 15 + 1 = 7
    assert X.shape == (7, 7)
    assert names == FEATURES
    assert np.isfinite(X).all()
    assert t.tolist() == [15, 30, 45, 60, 75, 90, 105]
    assert y[[0, 3, 6]] == pytest.approx([0.1, 0.5, 0.9])


@pytest.mark.xfail(strict=True, reason="Known issue: EEG loaded in volts falls below the 1e-10 power floor")
def test_features_do_not_depend_on_the_eeg_unit(synthetic_eeg):
    window = synthetic_eeg[:, : SFREQ * 30]
    in_microvolts = extract_features_one_window(window)
    in_volts = extract_features_one_window(window * 1e-6)
    # These are ratios, so changing the unit should not change them
    for name in ["theta_alpha_ratio", "frontal_alpha_asymmetry", "beta_suppression"]:
        assert in_volts[name] == pytest.approx(in_microvolts[name], rel=1e-3)
