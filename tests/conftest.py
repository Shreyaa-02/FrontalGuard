"""Shared made-up data. No test needs the Cao or SEED-VIG datasets."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import SFREQ


def sine(freq_hz, seconds=30, amplitude=10.0):
    t = np.arange(int(seconds * SFREQ)) / SFREQ
    return amplitude * np.sin(2 * np.pi * freq_hz * t)


@pytest.fixture
def synthetic_eeg():
    """3 channels, 2 minutes of random signal at EEG-like size (microvolts)."""
    return np.random.default_rng(0).normal(0, 10, size=(3, SFREQ * 120))


@pytest.fixture
def synthetic_training_data():
    """200 windows, 7 features. The label depends on the first feature."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 7)).astype(np.float32)
    y = np.clip(0.5 + 0.2 * X[:, 0] + rng.normal(0, 0.02, 200), 0, 1).astype(np.float32)
    return X, y
