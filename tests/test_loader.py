import mne
import numpy as np
import pytest

from config import CHANNELS, SFREQ
from src.features.extractor import extract_features_one_window
from src.loaders.Cao_loader import load_subject


def test_loader_returns_microvolts_so_features_are_not_stuck(tmp_path, monkeypatch, synthetic_eeg):
    # MNE returns EEG in volts. Give the loader a made-up recording in volts.
    info = mne.create_info(CHANNELS, SFREQ, ch_types="eeg")
    raw = mne.io.RawArray(synthetic_eeg * 1e-6, info, verbose=False)
    raw.set_annotations(mne.Annotations([10, 11, 50, 52], 0, ["251", "253", "252", "253"]))
    (tmp_path / "made_up.set").touch()
    monkeypatch.setattr(mne.io, "read_raw_eeglab", lambda *args, **kwargs: raw)

    subject = load_subject(1, data_dir=str(tmp_path))
    np.testing.assert_allclose(subject["eeg_frontal"], synthetic_eeg, rtol=1e-6)
    assert subject["perclos_times"].tolist() == [10, 50]

    # In volts, these two were stuck at exactly 0 and 0.5
    features = extract_features_one_window(subject["eeg_frontal"][:, : SFREQ * 30])
    assert features["frontal_alpha_asymmetry"] != 0
    assert features["beta_suppression"] != pytest.approx(0.5, abs=1e-6)
