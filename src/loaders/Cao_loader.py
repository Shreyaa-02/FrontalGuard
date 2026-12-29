# src/loaders/seed_vig_loader.py
# Rewritten for Cao et al. EEGLAB .set/.fdt format

import os
import numpy as np
from pathlib import Path
from loguru import logger
import mne

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import DATA_RAW, CHANNEL_INDICES, SFREQ, CHANNELS

RT_CAP_SEC = 5.0       # cap reaction times above this (missed/ignored trials)
RT_MIN_SEC = 0.1       # below this = artifact, discard


def load_subject(subject_id: int, data_dir: str = DATA_RAW) -> dict:
    """
    Load one subject session from Cao et al. EEGLAB .set format.
    Extracts FP1, FP2, FZ and computes RT-based fatigue labels.
    """
    # Find all .set files (each inside its own folder)
    set_files = sorted([
    f for f in Path(data_dir).rglob("*.set")
    if f.is_file() and not f.name.startswith(".")
])

    if not set_files:
        raise FileNotFoundError(f"No .set files found under {data_dir}")

    if subject_id < 1 or subject_id > len(set_files):
        raise ValueError(f"subject_id {subject_id} out of range. "
                         f"Found {len(set_files)} sessions.")

    filepath = set_files[subject_id - 1]
    logger.info(f"Loading subject {subject_id}: {filepath.name}")

    # Load with MNE
    raw = mne.io.read_raw_eeglab(str(filepath), preload=True, verbose=False)

    # Extract frontal channels only
    raw.pick(CHANNELS)
    eeg_frontal = raw.get_data() * 1e6   # (3, n_samples), volts → microvolts

    # Compute RT-based fatigue labels
    rt_times, rt_values = compute_rt_labels(raw)

    n_samples = eeg_frontal.shape[1]
    duration_min = n_samples / SFREQ / 60

    logger.success(
        f"Subject {subject_id} loaded — "
        f"{n_samples} samples ({duration_min:.1f} min), "
        f"{len(rt_values)} RT trials"
    )

    return {
        "subject_id":   subject_id,
        "eeg_frontal":  eeg_frontal,    # (3, n_samples)
        "perclos":      rt_values,       # RT fatigue proxy (n_trials,)
        "perclos_times": rt_times,       # onset time of each trial (n_trials,)
        "sfreq":        int(raw.info["sfreq"]),
        "channels":     CHANNELS,
        "n_samples":    n_samples,
        "duration_min": duration_min,
    }


def compute_rt_labels(raw: mne.io.BaseRaw) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute reaction time per trial and normalise to [0, 1] fatigue score.

    Event codes:
        251 = left lane deviation onset
        252 = right lane deviation onset
        253 = driver response onset
        254 = response offset

    RT = onset(253) - onset(251 or 252)
    Higher RT = more fatigued → normalise so high RT = high fatigue score.

    Returns:
        trial_times  : (n_trials,) onset time of each deviation in seconds
        fatigue_scores: (n_trials,) RT-based fatigue score in [0, 1]
    """
    onsets = raw.annotations.onset
    descs  = raw.annotations.description

    dev_idx  = np.where((descs == '251') | (descs == '252'))[0]
    resp_idx = np.where(descs == '253')[0]

    n = min(len(dev_idx), len(resp_idx))
    rts         = onsets[resp_idx[:n]] - onsets[dev_idx[:n]]
    trial_times = onsets[dev_idx[:n]]

    # Clean: cap and floor
    rts = np.clip(rts, RT_MIN_SEC, RT_CAP_SEC)

    # Normalise to [0, 1]: RT_MIN → 0 (alert), RT_CAP → 1 (fatigued)
    fatigue_scores = (rts - RT_MIN_SEC) / (RT_CAP_SEC - RT_MIN_SEC)
    fatigue_scores = fatigue_scores.astype(np.float32)

    logger.info(
        f"RT labels — {n} trials, "
        f"mean fatigue={fatigue_scores.mean():.3f}, "
        f"max={fatigue_scores.max():.3f}"
    )
    return trial_times.astype(np.float32), fatigue_scores


def list_available_subjects(data_dir: str = DATA_RAW) -> list[int]:
    """Return list of sequential subject indices based on actual .set files found."""
    set_files = sorted([
        f for f in Path(data_dir).rglob("*.set")
        if f.is_file() and not f.name.startswith(".")
    ])
    n = len(set_files)
    logger.info(f"Found {n} sessions in {data_dir}")
    return list(range(1, n + 1))


if __name__ == "__main__":
    available = list_available_subjects()
    if not available:
        print("No .set files in data/raw/")
    else:
        sub = load_subject(1)
        print(f"\nSubject 1 summary:")
        print(f"  EEG shape     : {sub['eeg_frontal'].shape}")
        print(f"  Duration      : {sub['duration_min']:.1f} min")
        print(f"  Trials        : {len(sub['perclos'])}")
        print(f"  Fatigue mean  : {sub['perclos'].mean():.3f}")
        print(f"  Fatigue range : {sub['perclos'].min():.3f} – {sub['perclos'].max():.3f}")