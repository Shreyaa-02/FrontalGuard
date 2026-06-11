# src/features/extractor.py
# Week 2 — Rolling window feature extraction
# Produces one feature vector per window → feature matrix for XGBoost

import numpy as np
from scipy.signal import welch
from typing import Optional
from loguru import logger
from tqdm import tqdm

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    SFREQ, BANDS, WINDOW_SAMPLES, STEP_SAMPLES, CHANNELS, FEATURES
)

try:
    from antropy import spectral_entropy as ant_spectral_entropy
    HAS_ANTROPY = True
except ImportError:
    HAS_ANTROPY = False
    logger.warning("antropy not installed — using fallback spectral entropy implementation")


# ─── Band Power ──────────────────────────────────────────────────────────────

def bandpower(signal: np.ndarray, sfreq: int, band: tuple[float, float]) -> float:
    """
    Compute absolute band power using Welch's method.
    
    Args:
        signal : 1D array, single channel
        sfreq  : sampling frequency (Hz)
        band   : (low_hz, high_hz)
    
    Returns:
        power : float, mean PSD in the band
    """
    nperseg = min(len(signal), sfreq * 4)   # 4-second segments
    freqs, psd = welch(signal, fs=sfreq, nperseg=nperseg)
    idx = np.logical_and(freqs >= band[0], freqs <= band[1])
    return float(np.trapezoid(psd[idx], freqs[idx]))


def all_bandpowers(signal: np.ndarray, sfreq: int) -> dict[str, float]:
    """Compute all band powers for one channel."""
    return {name: bandpower(signal, sfreq, rng) for name, rng in BANDS.items()}


# ─── Individual Features ─────────────────────────────────────────────────────

def theta_alpha_ratio(eeg_window: np.ndarray, sfreq: int) -> float:
    """
    Mean θ/α ratio across Fp1, Fp2, Fz.
    Higher = more fatigued.
    """
    ratios = []
    for ch_idx in range(eeg_window.shape[0]):
        sig = eeg_window[ch_idx]
        theta = bandpower(sig, sfreq, BANDS["theta"])
        alpha = bandpower(sig, sfreq, BANDS["alpha"])
        if alpha < 1e-10:
            alpha = 1e-10
        ratios.append(theta / alpha)
    return float(np.mean(ratios))


def frontal_alpha_asymmetry(eeg_window: np.ndarray, sfreq: int) -> float:
    """
    ln(α_Fp2) − ln(α_Fp1)
    Positive = right > left alpha (associated with withdrawal / fatigue states).
    Channels: row 0 = Fp1, row 1 = Fp2.
    """
    alpha_fp1 = bandpower(eeg_window[0], sfreq, BANDS["alpha"])
    alpha_fp2 = bandpower(eeg_window[1], sfreq, BANDS["alpha"])
    alpha_fp1 = max(alpha_fp1, 1e-10)
    alpha_fp2 = max(alpha_fp2, 1e-10)
    return float(np.log(alpha_fp2) - np.log(alpha_fp1))


def beta_suppression(eeg_window: np.ndarray, sfreq: int) -> float:
    """
    1 - β/(α+β) at Fz (row 2).
    Higher = more beta suppressed relative to alpha = more fatigued.
    """
    alpha_fz = bandpower(eeg_window[2], sfreq, BANDS["alpha"])
    beta_fz  = bandpower(eeg_window[2], sfreq, BANDS["beta"])
    denom = alpha_fz + beta_fz
    if denom < 1e-10:
        return 0.5
    return float(1.0 - beta_fz / denom)


def compute_spectral_entropy(signal: np.ndarray, sfreq: int) -> float:
    """
    Spectral entropy of a single channel.
    Lower = more ordered/fatigued; higher = more alert/variable.
    """
    if HAS_ANTROPY:
        try:
            return float(ant_spectral_entropy(signal, sf=sfreq, method="welch", normalize=True))
        except Exception:
            pass
    # Fallback: manual spectral entropy
    nperseg = min(len(signal), sfreq * 4)
    _, psd = welch(signal, fs=sfreq, nperseg=nperseg)
    psd_norm = psd / (psd.sum() + 1e-10)
    entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-10))
    return float(entropy)


def mean_spectral_entropy(eeg_window: np.ndarray, sfreq: int) -> float:
    """Mean spectral entropy across all frontal channels."""
    return float(np.mean([compute_spectral_entropy(eeg_window[i], sfreq)
                          for i in range(eeg_window.shape[0])]))


# ─── Full Feature Vector ─────────────────────────────────────────────────────

def extract_features_one_window(eeg_window: np.ndarray, sfreq: int = SFREQ) -> dict[str, float]:
    """
    Compute all features for a single (3, window_samples) EEG window.
    
    Returns:
        dict with keys matching FEATURES list in config.py
    """
    feats = {}
    feats["theta_alpha_ratio"]         = theta_alpha_ratio(eeg_window, sfreq)
    feats["frontal_alpha_asymmetry"]   = frontal_alpha_asymmetry(eeg_window, sfreq)
    feats["beta_suppression"]          = beta_suppression(eeg_window, sfreq)
    feats["spectral_entropy"]          = mean_spectral_entropy(eeg_window, sfreq)
    feats["alpha_power_fp1"]           = bandpower(eeg_window[0], sfreq, BANDS["alpha"])
    feats["alpha_power_fp2"]           = bandpower(eeg_window[1], sfreq, BANDS["alpha"])
    feats["theta_power_fz"]            = bandpower(eeg_window[2], sfreq, BANDS["theta"])
    return feats


# ─── Rolling Window Engine ───────────────────────────────────────────────────

def extract_rolling_features(
    eeg_frontal: np.ndarray,
    perclos: np.ndarray,
    sfreq: int = SFREQ,
    window_samples: int = WINDOW_SAMPLES,
    step_samples: int = STEP_SAMPLES,
    subject_id: Optional[int] = None,
    perclos_times: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """
    Slide a window across the full session and extract features + aligned RT labels.

    Args:
        eeg_frontal    : (3, n_samples) — FP1, FP2, FZ
        perclos        : (n_trials,) — RT-based fatigue scores
        perclos_times  : (n_trials,) — onset time in seconds for each trial
                         If None, assumes fixed 8s epochs (legacy)
        sfreq          : sampling frequency
        window_samples : samples per window
        step_samples   : step size

    Returns:
        X            : (n_windows, n_features)
        y            : (n_windows,) fatigue label per window
        t_centres    : (n_windows,) centre time in seconds
        feature_keys : list of feature names
    """
    from scipy.interpolate import interp1d

    n_samples = eeg_frontal.shape[1]

    logger.info(
        f"Subject {subject_id} — Rolling extraction: "
        f"win={window_samples/sfreq:.0f}s, step={step_samples/sfreq:.0f}s"
    )

    feature_keys = list(extract_features_one_window(
        eeg_frontal[:, :window_samples]).keys()
    )
    X_list, y_list, t_list = [], [], []

    for start in tqdm(range(0, n_samples - window_samples + 1, step_samples),
                      desc=f"  Sub {subject_id} windows", leave=False):
        end = start + window_samples
        window = eeg_frontal[:, start:end]

        # Feature extraction
        feats = extract_features_one_window(window, sfreq)
        X_list.append([feats[k] for k in feature_keys])

        # Centre time of this window
        centre_sec = (start + end) / 2 / sfreq
        t_list.append(centre_sec)

        # Align label
        if perclos_times is not None:
            # Interpolate RT fatigue scores onto window centre time
            # Use nearest trial within 30s, else interpolate
            diffs = np.abs(perclos_times - centre_sec)
            nearest_idx = np.argmin(diffs)

            if diffs[nearest_idx] <= 30.0:
                y_list.append(float(perclos[nearest_idx]))
            else:
                # Interpolate between surrounding trials
                before = perclos_times <= centre_sec
                after  = perclos_times > centre_sec

                if before.any() and after.any():
                    t_before = perclos_times[before][-1]
                    t_after  = perclos_times[after][0]
                    v_before = perclos[before][-1]
                    v_after  = perclos[after][0]
                    # Linear interpolation
                    alpha = (centre_sec - t_before) / (t_after - t_before)
                    y_list.append(float(v_before + alpha * (v_after - v_before)))
                elif before.any():
                    y_list.append(float(perclos[before][-1]))
                else:
                    y_list.append(float(perclos[after][0]))
        else:
            # Legacy: fixed epoch alignment
            perclos_epoch_sec = 8
            perclos_idx = int(centre_sec // perclos_epoch_sec)
            perclos_idx = min(perclos_idx, len(perclos) - 1)
            y_list.append(perclos[perclos_idx])

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    t_centres = np.array(t_list, dtype=np.float32)

    logger.success(
        f"Subject {subject_id} — Features: {X.shape}, "
        f"y range: [{y.min():.3f}, {y.max():.3f}]"
    )
    return X, y, t_centres, feature_keys
# ─── Quick Test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Synthetic data for sanity check without SEED-VIG
    np.random.seed(42)
    fake_eeg = np.random.randn(3, 200 * 600).astype(np.float32)   # 10 min of noise
    fake_perclos = np.random.uniform(0, 0.4, 75)                   # 75 epochs × 8s ≈ 10 min

    X, y, t, keys = extract_rolling_features(fake_eeg, fake_perclos, subject_id=0)
    print(f"\nFeature keys: {keys}")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"t range: {t[0]:.0f}s — {t[-1]:.0f}s")
    print(f"Sample feature vector:\n  {dict(zip(keys, X[0].round(4)))}")
