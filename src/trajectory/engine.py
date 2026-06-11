# src/trajectory/engine.py
# Week 3 — Trajectory Engine
# Input  : raw predicted fatigue scores (n_windows,) + time vector
# Output : smoothed curve · inflection point · alert zones · degradation depth

import numpy as np
from scipy.signal import savgol_filter
from scipy.ndimage import label as nd_label
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    SMOOTHING_WINDOW, SMOOTHING_POLY,
    ALERT_THRESHOLD, BASELINE_WINDOWS, DEGRADATION_PERCENTILE,
    ALERT_MIN_DURATION_SEC, RISK_TIERS
)

# ─── Data Structures ─────────────────────────────────────────────────────────

@dataclass
class AlertZone:
    """A contiguous time segment where fatigue exceeded the threshold."""
    start_sec: float
    end_sec: float
    peak_score: float
    mean_score: float
    duration_sec: float
    risk_tier: str = "high"
    def __repr__(self):
        return (f"AlertZone({self.start_sec:.0f}s–{self.end_sec:.0f}s, "
                f"peak={self.peak_score:.3f}, dur={self.duration_sec:.0f}s)")
  

@dataclass
class TrajectoryResult:
    """Complete trajectory analysis result for one subject session."""
    subject_id: int

    # Time axis
    t: np.ndarray                    # (n_windows,) seconds

    # Scores
    raw_scores: np.ndarray           # (n_windows,) raw XGBoost predictions
    smoothed_scores: np.ndarray      # (n_windows,) Savitzky-Golay smoothed

    # Baseline
    baseline_mean: float             # Mean of first BASELINE_WINDOWS windows
    baseline_std: float

    # Inflection point (alert → degrading state transition)
    inflection_idx: Optional[int]    # Window index
    inflection_sec: Optional[float]  # Time in seconds
    inflection_score: Optional[float]

    # Degradation
    degradation_depth: float         # Max drop from baseline (in score units)
    degradation_pct: float           # What fraction of session was above alert threshold

    # Alert zones
    alert_zones: list[AlertZone] = field(default_factory=list)

    aes: float = 50.0
    stability_index: float = 50.0


    @property
    def n_alert_zones(self) -> int:
        return len(self.alert_zones)

    @property
    def total_alert_duration_min(self) -> float:
        return sum(z.duration_sec for z in self.alert_zones) / 60

    @property
    def session_duration_min(self) -> float:
        return float(self.t[-1] - self.t[0]) / 60

    def summary(self) -> str:
        lines = [
            f"Subject {self.subject_id} — Trajectory Summary",
            f"  Session duration    : {self.session_duration_min:.1f} min",
            f"  Baseline fatigue   : {self.baseline_mean:.3f} ± {self.baseline_std:.3f}",
            f"  Degradation depth  : {self.degradation_depth:.3f}",
            f"  Time in alert zone : {self.total_alert_duration_min:.1f} min "
            f"({self.degradation_pct*100:.1f}% of session)",
            f"  Alert zones        : {self.n_alert_zones}",    
        ]
        if self.inflection_sec is not None:
            lines.append(f"  Fatigue Onset  : {self.inflection_sec/60:.1f} min "
                         f"(score={self.inflection_score:.3f})")
        else:
            lines.append(f"  Fatigue Onset  : not detected")
            lines.append(f"  Attention Elasticity : {self.aes}/100")        
            lines.append(f"  Stability Index      : {self.stability_index}/100")
        return "\n".join(lines)


# ─── Smoothing ────────────────────────────────────────────────────────────────

def smooth_trajectory(scores: np.ndarray, window: int = SMOOTHING_WINDOW,
                      poly: int = SMOOTHING_POLY) -> np.ndarray:
    """
    Apply Savitzky-Golay smoothing.
    Preserves inflection points (unlike moving average).
    
    If the signal is too short for the window, falls back to a simple moving average.
    """
    # SG requires window_length <= n_points and window_length must be odd
    n = len(scores)
    w = window
    if w % 2 == 0:
        w += 1
    if w >= n:
        w = max(3, n // 2 * 2 - 1)   # largest valid odd window
    if w < poly + 2:
        logger.warning("Signal too short for SG filter, using moving average")
        return np.convolve(scores, np.ones(max(3, n//5)) / max(3, n//5), mode="same")

    return savgol_filter(scores, window_length=w, polyorder=poly)


# ─── Fatigue Onset Detection ─────────────────────────────────────────────────────

def detect_fatigue_onset(smoothed: np.ndarray,
                      baseline_mean: float = None,
                      baseline_std: float = None,
                      warmup_windows: int = 10,
                      min_consecutive: int = 3) -> Optional[int]:
    """
    Find first sustained departure from baseline.
    Returns index where fatigue first exceeds baseline + 1SD
    and stays elevated for at least min_consecutive windows.
    Much more meaningful than second-derivative method.
    """
    if len(smoothed) < warmup_windows + min_consecutive + 1:
        return None

    if baseline_mean is None:
        baseline_mean = float(np.mean(smoothed[:warmup_windows]))
    if baseline_std is None:
        baseline_std = float(np.std(smoothed[:warmup_windows]))

    threshold = baseline_mean + max(baseline_std, 0.05)

    for i in range(warmup_windows, len(smoothed) - min_consecutive):
        window = smoothed[i:i + min_consecutive]
        if np.all(window > threshold):
            return i

    return None
# ─── Alert Zones ─────────────────────────────────────────────────────────────

def get_risk_tier(score: float) -> str:
    for tier, (lo, hi) in RISK_TIERS.items():
        if lo <= score < hi:
            return tier
    return "critical"



def detect_alert_zones(
    smoothed: np.ndarray,
    t: np.ndarray,
    threshold: float = ALERT_THRESHOLD,
) -> list[AlertZone]:
    """
    Find contiguous segments where smoothed score > threshold.

    Args:
        smoothed  : (n_windows,) smoothed fatigue scores
        t         : (n_windows,) time in seconds
        threshold : float, e.g. 0.65

    Returns:
        list of AlertZone dataclasses
    """
    above = (smoothed > threshold).astype(int)
    labelled, n_zones = nd_label(above)

    zones = []
    for zone_id in range(1, n_zones + 1):
        mask = labelled == zone_id
        zone_scores = smoothed[mask]
        zone_times  = t[mask]

        zones.append(AlertZone(
            start_sec  = float(zone_times[0]),
            end_sec    = float(zone_times[-1]),
            peak_score = float(zone_scores.max()),
            mean_score = float(zone_scores.mean()),
            duration_sec = float(zone_times[-1] - zone_times[0]),
            risk_tier    = get_risk_tier(float(zone_scores.max())),
        ))
    zones = [z for z in zones if z.duration_sec >= ALERT_MIN_DURATION_SEC]

    return zones


# ─── Baseline & Degradation ───────────────────────────────────────────────────

def compute_baseline(scores: np.ndarray, n_windows: int = BASELINE_WINDOWS) -> tuple[float, float]:
    """
    Compute personal baseline from the first N windows.
    Returns (mean, std).
    """
    baseline = scores[:n_windows]
    return float(np.mean(baseline)), float(np.std(baseline))


def compute_degradation_depth(scores: np.ndarray, baseline_mean: float) -> float:
    """
    Maximum departure from baseline, in score units.
    Positive = got more fatigued than baseline.
    """
    return float(np.max(scores) - baseline_mean)


def compute_degradation_pct(smoothed: np.ndarray, threshold: float = ALERT_THRESHOLD) -> float:
    """Fraction of windows above alert threshold."""
    return float(np.mean(smoothed > threshold))

def compute_attention_elasticity(smoothed: np.ndarray) -> float:
    """
    Attention Elasticity Score (AES) — measures how well attention recovers
    after deterioration. Higher = more resilient.
    
    Method: for each fatigue drop followed by recovery, compute
    recovery_slope / drop_magnitude. Average across all recovery events.
    Normalised to 0-100.
    """
    if len(smoothed) < 6:
        return 50.0

    recoveries = []
    i = 1
    while i < len(smoothed) - 2:
        # Find a local peak (deterioration)
        if smoothed[i] > smoothed[i-1] and smoothed[i] > smoothed[i+1]:
            peak_val = smoothed[i]
            # Find next trough (recovery)
            j = i + 1
            while j < len(smoothed) - 1 and smoothed[j] >= smoothed[j+1]:
                j += 1
            trough_val = smoothed[j]
            drop = peak_val - trough_val
            if drop > 0.05:  # only meaningful drops
                slope = drop / max(j - i, 1)
                recoveries.append(slope / drop)  # normalised recovery rate
        i += 1

    if not recoveries:
        return 50.0

    raw_aes = float(np.mean(recoveries))
    # Normalise to 0-100 (empirically: raw ~0.3-0.7 maps well)
    aes = float(np.clip(raw_aes * 100, 0, 100))
    return round(aes, 1)


def compute_stability_index(smoothed: np.ndarray) -> float:
    """
    Cognitive Stability Index.
    Based on coefficient of variation — lower variation = higher stability.
    Range 0-100. Never clips to 0 for real data.
    """
    if len(smoothed) < 4:
        return 50.0

    mean  = float(np.mean(smoothed))
    std   = float(np.std(smoothed))

    if mean < 1e-6:
        return 50.0

    # Coefficient of variation (lower = more stable)
    cv = std / mean

    # CV typically ranges 0.2 (stable) to 1.5 (chaotic) for fatigue signals
    stability = float(np.clip(100 * (1 - (cv - 0.2) / 1.3), 0, 100))
    return round(stability, 1)
# ─── Full Trajectory Analysis ─────────────────────────────────────────────────

def analyse_trajectory(
    raw_scores: np.ndarray,
    t: np.ndarray,
    subject_id: int,
    threshold: float = ALERT_THRESHOLD,
) -> TrajectoryResult:
    """
    Full trajectory analysis pipeline for one subject session.

    Args:
        raw_scores : (n_windows,) predicted fatigue scores from XGBoost
        t          : (n_windows,) time in seconds
        subject_id : int
        threshold  : alert threshold (default from config)

    Returns:
        TrajectoryResult with all computed fields
    """
    # 1. Smooth
    smoothed = smooth_trajectory(raw_scores)

    # 2. Baseline
    baseline_mean, baseline_std = compute_baseline(raw_scores)

   
    # 3. Fatigue Onset
    infl_idx = detect_fatigue_onset(smoothed,
                                    baseline_mean=baseline_mean,
                                    baseline_std=baseline_std)
    infl_sec   = float(t[infl_idx])   if infl_idx is not None else None
    infl_score = float(smoothed[infl_idx]) if infl_idx is not None else None

    infl_sec   = float(t[infl_idx])   if infl_idx is not None else None
    infl_score = float(smoothed[infl_idx]) if infl_idx is not None else None

    # 4. Alert zones
    alert_zones = detect_alert_zones(smoothed, t, threshold)

    # 5. Degradation metrics
    deg_depth = compute_degradation_depth(raw_scores, baseline_mean)
    deg_pct   = compute_degradation_pct(smoothed, threshold)
    
    aes       = compute_attention_elasticity(smoothed)
    stability = compute_stability_index(smoothed)
    
    result = TrajectoryResult(
        subject_id       = subject_id,
        t                = t,
        raw_scores       = raw_scores,
        smoothed_scores  = smoothed,
        baseline_mean    = baseline_mean,
        baseline_std     = baseline_std,
        inflection_idx   = infl_idx,
        inflection_sec   = infl_sec,
        inflection_score = infl_score,
        degradation_depth= deg_depth,
        degradation_pct  = deg_pct,
        alert_zones      = alert_zones,
        aes               = aes,
        stability_index   = stability,
    )

    logger.success(f"\n{result.summary()}")
    return result


# ─── Quick Test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    np.random.seed(42)
    n = 120                           # ~60 min session, 30s steps
    t = np.linspace(0, 3600, n)

    # Simulate realistic fatigue trajectory: stable → inflection → degradation
    scores = (
        0.15 + 0.0003 * t            # slow linear rise
        + 0.0000002 * t**2            # acceleration after midpoint
        + 0.03 * np.random.randn(n)   # noise
    ).clip(0, 1).astype(np.float32)

    result = analyse_trajectory(scores, t, subject_id=1)
    print(result.summary())

    # Plot
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(t/60, 0, result.smoothed_scores,
                    alpha=0.15, color="#2196F3", label="_baseline fill")
    ax.plot(t/60, result.raw_scores, color="#90CAF9", lw=0.8, alpha=0.6, label="Raw score")
    ax.plot(t/60, result.smoothed_scores, color="#1565C0", lw=2, label="Smoothed trajectory")

    # Alert zones
    for zone in result.alert_zones:
        ax.axvspan(zone.start_sec/60, zone.end_sec/60, color="#EF5350", alpha=0.25)

    # Inflection
    if result.inflection_sec is not None:
        ax.axvline(result.inflection_sec/60, color="#FF6F00", lw=2, ls="--",
                   label=f"Inflection ({result.inflection_sec/60:.1f} min)")

    # Threshold
    ax.axhline(ALERT_THRESHOLD, color="#EF5350", lw=1, ls=":", label=f"Alert threshold ({ALERT_THRESHOLD})")

    # Baseline band
    bm, bs = result.baseline_mean, result.baseline_std
    ax.axhspan(bm - bs, bm + bs, color="#4CAF50", alpha=0.15, label="Baseline ±1σ")

    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Fatigue score")
    ax.set_title("FrontalGuard — Trajectory Engine test (synthetic)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig("outputs/plots/trajectory_test.png", dpi=150)
    print("Saved: outputs/plots/trajectory_test.png")
    plt.show()
