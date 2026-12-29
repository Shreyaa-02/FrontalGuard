# config.py — FrontalGuard Central Configuration
# All hyperparameters in one place. Change here, propagates everywhere.

import os

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED = os.path.join(BASE_DIR, "data", "processed")
OUTPUTS_PLOTS = os.path.join(BASE_DIR, "outputs", "plots")
OUTPUTS_REPORTS = os.path.join(BASE_DIR, "outputs", "reports")

# ─── EEG Acquisition ─────────────────────────────────────────────────────────
SFREQ = 500          # Cao et al. sampling rate (Hz)
CHANNELS = ["FP1", "FP2", "FZ"]
CHANNEL_INDICES = {"FP1": 0, "FP2": 1, "FZ": 4}
# ─── Frequency Bands (Hz) ─────────────────────────────────────────────────────
BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30),
    "gamma": (30, 45),
}

# ─── Rolling Window Parameters ───────────────────────────────────────────────
WINDOW_SEC = 30        # Window length in seconds
STEP_SEC = 15          # Step size in seconds (50% overlap)
WINDOW_SAMPLES = int(WINDOW_SEC * SFREQ)   # 15000 samples
STEP_SAMPLES = int(STEP_SEC * SFREQ)       # 7500 samples

# ─── Feature Extraction ───────────────────────────────────────────────────────
# Which features to compute per window
FEATURES = [
    "theta_alpha_ratio",      # Fp1, Fp2, Fz (primary fatigue marker)
    "frontal_alpha_asymmetry",# Fp2 - Fp1 alpha power (ln)
    "beta_suppression",       # 1 - beta / (alpha + beta) at Fz
    "spectral_entropy",       # Per channel, averaged
    "alpha_power_fp1",        # Raw alpha power Fp1
    "alpha_power_fp2",        # Raw alpha power Fp2
    "theta_power_fz",         # Raw theta power Fz
]

# ─── Fatigue Estimator (XGBoost) ─────────────────────────────────────────────
XGBOOST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
}
TRAIN_TEST_SPLIT = 0.2   # Hold out last 20% of windows (temporal split, not random)
CV_FOLDS = 5             # For cross-validation during model evaluation

# ─── Trajectory Engine ───────────────────────────────────────────────────────
SMOOTHING_WINDOW = 5          # Savitzky-Golay window length (in number of rolling windows)
SMOOTHING_POLY = 2            # Savitzky-Golay polynomial order
ALERT_THRESHOLD = 0.65        # Fatigue score above this = alert zone (0-1 scale)
BASELINE_WINDOWS = 10         # First N windows used to establish personal baseline
DEGRADATION_PERCENTILE = 90   # Flag if score exceeds this percentile of session
ALERT_MIN_DURATION_SEC = 30  
# ─── Dashboard ────────────────────────────────────────────────────────────────
DASH_PORT = 8050
DASH_DEBUG = True
DASH_HOST = "0.0.0.0"

# ─── Report ───────────────────────────────────────────────────────────────────
REPORT_DPI = 150       # Plot resolution in saved reports
REPORT_FORMAT = "pdf"  # "pdf" or "html"
RISK_TIERS = {
    "low":      (0.0,  0.35),
    "moderate": (0.35, 0.55),
    "high":     (0.55, 0.75),
    "critical": (0.75, 1.0),
}

RISK_COLORS = {
    "low":      "#3FB950",
    "moderate": "#D29922",
    "high":     "#FFA657",
    "critical": "#F85149",
}

   # or wherever your models are saved