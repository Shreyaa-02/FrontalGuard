# src/models/fatigue_regressor.py
# Week 2 — XGBoost regressor: feature vector → fatigue score
# Trained on PERCLOS labels, evaluated with Pearson r, MAE, RMSE

import numpy as np
import joblib
import os
from pathlib import Path
from loguru import logger

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import xgboost as xgb

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import XGBOOST_PARAMS, TRAIN_TEST_SPLIT, CV_FOLDS, DATA_PROCESSED


# ─── Model Class ─────────────────────────────────────────────────────────────

class FatigueRegressor:
    """
    XGBoost-based fatigue regressor.
    Input  : feature matrix X (n_windows, n_features)
    Output : fatigue scores   (n_windows,) in [0, 1] range
    Labels : PERCLOS values   (n_windows,)
    """

    def __init__(self, params: dict = None):
        self.params = params or XGBOOST_PARAMS
        self.model = xgb.XGBRegressor(**self.params)
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str] = None):
        """
        Train on full data (used after cross-validation confirms performance).
        Uses a TEMPORAL train/test split — not random — to respect time ordering.
        """
        self.feature_names = feature_names
        n = len(y)
        split_idx = int(n * (1 - TRAIN_TEST_SPLIT))

        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Scale features
        X_train_sc = self.scaler.fit_transform(X_train)
        X_test_sc  = self.scaler.transform(X_test)

        logger.info(f"Training XGBoost — train={len(y_train)}, test={len(y_test)}")

        self.model.fit(
            X_train_sc, y_train,
            eval_set=[(X_test_sc, y_test)],
            verbose=False,
        )

        self.is_fitted = True

        # Report test metrics
        y_pred = self.model.predict(X_test_sc)
        metrics = self._compute_metrics(y_test, y_pred)
        logger.success(
            f"Test set — MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}, "
            f"Pearson r={metrics['pearson_r']:.4f}"
        )
        return metrics

    def cross_validate(self, X: np.ndarray, y: np.ndarray) -> dict:
        """
        Time-series K-fold cross-validation.
        Preserves temporal order — no shuffle.
        """
        kf = KFold(n_splits=CV_FOLDS, shuffle=False)
        fold_metrics = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]

            scaler = StandardScaler()
            X_tr_sc  = scaler.fit_transform(X_tr)
            X_val_sc = scaler.transform(X_val)

            model = xgb.XGBRegressor(**self.params)
            model.fit(X_tr_sc, y_tr, verbose=False)

            y_pred = model.predict(X_val_sc)
            m = self._compute_metrics(y_val, y_pred)
            fold_metrics.append(m)
            logger.debug(f"  Fold {fold+1}/{CV_FOLDS} — r={m['pearson_r']:.3f}, MAE={m['mae']:.4f}")

        # Aggregate
        avg = {k: float(np.mean([fm[k] for fm in fold_metrics])) for k in fold_metrics[0]}
        std = {f"{k}_std": float(np.std([fm[k] for fm in fold_metrics])) for k in fold_metrics[0]}
        result = {**avg, **std}

        logger.success(
            f"Cross-validation ({CV_FOLDS}-fold) — "
            f"r={result['pearson_r']:.3f}±{result['pearson_r_std']:.3f}, "
            f"MAE={result['mae']:.4f}±{result['mae_std']:.4f}"
        )
        return result

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict fatigue scores for new windows.
        Returns values clipped to [0, 1].
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call .fit() first.")
        X_sc = self.scaler.transform(X)
        preds = self.model.predict(X_sc)
        return np.clip(preds, 0.0, 1.0)

    def feature_importance(self) -> dict:
        """Return feature importances as a sorted dict."""
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted.")
        importances = self.model.feature_importances_
        if self.feature_names:
            return dict(sorted(
                zip(self.feature_names, importances),
                key=lambda x: x[1], reverse=True
            ))
        return {f"f{i}": v for i, v in enumerate(importances)}

    def save(self, path: str):
        """Save model + scaler to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"model": self.model, "scaler": self.scaler,
                     "feature_names": self.feature_names}, path)
        logger.info(f"Model saved: {path}")

    @classmethod
    def load(cls, path: str) -> "FatigueRegressor":
        """Load saved model from disk."""
        payload = joblib.load(path)
        instance = cls()
        instance.model = payload["model"]
        instance.scaler = payload["scaler"]
        instance.feature_names = payload.get("feature_names")
        instance.is_fitted = True
        logger.info(f"Model loaded: {path}")
        return instance

    @staticmethod
    def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        mae  = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        corr = np.corrcoef(y_true, y_pred)[0, 1] if len(y_true) > 1 else 0.0
        return {"mae": mae, "rmse": rmse, "pearson_r": corr}


# ─── Training Utility ─────────────────────────────────────────────────────────

def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    subject_id: int,
    save_model: bool = True,
) -> tuple[FatigueRegressor, dict]:
    """
    Full training loop for one subject:
    1. Cross-validate to get reliable metrics
    2. Fit on full data
    3. Optionally save

    Returns:
        regressor : fitted FatigueRegressor
        cv_metrics: dict with cross-validation results
    """
    reg = FatigueRegressor()

    logger.info(f"Subject {subject_id} — Running {CV_FOLDS}-fold CV...")
    cv_metrics = reg.cross_validate(X, y)

    logger.info(f"Subject {subject_id} — Fitting final model on full data...")
    reg.fit(X, y, feature_names=feature_names)

    if save_model:
        save_path = os.path.join(DATA_PROCESSED, f"model_sub{subject_id:02d}.pkl")
        reg.save(save_path)

    return reg, cv_metrics


# ─── Quick Test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Synthetic test
    np.random.seed(42)
    n = 200
    t = np.linspace(0, 1, n)

    # Simulate: fatigue rises over session with noise
    true_fatigue = 0.1 + 0.5 * t + 0.05 * np.random.randn(n)
    # Features correlated with fatigue + noise
    X = np.column_stack([
        true_fatigue + 0.1 * np.random.randn(n),   # theta/alpha proxy
        -0.3 * t + 0.05 * np.random.randn(n),      # alpha asymmetry proxy
        0.2 + 0.3 * t + 0.05 * np.random.randn(n), # beta suppression proxy
        np.random.randn(n) * 0.1,                   # spectral entropy (noise)
    ]).astype(np.float32)
    y = true_fatigue.astype(np.float32)
    feature_names = ["theta_alpha_ratio", "frontal_alpha_asymmetry",
                     "beta_suppression", "spectral_entropy"]

    reg, cv = train_and_evaluate(X, y, feature_names, subject_id=99, save_model=False)

    print(f"\nCV Pearson r  : {cv['pearson_r']:.3f} ± {cv['pearson_r_std']:.3f}")
    print(f"CV MAE        : {cv['mae']:.4f} ± {cv['mae_std']:.4f}")
    print(f"\nFeature importance: {reg.feature_importance()}")

    # Plot pred vs true
    preds = reg.predict(X)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t, y, label="True PERCLOS", lw=1.5, alpha=0.8)
    ax.plot(t, preds, label="XGBoost prediction", lw=1.5, ls="--")
    ax.legend()
    ax.set_xlabel("Normalised time")
    ax.set_ylabel("Fatigue score")
    ax.set_title("FatigueRegressor — synthetic test")
    plt.tight_layout()
    plt.savefig("outputs/plots/model_synthetic_test.png", dpi=150)
    print("Saved: outputs/plots/model_synthetic_test.png")
    plt.show()


def train_loso(X_all, y_all, subject_ids, feature_names):
    """
    Leave-One-Subject-Out cross-validation.
    For each subject: train on all others, test on them.
    """
    unique_subjects = np.unique(subject_ids)
    loso_results = []

    for test_sub in unique_subjects:
        train_mask = subject_ids != test_sub
        test_mask  = subject_ids == test_sub

        X_train, X_test = X_all[train_mask], X_all[test_mask]
        y_train, y_test = y_all[train_mask], y_all[test_mask]

        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc  = scaler.transform(X_test)

        model = xgb.XGBRegressor(**XGBOOST_PARAMS)
        model.fit(X_train_sc, y_train, verbose=False)

        y_pred = model.predict(X_test_sc)
        r   = np.corrcoef(y_test, y_pred)[0, 1]
        mae = float(np.mean(np.abs(y_test - y_pred)))

        loso_results.append({
            "subject":   int(test_sub),
            "pearson_r": round(float(r), 4),
            "mae":       round(mae, 4),
            "n_windows": int(test_mask.sum())
        })
        logger.info(f"  LOSO Sub{int(test_sub)} — r={r:.3f}, MAE={mae:.4f}")

    mean_r   = float(np.mean([x["pearson_r"] for x in loso_results]))
    mean_mae = float(np.mean([x["mae"] for x in loso_results]))
    logger.success(f"LOSO complete — Mean r={mean_r:.3f}, MAE={mean_mae:.4f}")

    return loso_results, mean_r, mean_mae