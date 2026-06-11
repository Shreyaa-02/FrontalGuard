# src/explainability/shap_explainer.py
"""
SHAP-based explainability for FrontalGuard fatigue predictions.

Uses TreeExplainer (exact, fast) since XGBoost is a tree ensemble.

Outputs:
  - Global feature importance (mean |SHAP| across all windows)
  - Per-window SHAP values (which features drove each prediction)
  - Waterfall plot for single window explanation
  - Summary beeswarm plot across all windows
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import shap
from pathlib import Path
from loguru import logger
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import OUTPUTS_PLOTS, DATA_PROCESSED

FEATURE_LABELS = {
    "theta_alpha_ratio":       "θ/α Ratio",
    "frontal_alpha_asymmetry": "Frontal α Asymmetry",
    "beta_suppression":        "β Suppression",
    "spectral_entropy":        "Spectral Entropy",
    "alpha_power_fp1":         "α Power — Fp1",
    "alpha_power_fp2":         "α Power — Fp2",
    "theta_power_fz":          "θ Power — Fz",
}

C_BG   = "#0D1117"
C_CARD = "#161B22"
C_BLUE = "#58A6FF"
C_RED  = "#F85149"
C_TEXT = "#E6EDF3"
C_MUTED= "#8B949E"


def load_global_model():
    """Load the global model trained on all subjects."""
    path = path = Path(DATA_PROCESSED) / "global_model.pkl"
    if not path.exists():
        raise FileNotFoundError(
            "Global model not found. Run python run_loso.py first."
        )
    payload = joblib.load(path)
    return payload["model"], payload["scaler"], payload["feature_names"]


def compute_shap_values(model, scaler, X: np.ndarray,
                         feature_names: list) -> tuple:
    """
    Compute SHAP values using TreeExplainer.

    Returns:
        shap_values : np.ndarray (n_windows, n_features)
        explainer   : shap.TreeExplainer
    """
    logger.info(f"Computing SHAP values for {len(X)} windows...")
    X_sc = scaler.transform(X)
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sc)
    logger.success(f"SHAP values computed — shape: {shap_values.shape}")
    return shap_values, explainer


def global_feature_importance(shap_values: np.ndarray,
                               feature_names: list) -> dict:
    """
    Mean absolute SHAP value per feature = global importance.
    Returns sorted dict {feature_name: mean_abs_shap}.
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    labels   = [FEATURE_LABELS.get(f, f) for f in feature_names]
    importance = dict(sorted(
        zip(labels, mean_abs.tolist()),
        key=lambda x: x[1], reverse=True
    ))
    return importance


def plot_shap_bar(shap_values: np.ndarray, feature_names: list,
                  save_path: str = None) -> plt.Figure:
    """
    Horizontal bar chart of mean |SHAP| per feature.
    This is your global feature importance plot.
    """
    importance = global_feature_importance(shap_values, feature_names)
    labels = list(importance.keys())
    values = list(importance.values())

    # Sort ascending for horizontal bar
    order  = np.argsort(values)
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_CARD)

    colors_bar = [C_BLUE if v < max(values) * 0.5 else C_RED for v in values]
    bars = ax.barh(labels, values, color=colors_bar,
                   edgecolor="none", height=0.6)

    for bar, val in zip(bars, values):
        ax.text(val + max(values) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", ha="left",
                color=C_TEXT, fontsize=8)

    ax.set_xlabel("Mean |SHAP value| — Impact on fatigue prediction",
                  color=C_MUTED, fontsize=9)
    ax.set_title("Global Feature Importance (SHAP)",
                 color=C_TEXT, fontsize=11, pad=10, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_color("#30363D")
    ax.tick_params(colors=C_TEXT, labelsize=9)
    ax.set_xlim(0, max(values) * 1.2)
    ax.grid(axis="x", color="#30363D", lw=0.5, alpha=0.6)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        logger.info(f"Saved SHAP bar plot: {save_path}")
    return fig


def plot_shap_trajectory(shap_values: np.ndarray, t: np.ndarray,
                          feature_names: list,
                          save_path: str = None) -> plt.Figure:
    """
    SHAP values over time — shows which features drove fatigue
    at each point in the session. This is the key novel plot.
    """
    t_min  = t / 60
    labels = [FEATURE_LABELS.get(f, f) for f in feature_names]
    palette = [C_BLUE, "#3FB950", "#FFA657", "#BC8CFF",
               "#D29922", "#F85149", "#26C6DA"]

    fig, ax = plt.subplots(figsize=(13, 4))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_CARD)

    for i, (label, color) in enumerate(zip(labels, palette)):
        ax.plot(t_min, shap_values[:, i],
                color=color, lw=1.3, label=label, alpha=0.85)

    ax.axhline(0, color="#30363D", lw=1, ls="--")
    ax.set_xlabel("Time (min)", color=C_MUTED, fontsize=9)
    ax.set_ylabel("SHAP value\n(+ pushes fatigue up, − pushes down)",
                  color=C_MUTED, fontsize=8)
    ax.set_title("Feature SHAP Values Over Time",
                 color=C_TEXT, fontsize=10, pad=8, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_color("#30363D")
    ax.tick_params(colors=C_MUTED, labelsize=8)
    ax.grid(color="#30363D", lw=0.4, alpha=0.6)
    ax.legend(loc="upper left", fontsize=7, facecolor=C_CARD,
              labelcolor=C_TEXT, edgecolor="#30363D", ncol=4, framealpha=0.9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        logger.info(f"Saved SHAP trajectory: {save_path}")
    return fig


def plot_shap_waterfall_single(shap_values: np.ndarray,
                                explainer,
                                X_sc: np.ndarray,
                                feature_names: list,
                                window_idx: int,
                                save_path: str = None) -> plt.Figure:
    """
    Waterfall plot explaining one single window prediction.
    Shows exactly how each feature pushed the score up or down.
    """
    labels = [FEATURE_LABELS.get(f, f) for f in feature_names]
    sv     = shap_values[window_idx]
    base   = float(explainer.expected_value)

    # Sort by absolute value
    order  = np.argsort(np.abs(sv))
    labels = [labels[i] for i in order]
    sv     = sv[order]

    cumulative = base + np.cumsum(sv)
    starts     = np.concatenate([[base], cumulative[:-1]])

    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_CARD)

    for i, (start, val, label) in enumerate(zip(starts, sv, labels)):
        color = C_RED if val > 0 else "#3FB950"
        ax.barh(i, val, left=start, color=color,
                edgecolor="none", height=0.6)
        sign  = "+" if val > 0 else ""
        ax.text(start + val + (0.002 if val > 0 else -0.002),
                i, f"{sign}{val:.4f}",
                va="center",
                ha="left" if val > 0 else "right",
                color=C_TEXT, fontsize=8)

    ax.axvline(base, color=C_MUTED, lw=1, ls="--",
               label=f"Base value ({base:.3f})")
    ax.axvline(base + sv.sum(), color=C_BLUE, lw=1.5, ls="-",
               label=f"Prediction ({base + sv.sum():.3f})")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9, color=C_TEXT)
    ax.set_xlabel("SHAP value contribution to fatigue score",
                  color=C_MUTED, fontsize=9)
    ax.set_title(f"Single Window Explanation (Window {window_idx})\n"
                 "Red = pushes fatigue UP · Green = pushes fatigue DOWN",
                 color=C_TEXT, fontsize=10, pad=8)
    for spine in ax.spines.values():
        spine.set_color("#30363D")
    ax.tick_params(colors=C_MUTED, labelsize=8)
    ax.grid(axis="x", color="#30363D", lw=0.4, alpha=0.6)
    ax.legend(fontsize=8, facecolor=C_CARD, labelcolor=C_TEXT,
              edgecolor="#30363D")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        logger.info(f"Saved waterfall plot: {save_path}")
    return fig


def run_shap_for_session(X: np.ndarray, t: np.ndarray,
                          feature_names: list,
                          subject_id: int,
                          save: bool = True) -> dict:
    """
    Full SHAP pipeline for one session.
    Loads global model, computes SHAP, saves all plots.

    Returns dict with shap_values and importance ranking.
    """
    Path(OUTPUTS_PLOTS).mkdir(parents=True, exist_ok=True)

    model, scaler, _ = load_global_model()
    X_sc             = scaler.transform(X)
    shap_values, explainer = compute_shap_values(
        model, scaler, X, feature_names
    )

    importance = global_feature_importance(shap_values, feature_names)

    logger.info("\nFeature Importance (SHAP):")
    for feat, val in importance.items():
        logger.info(f"  {feat:<35} {val:.5f}")

    results = {
        "shap_values":  shap_values,
        "explainer":    explainer,
        "X_sc":         X_sc,
        "importance":   importance,
        "feature_names":feature_names,
        "t":            t,
        "subject_id":   subject_id,
    }

    if save:
        prefix = f"outputs/plots/shap_sub{subject_id:02d}"
        plot_shap_bar(shap_values, feature_names,
                      save_path=f"{prefix}_bar.png")
        plot_shap_trajectory(shap_values, t, feature_names,
                              save_path=f"{prefix}_trajectory.png")

        # Waterfall for highest-fatigue window
        smoothed_approx = model.predict(X_sc)
        peak_window     = int(np.argmax(smoothed_approx))
        plot_shap_waterfall_single(
            shap_values, explainer, X_sc, feature_names,
            window_idx=peak_window,
            save_path=f"{prefix}_waterfall_peak.png"
        )
        logger.success(
            f"SHAP plots saved to outputs/plots/shap_sub{subject_id:02d}_*.png"
        )

    return results