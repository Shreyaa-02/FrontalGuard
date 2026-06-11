# main.py — FrontalGuard Full Pipeline
# Usage: python main.py --subject 1
#        python main.py --demo           (runs on synthetic data)
#        python main.py --all            (processes all subjects in data/raw/)

import argparse
import numpy as np
import pickle
import os
from pathlib import Path
from loguru import logger

from config import DATA_PROCESSED, OUTPUTS_PLOTS
from src.loaders.Cao_loader import load_subject, list_available_subjects
from src.features.extractor import extract_rolling_features
from src.models.fatigue_regressor import train_and_evaluate
from src.trajectory.engine import analyse_trajectory
from src.reports.session_report import generate_report


# ─── Single Subject Pipeline ─────────────────────────────────────────────────

def run_subject(subject_id: int, save: bool = True):
    """End-to-end pipeline for one SEED-VIG subject."""
    logger.info(f"\n{'='*60}")
    logger.info(f"FrontalGuard — Subject {subject_id}")
    logger.info(f"{'='*60}")

    # ── Step 1: Load
    sub_data = load_subject(subject_id)
    eeg_frontal = sub_data["eeg_frontal"]   # (3, n_samples)
    perclos     = sub_data["perclos"]        # (n_epochs,)

    # ── Step 2: Rolling window feature extraction
    X, y, t_centres, feature_names = extract_rolling_features(
    eeg_frontal, perclos,
    subject_id=subject_id,
    perclos_times=sub_data["perclos_times"]
)

    # ── Step 3: Train XGBoost + evaluate
    regressor, cv_metrics = train_and_evaluate(
        X, y, feature_names, subject_id=subject_id, save_model=save
    )
    logger.info(f"CV Pearson r: {cv_metrics['pearson_r']:.3f} ± {cv_metrics['pearson_r_std']:.3f}")

    # ── Step 4: Predict full-session scores
    raw_scores = regressor.predict(X)   # (n_windows,) in [0,1]

    # ── Step 5: Trajectory analysis
    result = analyse_trajectory(raw_scores, t_centres, subject_id=subject_id)

        # ── Step 6: Prepare session data
    if save:
        os.makedirs(DATA_PROCESSED, exist_ok=True)

        session_payload = {
            "t": t_centres.tolist(),
            "raw_scores": raw_scores.tolist(),
            "smoothed_scores": result.smoothed_scores.tolist(),
            "features": X.tolist(),
            "feature_names": feature_names,
            "subject_id": subject_id,
            "cv_metrics": cv_metrics,
            "aes": result.aes,
            "stability_index": result.stability_index,
        }

        # ── Step 7: SHAP explainability
        try:
            from src.explainability.shap_explainer import run_shap_for_session

            shap_results = run_shap_for_session(
                X,
                t_centres,
                feature_names,
                subject_id=subject_id,
                save=save
            )

            session_payload["shap_importance"] = (
                shap_results["importance"]
            )

            session_payload["shap_values"] = (
                shap_results["shap_values"].tolist()
            )

            logger.success(
                f"SHAP complete — top feature: "
                f"{list(shap_results['importance'].keys())[0]}"
            )

        except Exception as e:
            logger.warning(f"SHAP skipped: {e}")

        # ── Save session pickle
        pkl_path = os.path.join(
            DATA_PROCESSED,
            f"session_sub{subject_id:02d}.pkl"
        )

        with open(pkl_path, "wb") as f:
            pickle.dump(session_payload, f)

        logger.info(f"Session data saved: {pkl_path}")

    # ── Step 8: Generate PDF report
    report_path = generate_report(result)
    logger.success(f"Report: {report_path}")

    print(f"\n{result.summary()}") 

    return result


# ─── Demo Mode (no SEED-VIG required) ────────────────────────────────────────

def run_demo():
    """Run pipeline on synthetic data — no dataset required."""
    from src.trajectory.engine import smooth_trajectory

    logger.info("Running in DEMO mode (synthetic data)")
    np.random.seed(42)

    n = 100
    t = np.linspace(0, 3000, n)   # 50 min

    # Realistic synthetic fatigue: stable baseline → inflection → degradation
    raw = (
        0.12
        + 0.0001 * t
        + 0.00000015 * t**2
        + 0.04 * np.random.randn(n)
    ).clip(0, 1).astype(np.float32)

    result = analyse_trajectory(raw, t, subject_id=0)
    report_path = generate_report(result)

    print(f"\n{result.summary()}")
    print(f"\nDemo report: {report_path}")
    print(f"\nTo launch dashboard: python src/dashboard/app.py")
    return result


# ─── Entry Point ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="FrontalGuard — Cognitive Fatigue Trajectory Monitor")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--subject", type=int, help="Run pipeline for one subject ID")
    group.add_argument("--all",     action="store_true", help="Process all available subjects")
    group.add_argument("--demo",    action="store_true", help="Run on synthetic data (no dataset needed)")
    parser.add_argument("--no-save", action="store_true", help="Don't save model or processed data")

    args = parser.parse_args()

    if args.demo:
        run_demo()

    elif args.subject:
        run_subject(args.subject, save=not args.no_save)

    elif args.all:
        available = list_available_subjects()
        if not available:
            print("No subject files found in data/raw/. Place SEED-VIG .mat files there.")
            return
        for sid in available:
            try:
                run_subject(sid, save=not args.no_save)
            except Exception as e:
                logger.error(f"Subject {sid} failed: {e}")
                continue

    print(f"\nDone. Launch dashboard with: python src/dashboard/app.py")


if __name__ == "__main__":
    main()
