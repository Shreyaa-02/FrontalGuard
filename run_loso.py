


# run_loso.py — pool all subjects, run LOSO, save global model
import numpy as np
import pickle
import json
from pathlib import Path
from src.loaders.Cao_loader import list_available_subjects, load_subject
from src.features.extractor import extract_rolling_features
from src.models.fatigue_regressor import train_loso, FatigueRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import joblib

all_X, all_y, all_sids = [], [], []

available = list_available_subjects()
print(f"Found {len(available)} sessions")

for sid in available:
    sub = load_subject(sid)
    X, y, t, feat_names = extract_rolling_features(
        sub["eeg_frontal"], sub["perclos"],
        subject_id=sid,
        perclos_times=sub["perclos_times"]
    )
    all_X.append(X)
    all_y.append(y)
    all_sids.append(np.full(len(y), sid))
    print(f"Subject {sid} loaded: {X.shape}")

all_X    = np.vstack(all_X)
all_y    = np.concatenate(all_y)
all_sids = np.concatenate(all_sids)

print(f"\nTotal windows: {len(all_y)}")
print(f"Subjects: {np.unique(all_sids)}")

# LOSO cross-validation
loso_results, mean_r, mean_mae = train_loso(
    all_X, all_y, all_sids, feat_names
)

# Save results
Path("outputs/reports").mkdir(exist_ok=True)
with open("outputs/reports/loso_results.json", "w") as f:
    json.dump({
        "loso_per_subject": loso_results,
        "mean_pearson_r": round(float(mean_r), 4),
        "mean_mae": round(float(mean_mae), 4),
        "n_subjects": len(available),
        "total_windows": int(len(all_y))
    }, f, indent=2)

# Train final global model on ALL data
scaler = StandardScaler()
X_sc = scaler.fit_transform(all_X)
global_model = xgb.XGBRegressor(n_estimators=300, max_depth=4,
                                  learning_rate=0.05, random_state=42)
global_model.fit(X_sc, all_y, verbose=False)
joblib.dump({"model": global_model, "scaler": scaler,
             "feature_names": feat_names},
            "data/processed/global_model.pkl")

print(f"\nLOSO Mean Pearson r : {mean_r:.3f}")
print(f"LOSO Mean MAE       : {mean_mae:.4f}")
print(f"Global model saved  : data/processed/global_model.pkl")
print(f"Results saved       : outputs/reports/loso_results.json")