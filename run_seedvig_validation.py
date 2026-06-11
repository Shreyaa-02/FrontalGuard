# run_seedvig_validation.py
import numpy as np
import scipy.io as sio
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler

FOREHEAD_DIR = Path("data/seed_vig/SEED-VIG/Forehead_EEG/EEG_Feature_5Bands")
PERCLOS_DIR  = Path("data/seed_vig/SEED-VIG/perclos_labels")

# Load global model trained on Cao
payload = joblib.load("data/processed/global_model.pkl")
model   = payload["model"]
scaler  = payload["scaler"]

all_r, all_mae = [], []

for mat_file in sorted(FOREHEAD_DIR.glob("*.mat")):
    name = mat_file.stem
    lab_file = PERCLOS_DIR / mat_file.name

    if not lab_file.exists():
        continue

    fh      = sio.loadmat(str(mat_file))
    lab     = sio.loadmat(str(lab_file))

    de      = fh["de_movingAve"]        # (4, 885, 5)
    perclos = lab["perclos"].flatten()   # (885,)

    # Build feature vector matching Cao training features:
    # theta_alpha_ratio, frontal_alpha_asymmetry, beta_suppression,
    # spectral_entropy, alpha_power_fp1, alpha_power_fp2, theta_power_fz
    # Band indices: 0=delta,1=theta,2=alpha,3=beta,4=gamma
    # Channel indices: 0=Fp1, 1=Fpz, 2=Fp2, 3=Fz

    fp1_theta = de[0, :, 1]
    fp1_alpha = de[0, :, 2]
    fp2_alpha = de[2, :, 2]
    fz_theta  = de[3, :, 1]
    fz_alpha  = de[3, :, 2]
    fz_beta   = de[3, :, 3]

    theta_alpha_ratio       = (fp1_theta + fz_theta) / (fp1_alpha + fz_alpha + 1e-10)
    frontal_alpha_asymmetry = fp2_alpha - fp1_alpha
    beta_suppression        = 1 - fz_beta / (fz_alpha + fz_beta + 1e-10)
    # Use gamma/total power ratio as entropy proxy from DE features
    total_de = de[:, :, :].sum(axis=2)  # sum across bands
    gamma_de = de[:, :, 4]               # gamma band
    spectral_entropy = (gamma_de.mean(axis=0) / (total_de.mean(axis=0) + 1e-10))
    alpha_power_fp1         = fp1_alpha
    alpha_power_fp2         = fp2_alpha
    theta_power_fz          = fz_theta

    X = np.column_stack([
        theta_alpha_ratio, frontal_alpha_asymmetry, beta_suppression,
        spectral_entropy, alpha_power_fp1, alpha_power_fp2, theta_power_fz
    ]).astype(np.float32)
    from sklearn.preprocessing import MinMaxScaler
    session_scaler = MinMaxScaler()
    X = session_scaler.fit_transform(X)
    # Predict
    X_sc   = scaler.transform(X)
    y_pred = model.predict(X_sc)
    y_true = perclos

    r   = np.corrcoef(y_true, y_pred)[0, 1]
    mae = np.mean(np.abs(y_true - y_pred))
    all_r.append(r)
    all_mae.append(mae)
    print(f"  {name}: r={r:.3f}, MAE={mae:.4f}")

all_r.append(float(r))
all_mae.append(float(mae))

# Remove nan sessions (constant PERCLOS = no variance = undefined correlation)
# Remove nan sessions (constant PERCLOS = no variance = undefined correlation)
all_r   = np.array(all_r, dtype=float)
all_mae = np.array(all_mae, dtype=float)
valid = ~np.isnan(all_r)
valid_r   = all_r[valid]
valid_mae = all_mae[valid]

print(f"\nSEED-VIG Validation — {len(all_r)} sessions total, {valid.sum()} valid")
print(f"Mean Pearson r : {np.mean(valid_r):.3f} ± {np.std(valid_r):.3f}")
print(f"Mean MAE       : {np.mean(valid_mae):.4f} ± {np.std(valid_mae):.4f}")
print(f"\nPer-session breakdown:")
print(f"  Positive r (model works) : {(valid_r > 0).sum()} sessions")
print(f"  Negative r (model fails) : {(valid_r < 0).sum()} sessions")
print(f"  Best session r           : {valid_r.max():.3f}")
print(f"  Worst session r          : {valid_r.min():.3f}")
import json
from pathlib import Path

session_list = []
for name, r, mae in zip(
    [f.stem for f in sorted(FOREHEAD_DIR.glob("*.mat"))],
    all_r.tolist(),
    all_mae.tolist()
):
    session_list.append({"name": name, "pearson_r": round(r, 4) if not np.isnan(r) else None, "mae": round(mae, 4)})

valid_rs = all_r[~np.isnan(all_r)]
output = {
    "sessions":       [s for s in session_list if s["pearson_r"] is not None],
    "mean_pearson_r": round(float(np.mean(valid_rs)), 4),
    "mean_mae":       round(float(np.mean(all_mae[~np.isnan(all_r)])), 4),
    "n_total":        int(len(all_r)),
    "n_valid":        int((~np.isnan(all_r)).sum()),
    "n_positive":     int((valid_rs > 0).sum()),
}
Path("outputs/reports").mkdir(exist_ok=True)
with open("outputs/reports/seedvig_results.json", "w") as f:
    json.dump(output, f, indent=2)
print("Saved: outputs/reports/seedvig_results.json")