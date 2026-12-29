# FrontalGuard
### Cognitive Fatigue Trajectory Monitor — Frontal EEG Analytics

[![Tests](https://github.com/Shreyaa-02/FrontalGuard/actions/workflows/tests.yml/badge.svg)](https://github.com/Shreyaa-02/FrontalGuard/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.9-blue)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![Datasets](https://img.shields.io/badge/Datasets-Cao%20%2B%20SEED--VIG-green)
![Channels](https://img.shields.io/badge/EEG-Fp1%20·%20Fp2%20·%20Fz-purple)

Most EEG fatigue systems output a single score. FrontalGuard outputs a **trajectory** — showing when vigilance degraded, how deeply it fell, and how well it recovered.

Built on 3 frontal channels (Fp1, Fp2, Fz) deployable on BrainLink 2ch or BrainBit 3ch wearables.

---

## Demo 

[📹 FrontalGuard Demo Video](images/FrontalGuard_Demo.mp4)

## Dashboard

![FrontalGuard Demo](images/FrontalGuard.gif)


| Session Monitor | SHAP Explainability | Cross-Dataset Validation |
|---|---|---|
| Fatigue trajectory, alert episodes, onset detection | Feature attribution per prediction | Zero-shot test on SEED-VIG |

---

## Results

### Training — Cao et al. Sustained-Attention Driving EEG
| Metric | Value |
|--------|-------|
| Recordings | 13, one per subject ID (12 unique, see data note) |
| Total windows | 3,767 |
| Validation method | Leave-One-Subject-Out (LOSO) |
| Mean Pearson r | 0.199 |
| Mean MAE | 0.184 |
| Mean Pearson r without the duplicated recording | 0.082 (12 recordings, MAE 0.194) |

> **Data note:** two files in the public dataset, `s04_051130m` and `s05_051120m`, contain identical EEG. When one is held out, the model has already seen the same signal in the other, which inflates the LOSO score. With `s05_051120m` removed, mean r falls from 0.199 to 0.082, so predicting fatigue for a new person within this dataset is still weak.

### Validation — SEED-VIG Vigilance EEG (Zero-Shot, Independent Lab)
| Metric | Value |
|--------|-------|
| Sessions | 23 |
| Validation method | Zero-shot (no SEED-VIG training data; features min-max scaled within each session) |
| Mean Pearson r | **0.448 ± 0.189** |
| Sessions with positive correlation | **23 / 23** |
| Best session r | 0.695 |

> Model trained on reaction-time labels from Cao et al. and tested on PERCLOS labels from a separate laboratory. Retrained without the duplicated Cao recording, the result is similar: mean r = 0.438, 23 / 23 positive.

**Extra checks** (run separately, script not in this repo)
- Time-shifting the predictions 2,000 times gave a highest mean r of 0.11, so the result is unlikely to be chance.
- After removing the linear trend over each session, mean r is 0.42, so it is not only time-on-task.
- One input alone, the gamma/total ratio used in place of spectral entropy, reaches mean r = -0.54. That is stronger in magnitude than the full model.

This is a proof of concept. An earlier version of this README reported 24 sessions and r = 0.451 because the script counted the last session twice.

---

## Architecture

```mermaid
flowchart TD
    A[Preprocessed Cao EEG<br/>Fp1, Fp2, Fz]
    C[Rolling Windows<br/>30 s, 15 s step]
    D[Feature Extraction<br/>7 EEG Features]
    E[XGBoost Regressor]
    F[Savitzky-Golay Smoothing]
    G[Fatigue Analytics<br/>Onset • Alert Zones • AES • Stability]
    H[SHAP Explainability<br/>Dashboard • PDF Report]

    A --> C --> D --> E --> F --> G --> H
```
---

## Features

| Feature | Formula | Physiological Basis |
|---------|---------|-------------------|
| θ/α Ratio | P_theta / P_alpha | Primary fatigue marker — rises with drowsiness |
| Frontal α Asymmetry | ln(α_Fp2) − ln(α_Fp1) | Emotional/arousal asymmetry between hemispheres |
| β Suppression | 1 − β/(α+β) at Fz | Reduced cognitive engagement |
| Spectral Entropy | −Σ p(f) log₂p(f) | Signal irregularity — changes with fatigue stage |
| α Power Fp1/Fp2 | ∫PSD(8–13 Hz) | Relaxation state — increases during drowsiness |
| θ Power Fz | ∫PSD(4–8 Hz) | Frontal midline theta — strongest fatigue signal |

---

## Metrics

**Fatigue Score [0–1]** — XGBoost prediction from 7 EEG features. Trained on reaction-time labels from Cao driving EEG.

**Fatigue Onset** — First window exceeding personal baseline + 1σ for ≥3 consecutive windows (post warm-up). Earlier onset = higher risk.

**Attention Elasticity [0–100]** — Mean recovery slope / drop magnitude across all fatigue peaks. Higher = faster cognitive recovery. *Heuristic metric.*

**Stability Index [0–100]** — 100 × (1 − (σ/μ − 0.2) / 1.3). Based on coefficient of variation of trajectory. Higher = more consistent cognitive state. *Heuristic metric.*

**Alert Zones** — Contiguous segments where fatigue score > threshold (default 0.65). Duration ≥ 30s to filter single-window spikes.

---

## Datasets

**Training — Cao et al. (2019)**
Multi-channel EEG during sustained-attention driving simulation. 27 subjects, ~60–110 min sessions, post-lunch timing. Fatigue label = normalised reaction time to lane deviation events.
Download: https://figshare.com/articles/dataset/Multi-channel_EEG_recordings_during_a_sustained-attention_driving_task_preprocessed_dataset_/7666055

**Validation — SEED-VIG**
Forehead EEG features (4 channels) recorded during simulated driving. 23 sessions of ~2h. Fatigue label = PERCLOS (proportion of eye closure per 8s epoch).
Download: https://bcmi.sjtu.edu.cn/home/seed/seed-vig.html

## Project Structure

```text
frontalguard/
│
├── main.py
├── config.py
├── run_loso.py
├── run_seedvig_validation.py
├── tests/
│
├── src/
│   ├── dashboard/
│   ├── explainability/
│   ├── features/
│   ├── loaders/
│   ├── models/
│   ├── reports/
│   └── trajectory/
│
├── data/
├── outputs/
└── notebooks/
```

## Quickstart

```bash
# 1. Setup
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Place Cao .set/.fdt files in data/raw/
#    Place SEED-VIG in data/seed_vig/SEED-VIG/

# 3. Run pipeline on one subject
python main.py --subject 1

# 4. Run all subjects + train global model
python main.py --all
python run_loso.py

# 5. Cross-dataset validation
python run_seedvig_validation.py

# 6. Launch dashboard
python src/dashboard/app.py
# → http://localhost:8050

# 7. Demo (no dataset needed)
python main.py --demo
```

---

## Testing

```bash
pip install -r requirements-dev.txt
pytest -v
```

19 tests on made-up signals cover the features, model, trajectory, result summary and PDF report. No dataset is needed. [TESTING.md](TESTING.md) explains each one.

---

## Motivation

This project grew out of my CalmSync field work. I collected EEG through the CalmSync app, along with mental-health questionnaires, at 8 coal mine sites (~335 sessions) and later in a hospital psychiatry setting. Seeing mine workers about to start high-risk shifts raised a question existing tools couldn't answer well: not just *whether* someone is fatigued, but *when* it started, *how fast* it progressed and *how well* they recover. The long-term aim is a pre-shift check that flags fatigue risk before a worker goes underground.

FrontalGuard is the scientific foundation for that question.

---

## Limitations

- Fatigue scores are estimates from EEG band-power features — not ground-truth neural fatigue measurements
- Attention Elasticity and Stability Index are heuristic metrics, not clinically validated
- Alert threshold (0.65) is empirically chosen, not clinically justified
- No real-time streaming capability yet
- Within-dataset performance on a new person is weak (LOSO r = 0.199, or 0.082 without the duplicated recording)
- Features are not identical across the two datasets: SEED-VIG provides band features, so spectral entropy is approximated by a gamma/total ratio
- The code treats the SEED-VIG forehead channels as Fp1, Fpz, Fp2 and Fz; this mapping is an assumption
- **Known issue:** the Cao EEG is loaded in volts, so most band powers fall below a safety floor and two of the seven features (frontal α asymmetry and β suppression) are constant on most training windows. Converting to microvolts leaves LOSO almost unchanged (r = 0.200) but lowers SEED-VIG to r = 0.382, 21 / 23 positive. Details in [TESTING.md](TESTING.md)
- Tested on two datasets only

---

## Future Work

- Compute the same features on both datasets, and compare the model against single-feature baselines
- SHAP per-window feature attribution in PDF report
- Personalised baseline adaptation (first-session calibration)
- Longitudinal multi-session tracking
- Validation against KSS / SSS self-report scales
- Real-time streaming pipeline for wearable EEG
- Pre-shift readiness screening mode

---

## References

Cao, Z. et al. (2019). Multi-channel EEG recordings during a sustained-attention driving task. *Scientific Data*, 6, 19.

Zheng, W.-L. & Lu, B.-L. (2017). A multimodal approach to estimating vigilance using EEG and forehead EOG. *Journal of Neural Engineering*, 14(2), 026017.

Lundberg, S. & Lee, S.I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.

---

*Built by Shreya Chopra — Biomedical Engineer, EEG field deployment specialist.*
