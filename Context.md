# FrontalGuard — Development Context

## Current State (June 2026)
Fully working end-to-end pipeline. All major features implemented.

## What's done
- [x] Cao loader (EEGLAB .set format, RT labels)
- [x] Rolling window feature extraction (7 features)
- [x] XGBoost regressor + LOSO CV (r=0.200; 0.095 without the duplicated recording)
- [x] SEED-VIG zero-shot validation (r=0.382, 21/23 positive)
- [x] Trajectory engine (onset, alert zones, AES, stability)
- [x] SHAP explainability (TreeExplainer, bar + trajectory plots)
- [x] Plotly Dash dashboard (3 tabs)
- [x] PDF report generator (ReportLab, 2 pages)
- [x] GitHub README

## Key numbers to know
- Training: 13 Cao recordings, 3767 windows, LOSO r=0.200
- Data note: s04_051130m and s05_051120m contain identical EEG; without s05, LOSO r=0.095
- Validation: 23 SEED-VIG sessions, zero-shot r=0.382, 21/23 positive (0.302, 19/23 retrained without the duplicate)
- Unit fix (Dec 2026): Cao EEG is now converted from volts to microvolts; before the fix SEED-VIG r was 0.448
- Beta suppression alone (r=0.42) and the gamma/total ratio alone (r=-0.54) do better than the full model on SEED-VIG
- Spectral entropy fix: replaced placeholder 3.5 with gamma/total DE ratio
- Alert threshold default: 0.65 (empirical, not clinically justified)
- AES and Stability Index are heuristic metrics — label them as such

## Known issues / limitations
- Attention Elasticity not clinically validated
- Stability Index scaling constants (0.2, 1.3) empirically chosen
- No real-time streaming
- BrainLink data has signal quality issues (electrode contact)
- Spectral entropy placeholder in SEED-VIG fixed but AES/stability not validated

## Next planned work
- BrainLink loader for real-world data (CSV format from app)
- Clean BrainLink data collection protocol
- Second project: DASS-21 clinical dataset analysis

## File structure notes
- data/raw/ — Cao .set files (fdt deleted to save space)
- data/seed_vig/SEED-VIG/Forehead_EEG/ — SEED-VIG features used
- data/seed_vig/SEED-VIG/perclos_labels/ — SEED-VIG labels
- data/processed/ — session pickles + global_model.pkl
- outputs/reports/loso_results.json — LOSO numbers
- outputs/reports/seedvig_results.json — validation numbers

## Stack
Python 3.11, MNE, XGBoost, SHAP, Plotly Dash, ReportLab
All in VS Code on Mac, venv at frontalguard/venv/

## How to continue in a new chat
Paste this file + README.md as first message.
Say: "I am continuing FrontalGuard development. 
Here is the context file and README."