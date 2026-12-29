# src/reports/session_report.py
# FrontalGuard — Professional Cognitive Fatigue Assessment Report

import os
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path
from loguru import logger

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import ALERT_THRESHOLD, OUTPUTS_REPORTS, REPORT_DPI

try:
    from src.trajectory.engine import TrajectoryResult
except ImportError:
    TrajectoryResult = object

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        Image as RLImage, HRFlowable, PageBreak
    )
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False


# ─── Colors ───────────────────────────────────────────────────────────────────
C_BG     = "#0D1117"
C_CARD   = "#161B22"
C_BLUE   = "#58A6FF"
C_GREEN  = "#3FB950"
C_RED    = "#F85149"
C_ORANGE = "#FFA657"
C_YELLOW = "#D29922"
C_TEXT   = "#E6EDF3"
C_MUTED  = "#8B949E"

RL_NAVY    = colors.HexColor("#0D1B2A")
RL_BLUE    = colors.HexColor("#2563EB")
RL_BLUE_LT = colors.HexColor("#DBEAFE")
RL_TEAL    = colors.HexColor("#0891B2")
RL_GREEN   = colors.HexColor("#16A34A")
RL_GREEN_LT= colors.HexColor("#DCFCE7")
RL_RED     = colors.HexColor("#DC2626")
RL_RED_LT  = colors.HexColor("#FEE2E2")
RL_ORANGE  = colors.HexColor("#EA580C")
RL_ORANGE_LT=colors.HexColor("#FFEDD5")
RL_YELLOW  = colors.HexColor("#CA8A04")
RL_YELLOW_LT=colors.HexColor("#FEF9C3")
RL_GRAY1   = colors.HexColor("#1E293B")
RL_GRAY2   = colors.HexColor("#334155")
RL_GRAY3   = colors.HexColor("#64748B")
RL_GRAY4   = colors.HexColor("#CBD5E1")
RL_GRAY5   = colors.HexColor("#F1F5F9")
RL_WHITE   = colors.white
RL_BORDER  = colors.HexColor("#E2E8F0")


# ─── Style helper ─────────────────────────────────────────────────────────────
def _sty(name="Normal", **kw):
    base = getSampleStyleSheet().get(name, getSampleStyleSheet()["Normal"])
    return ParagraphStyle(f"_c_{abs(hash(str(kw)))}", parent=base, **kw)


# ─── Interpretation helpers ───────────────────────────────────────────────────
def _risk_rating(deg_pct):
    if deg_pct < 0.10: return "Low Risk",      RL_GREEN,  "✓"
    if deg_pct < 0.25: return "Moderate Risk", RL_YELLOW, "⚠"
    if deg_pct < 0.40: return "High Risk",     RL_ORANGE, "▲"
    return               "Critical Risk",      RL_RED,    "✕"

def _aes_label(v):
    if v >= 75: return "Strong Recovery",   "#16A34A"
    if v >= 50: return "Moderate Recovery", "#CA8A04"
    if v >= 25: return "Weak Recovery",     "#EA580C"
    return              "Poor Recovery",    "#DC2626"

def _aes_meaning(v):
    if v >= 75: return ("Excellent capacity to bounce back after attention lapses. "
                        "Fatigue peaks are followed by rapid restoration of vigilance.")
    if v >= 50: return ("Adequate recovery between fatigue episodes. Some vigilance "
                        "is regained after peaks, though not fully. Within normal range.")
    if v >= 25: return ("Limited recovery after fatigue peaks. Once attention degrades, "
                        "it takes longer than expected to return toward baseline.")
    return              ("Significant difficulty recovering after fatigue peaks. "
                        "Vigilance remains persistently low. Immediate workload "
                        "reduction is advisable.")

def _stab_label(v):
    if v >= 70: return "High Stability",     "#16A34A"
    if v >= 40: return "Moderate Stability", "#CA8A04"
    return              "Low Stability",     "#DC2626"

def _stab_meaning(v):
    if v >= 70: return ("Fatigue trajectory is consistent and predictable. "
                        "Cognitive state fluctuates minimally throughout the session.")
    if v >= 40: return ("Normal fluctuations in attention observed. Some variability "
                        "but broadly manageable — typical for real-world sustained tasks.")
    return              ("Frequent erratic fatigue spikes. Inconsistent vigilance may "
                        "signal external stressors, distraction, or poor sleep quality.")

def _base_label(b):
    if b < 0.20: return "Low — Well Rested",        ("Subject entered the session in a "
                        "well-rested state with minimal pre-existing fatigue.")
    if b < 0.40: return "Moderate — Some Prior Fatigue", ("Some prior fatigue present. "
                        "May reflect mild sleep debt or prior cognitive load.")
    return              "High — Significant Prior Fatigue", ("Significant fatigue present "
                        "before the session began. Performance is likely to degrade earlier.")

def _onset_label(infl_sec):
    if infl_sec is None:
        return "Not Detected", ("No sustained departure from baseline was identified. "
                                "The subject maintained vigilance throughout."), RL_GREEN
    m = infl_sec / 60
    if m < 15:
        return (f"{m:.1f} min — Early Onset",
                "Fatigue escalated rapidly in the first quarter of the session. "
                "Associated with elevated pre-task fatigue or high task difficulty.",
                RL_RED)
    if m < 35:
        return (f"{m:.1f} min — Mid-Session Onset",
                "Fatigue onset at a typical point in a sustained-attention task. "
                "Expected degradation window for 60-minute sessions without breaks.",
                RL_YELLOW)
    return (f"{m:.1f} min — Late Onset",
            "The subject maintained high vigilance for the majority of the session. "
            "Indicates strong cognitive endurance.",
            RL_GREEN)

def _build_recommendations(result):
    recs = []
    if result.inflection_sec and result.inflection_sec / 60 < 15:
        recs.append((RL_RED, "⏰ Early Fatigue Onset",
                     "Schedule cognitively demanding tasks in morning sessions. "
                     "Avoid post-lunch high-stakes operations for this operator profile."))
    if result.baseline_mean > 0.35:
        recs.append((RL_ORANGE, "😴 Elevated Baseline Fatigue",
                     "Implement pre-shift fatigue screening (KSS or SSS scale). "
                     "Ensure minimum 7-hour sleep before safety-critical tasks."))
    if result.n_alert_zones >= 3:
        recs.append((RL_RED, f"🔴 {result.n_alert_zones} Fatigue Episodes",
                     "Introduce 5–10 minute breaks every 20–25 minutes. "
                     "Consider splitting the task across shorter shifts."))
    elif result.n_alert_zones == 0:
        recs.append((RL_GREEN, "✓ No Fatigue Episodes",
                     "No sustained high-fatigue periods detected. "
                     "Current workload appears well-matched to operator capacity."))
    else:
        recs.append((RL_YELLOW, f"⚠ {result.n_alert_zones} Fatigue Episode(s)",
                     "Monitor closely in future sessions. Brief micro-breaks of "
                     "2–3 minutes at natural task breakpoints may help."))
    if result.aes < 40:
        recs.append((RL_ORANGE, "📉 Low Recovery Capacity",
                     "Once vigilance degrades, recovery is slow. Reduce task density "
                     "and allow longer recovery intervals between high-demand periods."))
    if result.stability_index < 40:
        recs.append((RL_YELLOW, "📊 Unstable Trajectory",
                     "Erratic fatigue pattern observed. Review task design for "
                     "external stressors or inconsistent environmental conditions."))
    if not recs:
        recs.append((RL_GREEN, "✓ Normal Parameters",
                     "Session metrics within expected range. "
                     "No immediate operational interventions required."))
    return recs


# ─── Figure builders ──────────────────────────────────────────────────────────
def _plot_trajectory(result):
    fig, ax = plt.subplots(figsize=(13, 3.8))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_CARD)
    t_min = result.t / 60

    for i, zone in enumerate(result.alert_zones, 1):
        ax.axvspan(zone.start_sec/60, zone.end_sec/60,
                   color=C_RED, alpha=0.22, zorder=1, linewidth=0)
        if (zone.end_sec - zone.start_sec) / 60 > 1.0:
            mid = (zone.start_sec + zone.end_sec) / 2 / 60
            ax.text(mid, 0.97, f"Ep.{i}", color=C_RED, fontsize=7,
                    ha="center", va="top", fontweight="bold")

    bm, bs = result.baseline_mean, result.baseline_std
    ax.axhspan(max(0, bm - bs), min(1, bm + bs),
               color=C_GREEN, alpha=0.12, zorder=1, label="Baseline ±1σ")
    ax.plot(t_min, result.raw_scores, color="#93C5FD",
            lw=0.8, alpha=0.4, label="Raw score", zorder=2)
    ax.plot(t_min, result.smoothed_scores, color=C_BLUE,
            lw=2.3, label="Smoothed trajectory", zorder=3)
    ax.axhline(ALERT_THRESHOLD, color=C_RED, lw=1.0, ls=":",
               zorder=4, label=f"Alert threshold ({ALERT_THRESHOLD})")
    if result.inflection_sec is not None:
        i_min   = result.inflection_sec / 60
        i_score = float(result.smoothed_scores[result.inflection_idx])
        ax.axvline(i_min, color=C_ORANGE, lw=1.5, ls="--", zorder=5)
        ax.scatter([i_min], [i_score], color=C_ORANGE, s=85, zorder=6,
                   marker="D", label=f"Fatigue Onset ({i_min:.1f} min)")

    for spine in ax.spines.values():
        spine.set_color("#30363D")
    ax.tick_params(colors=C_MUTED, labelsize=8)
    ax.set_xlabel("Time (min)", color=C_MUTED, fontsize=9)
    ax.set_ylabel("Fatigue Score", color=C_MUTED, fontsize=9)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlim(t_min[0], t_min[-1])
    ax.grid(color="#30363D", lw=0.4, alpha=0.6)
    ax.legend(loc="upper left", fontsize=7.5, facecolor=C_CARD,
              labelcolor=C_TEXT, edgecolor="#30363D", ncol=2, framealpha=0.9)
    ax.set_title("Cognitive Fatigue Trajectory", color=C_TEXT,
                 fontsize=10, pad=8, fontweight="bold")
    plt.tight_layout()
    return fig


def _plot_features(result, feature_names):
    if not hasattr(result, '_features') or result._features is None:
        return None
    fig, ax = plt.subplots(figsize=(13, 3.5))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_CARD)
    t_min   = result.t / 60
    palette = [C_BLUE, C_GREEN, C_ORANGE, "#A78BFA",
               C_YELLOW, "#F472B6", "#26C6DA"]
    labels  = {
        "theta_alpha_ratio":       "θ/α Ratio",
        "frontal_alpha_asymmetry": "Frontal α Asymmetry",
        "beta_suppression":        "β Suppression",
        "spectral_entropy":        "Spectral Entropy",
        "alpha_power_fp1":         "α Power Fp1",
        "alpha_power_fp2":         "α Power Fp2",
        "theta_power_fz":          "θ Power Fz",
    }
    for i, name in enumerate(feature_names):
        sig  = result._features[:, i]
        rng  = sig.max() - sig.min()
        norm = (sig - sig.min()) / rng if rng > 0 else sig * 0
        ax.plot(t_min, norm, color=palette[i % len(palette)],
                lw=1.3, label=labels.get(name, name), alpha=0.88)

    for spine in ax.spines.values():
        spine.set_color("#30363D")
    ax.tick_params(colors=C_MUTED, labelsize=8)
    ax.set_xlabel("Time (min)", color=C_MUTED, fontsize=9)
    ax.set_ylabel("Normalised Value", color=C_MUTED, fontsize=9)
    ax.set_ylim(-0.05, 1.10)
    ax.grid(color="#30363D", lw=0.4, alpha=0.6)
    ax.legend(loc="upper left", fontsize=6.5, facecolor=C_CARD,
              labelcolor=C_TEXT, edgecolor="#30363D", ncol=4, framealpha=0.9)
    ax.set_title("EEG Feature Contributions Over Time",
                 color=C_TEXT, fontsize=10, pad=8, fontweight="bold")
    plt.tight_layout()
    return fig


def _fig_to_bytes(fig, dpi=REPORT_DPI):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    plt.close(fig)
    return buf.read()


# ─── Layout helpers ───────────────────────────────────────────────────────────
def _section_banner(text, W):
    t = Table([[Paragraph(text, _sty(fontSize=10, textColor=RL_WHITE,
                                      fontName="Helvetica-Bold"))]], colWidths=[W])
    t.setStyle(TableStyle([
        ("BACKGROUND",   (0,0), (-1,-1), RL_NAVY),
        ("LEFTPADDING",  (0,0), (-1,-1), 12),
        ("TOPPADDING",   (0,0), (-1,-1), 7),
        ("BOTTOMPADDING",(0,0), (-1,-1), 7),
        ("LINEBELOW",    (0,0), (-1,-1), 2.5, RL_BLUE),
    ]))
    return t


def _info_box(text, border_color=None, bg_color=None, text_color=None, W=None):
    bc = border_color or RL_BLUE
    bg = bg_color     or RL_BLUE_LT
    tc = text_color   or RL_GRAY1
    cw = [W] if W else ["100%"]
    t  = Table([[Paragraph(text, _sty(fontSize=8.5, textColor=tc, leading=13))]], colWidths=cw)
    t.setStyle(TableStyle([
        ("BACKGROUND",   (0,0), (-1,-1), bg),
        ("LEFTPADDING",  (0,0), (-1,-1), 11),
        ("RIGHTPADDING", (0,0), (-1,-1), 11),
        ("TOPPADDING",   (0,0), (-1,-1), 8),
        ("BOTTOMPADDING",(0,0), (-1,-1), 8),
        ("LINEBEFORE",   (0,0), (0,-1),  4, bc),
        ("BOX",          (0,0), (-1,-1), 0.5, bc),
    ]))
    return t


def _data_table(rows, col_widths):
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0),  RL_NAVY),
        ("TEXTCOLOR",     (0,0), (-1,0),  RL_WHITE),
        ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 8),
        ("TEXTCOLOR",     (0,1), (-1,-1), RL_GRAY2),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [RL_WHITE, RL_GRAY5]),
        ("GRID",          (0,0), (-1,-1), 0.4, RL_BORDER),
        ("LINEBELOW",     (0,0), (-1,0),  1.0, RL_BLUE),
        ("LINEBEFORE",    (0,0), (0,-1),  3.0, RL_BLUE),
        ("LEFTPADDING",   (0,0), (-1,-1), 8),
        ("RIGHTPADDING",  (0,0), (-1,-1), 8),
        ("TOPPADDING",    (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
    ]))
    return t


def _metric_block(label, value, band, meaning, band_color, W):
    """One full-width metric row: label | value + band | explanation."""
    t = Table([[
        Paragraph(label, _sty(fontSize=8, textColor=RL_GRAY3,
                               fontName="Helvetica-Bold")),
        Paragraph(f"{value}<br/>"
                  f'<font color="{band_color.hexval() if hasattr(band_color,"hexval") else band_color}">'
                  f"<b>{band}</b></font>",
                  _sty(fontSize=10, textColor=RL_GRAY1, leading=15)),
        Paragraph(meaning, _sty(fontSize=8, textColor=RL_GRAY2, leading=12)),
    ]], colWidths=[3.5*cm, 4.8*cm, W - 8.3*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND",   (0,0), (0,-1),  RL_GRAY5),
        ("BACKGROUND",   (1,0), (-1,-1), RL_WHITE),
        ("LINEBEFORE",   (0,0), (0,-1),  4, band_color),
        ("GRID",         (0,0), (-1,-1), 0.3, RL_BORDER),
        ("LEFTPADDING",  (0,0), (-1,-1), 8),
        ("RIGHTPADDING", (0,0), (-1,-1), 8),
        ("TOPPADDING",   (0,0), (-1,-1), 7),
        ("BOTTOMPADDING",(0,0), (-1,-1), 7),
        ("VALIGN",       (0,0), (-1,-1), "TOP"),
    ]))
    return t


# ─── Main report ──────────────────────────────────────────────────────────────
def generate_report(result,
                    feature_names=None,
                    features_matrix=None,
                    output_dir=OUTPUTS_REPORTS):

    os.makedirs(output_dir, exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"FrontalGuard_Sub{result.subject_id:02d}_{ts}.pdf"
    out_path = os.path.join(output_dir, filename)

    if not HAS_REPORTLAB:
        logger.warning("reportlab not installed")
        return out_path

    result._features = np.array(features_matrix) if features_matrix is not None else None

    doc = SimpleDocTemplate(
        out_path, pagesize=A4,
        leftMargin=1.8*cm, rightMargin=1.8*cm,
        topMargin=1.5*cm, bottomMargin=1.5*cm,
    )
    W     = A4[0] - 3.6*cm
    story = []

    # Derived values
    risk_label, risk_color, risk_icon = _risk_rating(result.degradation_pct)
    aes_lbl,  aes_col  = _aes_label(result.aes)
    stab_lbl, stab_col = _stab_label(result.stability_index)
    base_lbl, base_meaning = _base_label(result.baseline_mean)
    onset_lbl, onset_meaning, onset_col = _onset_label(result.inflection_sec)
    alert_min = sum(z.duration_sec for z in result.alert_zones) / 60

    # ═══════════════════════════════════
    # PAGE 1 — EXECUTIVE SUMMARY
    # ═══════════════════════════════════

    # Header banner — single merged table, no overlap
    story.append(Table([
        [
            Paragraph("FrontalGuard",
                      _sty(fontSize=26, textColor=colors.HexColor("#93C5FD"),
                           fontName="Helvetica-Bold")),
            Paragraph(f"Subject {result.subject_id:02d}  |  "
                      f"{datetime.now().strftime('%d %b %Y')}",
                      _sty(fontSize=9, textColor=colors.HexColor("#94A3B8"),
                           alignment=TA_RIGHT)),
        ],
        [
            Paragraph("Cognitive Fatigue Assessment Report  |  "
                      "Fp1 · Fp2 · Fz  |  XGBoost Regressor  |  Zero-shot tested on SEED-VIG",
                      _sty(fontSize=8, textColor=colors.HexColor("#64748B"))),
            Paragraph(""),
        ],
    ], colWidths=[W * 0.65, W * 0.35],
        style=TableStyle([
            ("BACKGROUND",    (0,0), (-1,-1), RL_NAVY),
            ("LEFTPADDING",   (0,0), (-1,-1), 14),
            ("RIGHTPADDING",  (0,0), (-1,-1), 14),
            ("TOPPADDING",    (0,0), (-1,-1), 14),
            ("BOTTOMPADDING", (0,1), (-1,1),  10),
            ("BOTTOMPADDING", (0,0), (-1,0),  3),
            ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
            ("LINEBELOW",     (0,1), (-1,1),  3, RL_BLUE),
        ])))
    story.append(Spacer(1, 7))

    # About box
    story.append(_info_box(
        "<b>About FrontalGuard</b> — Monitors frontal EEG activity (Fp1, Fp2, Fz) "
        "to track cognitive fatigue evolution throughout a work session. Produces a "
        "continuous fatigue trajectory identifying when vigilance degrades, how deeply "
        "it falls, and how effectively it recovers. Trained on Cao et al. driving EEG "
        "(13 recordings, 12 unique) · Tested zero-shot on SEED-VIG (23 sessions, r = 0.382).",
        border_color=RL_BLUE, bg_color=RL_BLUE_LT,
        text_color=RL_GRAY1, W=W,
    ))
    story.append(Spacer(1, 8))

    # Overall risk — simple flat row
    story.append(_section_banner("Executive Summary", W))
    story.append(Spacer(1, 5))

    story.append(Table([[
        Paragraph("OVERALL FATIGUE RISK",
                  _sty(fontSize=8, textColor=RL_WHITE, fontName="Helvetica-Bold")),
        Paragraph(f"{risk_icon}  {risk_label}",
          _sty(fontSize=14, textColor=RL_WHITE, 
               fontName="Helvetica-Bold", leading=18)),

        Paragraph(f"{result.degradation_pct*100:.1f}% above threshold  |  "
                  f"{result.n_alert_zones} episode(s)  |  "
                  f"{alert_min:.1f} min in alert  |  "
                  f"Session: {result.session_duration_min:.1f} min",
                  _sty(fontSize=8, textColor=colors.HexColor("#E2E8F0"))),
    ]], colWidths=[4.0*cm, 5.5*cm, W - 9.5*cm],
        style=TableStyle([
            ("BACKGROUND",   (0,0), (-1,-1), risk_color),
            ("LEFTPADDING",  (0,0), (-1,-1), 10),
            ("RIGHTPADDING", (0,0), (-1,-1), 10),
            ("TOPPADDING",   (0,0), (-1,-1), 11),
            ("BOTTOMPADDING",(0,0), (-1,-1), 11),
            ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
            ("LINEBELOW",    (0,0), (-1,-1), 3, RL_NAVY),
        ])))
    story.append(Spacer(1, 8))

    # Key metrics
    story.append(Paragraph("Key Metrics",
                            _sty(fontSize=10, textColor=RL_NAVY,
                                 fontName="Helvetica-Bold", spaceAfter=4)))

    story.append(_metric_block("BASELINE FATIGUE",
                                f"{result.baseline_mean:.3f}", base_lbl,
                                base_meaning, RL_TEAL, W))
    story.append(Spacer(1, 3))

    story.append(_metric_block("FATIGUE ONSET", onset_lbl, "",
                                onset_meaning, onset_col, W))
    story.append(Spacer(1, 3))

    story.append(_metric_block("ATTENTION ELASTICITY",
                                f"{result.aes:.1f} / 100", aes_lbl,
                                _aes_meaning(result.aes),
                                colors.HexColor(aes_col), W))
    story.append(Spacer(1, 3))

    story.append(_metric_block("STABILITY INDEX",
                                f"{result.stability_index:.1f} / 100", stab_lbl,
                                _stab_meaning(result.stability_index),
                                colors.HexColor(stab_col), W))
    story.append(Spacer(1, 8))

    # Session narrative
    story.append(_section_banner("Session Summary", W))
    story.append(Spacer(1, 5))

    first_h = float(np.mean(result.smoothed_scores[:len(result.smoothed_scores)//2]))
    second_h= float(np.mean(result.smoothed_scores[len(result.smoothed_scores)//2:]))
    trend   = ("worsened progressively" if second_h > first_h + 0.05 else
               "improved over time"     if first_h  > second_h+ 0.05 else
               "remained broadly stable")

    narrative = (
        f"Subject {result.subject_id:02d} completed a "
        f"{result.session_duration_min:.1f}-minute EEG session. "
        f"Pre-task state: {base_lbl.split('—')[0].strip().lower()} "
        f"(baseline score {result.baseline_mean:.3f}). "
        f"Cognitive state {trend} across the session. "
    )
    if result.inflection_sec:
        narrative += (f"Fatigue onset at {result.inflection_sec/60:.1f} min. "
                      f"{onset_meaning} ")
    else:
        narrative += "No sustained fatigue onset detected. "

    if result.n_alert_zones > 0:
        narrative += (f"{result.n_alert_zones} alert episode(s) totalling "
                      f"{alert_min:.1f} min ({result.degradation_pct*100:.1f}% of session). ")
    else:
        narrative += "No alert episodes above threshold. "

    narrative += (f"Attention Elasticity {result.aes:.1f}/100 ({aes_lbl}). "
                  f"Stability Index {result.stability_index:.1f}/100 ({stab_lbl}).")

    story.append(Paragraph(narrative,
                            _sty(fontSize=9, textColor=RL_GRAY2,
                                 leading=15, spaceAfter=6)))

    # Recommendations
    story.append(_section_banner("Recommendations", W))
    story.append(Spacer(1, 5))

    for rec_color, title, text in _build_recommendations(result):
        story.append(Table([[
            Paragraph(title, _sty(fontSize=8, textColor=RL_WHITE,
                                   fontName="Helvetica-Bold")),
            Paragraph(text,  _sty(fontSize=8.5, textColor=RL_GRAY2, leading=13)),
        ]], colWidths=[4.5*cm, W - 4.5*cm],
            style=TableStyle([
                ("BACKGROUND",    (0,0), (0,-1),  rec_color),
                ("BACKGROUND",    (1,0), (1,-1),  RL_WHITE),
                ("LEFTPADDING",   (0,0), (-1,-1), 8),
                ("RIGHTPADDING",  (0,0), (-1,-1), 8),
                ("TOPPADDING",    (0,0), (-1,-1), 6),
                ("BOTTOMPADDING", (0,0), (-1,-1), 6),
                ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
                ("LINEBELOW",     (0,0), (-1,-1), 0.5, RL_BORDER),
            ])))
        story.append(Spacer(1, 2))

    story.append(Spacer(1, 7))

    # Limitations
    story.append(_info_box(
        "<b>⚠ Limitations:</b> Fatigue scores are estimates from frontal EEG band-power "
        "features using an XGBoost regressor trained on reaction-time proxies. "
        "Attention Elasticity and Stability Index are heuristic metrics — grounded but not "
        "clinically validated. Interpret alongside behavioural observations and self-report data.",
        border_color=RL_YELLOW, bg_color=RL_YELLOW_LT,
        text_color=colors.HexColor("#713F12"), W=W,
    ))

    # ═══════════════════════════════════
    # PAGE 2 — TECHNICAL DETAIL
    # ═══════════════════════════════════
    story.append(PageBreak())

    # Page 2 header
    story.append(Table([[
        Paragraph(f"Technical Detail  |  Subject {result.subject_id:02d}  |  FrontalGuard",
                  _sty(fontSize=11, textColor=RL_WHITE, fontName="Helvetica-Bold")),
    ]], colWidths=[W],
        style=TableStyle([
            ("BACKGROUND",   (0,0), (-1,-1), RL_NAVY),
            ("LEFTPADDING",  (0,0), (-1,-1), 14),
            ("TOPPADDING",   (0,0), (-1,-1), 9),
            ("BOTTOMPADDING",(0,0), (-1,-1), 9),
            ("LINEBELOW",    (0,0), (-1,-1), 2.5, RL_BLUE),
        ])))
    story.append(Spacer(1, 7))

    # Trajectory figure
    story.append(Paragraph("Fatigue Trajectory",
                            _sty(fontSize=10, textColor=RL_NAVY,
                                 fontName="Helvetica-Bold", spaceAfter=3)))
    story.append(Paragraph(
        "Blue = smoothed fatigue score. Red zones = alert episodes. "
        "Green band = personal baseline ±1 SD. Orange dashed = fatigue onset. "
        "Score range: 0 (fully alert) → 1 (maximum estimated fatigue).",
        _sty(fontSize=8, textColor=RL_GRAY3, leading=12, spaceAfter=4)))
    traj_bytes = _fig_to_bytes(_plot_trajectory(result))
    story.append(RLImage(io.BytesIO(traj_bytes), width=W, height=W * 0.29))
    story.append(Spacer(1, 7))

    # Feature figure
    if result._features is not None and feature_names:
        story.append(Paragraph("EEG Feature Contributions",
                                _sty(fontSize=10, textColor=RL_NAVY,
                                     fontName="Helvetica-Bold", spaceAfter=3)))
        story.append(Paragraph(
            "θ/α ratio (blue) = primary fatigue biomarker, rises with increasing fatigue. "
            "α power (Fp1/Fp2) = relaxation state, declines under attentional load. "
            "β suppression (Fz) = cognitive engagement. All features min-max normalised.",
            _sty(fontSize=8, textColor=RL_GRAY3, leading=12, spaceAfter=4)))
        feat_fig = _plot_features(result, feature_names)
        if feat_fig:
            feat_bytes = _fig_to_bytes(feat_fig)
            story.append(RLImage(io.BytesIO(feat_bytes), width=W, height=W * 0.26))
        story.append(Spacer(1, 7))

    # Alert zone table
    if result.alert_zones:
        story.append(Paragraph("Alert Zone Detail",
                                _sty(fontSize=10, textColor=RL_NAVY,
                                     fontName="Helvetica-Bold", spaceAfter=3)))
        rows = [["Episode", "Start", "End", "Duration",
                 "Peak Score", "Mean Score", "Risk Tier"]]
        for i, z in enumerate(result.alert_zones, 1):
            rows.append([str(i),
                         f"{z.start_sec/60:.1f} min", f"{z.end_sec/60:.1f} min",
                         f"{z.duration_sec:.0f}s",    f"{z.peak_score:.3f}",
                         f"{z.mean_score:.3f}",
                         getattr(z, 'risk_tier', '-').upper()])
        story.append(_data_table(rows,
                                  [1.4*cm, 2.2*cm, 2.2*cm, 2.2*cm,
                                   2.5*cm, 2.5*cm, W - 13*cm]))
        story.append(Spacer(1, 7))

    # Methodology
    story.append(Paragraph("Methodology",
                            _sty(fontSize=10, textColor=RL_NAVY,
                                 fontName="Helvetica-Bold", spaceAfter=3)))
    story.append(_data_table([
        ["Component",        "Detail"],
        ["EEG Channels",     "Fp1, Fp2, Fz — prefrontal and frontal midline"],
        ["Sampling Rate",    "500 Hz (Cao) · 200 Hz (SEED-VIG)"],
        ["Window",           "30s sliding window · 15s step · 50% overlap"],
        ["Features (7)",     "θ/α ratio · FAA · β Suppression · Spectral Entropy · "
                             "α Power Fp1/Fp2 · θ Power Fz"],
        ["Model",            "XGBoost Regressor — 300 estimators · depth 4 · lr 0.05"],
        ["Training Labels",  "Reaction-time fatigue proxy — Cao et al. (2019)"],
        ["Smoothing",        "Savitzky-Golay (window 5, poly 2)"],
        ["Fatigue Onset",    "First window > baseline + 1 SD for ≥3 consecutive windows"],
        ["Stability Index",  "100 × (1 − (σ/μ − 0.2) / 1.3), clipped to [0, 100]"],
        ["Attn. Elasticity", "Mean(recovery slope / drop magnitude), normalised [0, 100]"],
        ["Validation",       "Zero-shot SEED-VIG · 23 sessions · r = 0.382 · 21/23 positive"],
    ], [4.2*cm, W - 4.2*cm]))
    story.append(Spacer(1, 7))

    # Cross-dataset
    story.append(Paragraph("Cross-Dataset Testing",
                            _sty(fontSize=10, textColor=RL_NAVY,
                                 fontName="Helvetica-Bold", spaceAfter=3)))
    story.append(_info_box(
        "<b>Training:</b> Cao et al. driving EEG · 13 recordings · "
        "LOSO Mean r = 0.200 · 3,767 windows<br/>"
        "<b>Data note:</b> two of the public files (s04_051130m, s05_051120m) contain "
        "identical EEG. With one removed (12 recordings), LOSO Mean r = 0.095.<br/><br/>"
        "<b>Validation:</b> SEED-VIG (independent lab) · 23 sessions · "
        "Zero-shot Mean Pearson r = 0.382 · 21/23 sessions positive "
        "(r = 0.302 · 19/23 when retrained without the duplicate)<br/><br/>"
        "<b>Finding:</b> Proof of concept. Predictions showed a weak-to-moderate correlation with "
        "PERCLOS-based vigilance labels from a separate laboratory, and within-dataset performance on a new person is weak. "
        "Spectral entropy is approximated on SEED-VIG by a gamma/total ratio, so the features "
        "are not identical across the two datasets.",
        border_color=RL_GREEN, bg_color=RL_GREEN_LT,
        text_color=colors.HexColor("#14532D"), W=W,
    ))
    story.append(Spacer(1, 7))

    # Future work
    story.append(Paragraph("Future Directions",
                            _sty(fontSize=10, textColor=RL_NAVY,
                                 fontName="Helvetica-Bold", spaceAfter=3)))
    story.append(_data_table([
        ["Direction",              "Description"],
        ["Personalised Baseline",  "First-session calibration for individual-specific thresholds."],
        ["SHAP Explainability",    "Per-window feature attribution for each prediction."],
        ["Longitudinal Tracking",  "Multi-session fatigue trends across days and weeks."],
        ["Clinical Validation",    "Validate metrics against KSS, SSS, and PSG standards."],
        ["Real-Time Pipeline",     "Live streaming for BrainLink 2ch / BrainBit 3ch wearables."],
    ], [5*cm, W - 5*cm]))
    story.append(Spacer(1, 10))

    # Footer
    story.append(HRFlowable(width=W, thickness=0.5, color=RL_GRAY4))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        f"FrontalGuard  |  Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  "
        f"Fp1 · Fp2 · Fz  |  Cao et al. (2019) + SEED-VIG  |  "
        f"github.com/Shreyaa-02/FrontalGuard",
        _sty(fontSize=7, textColor=RL_GRAY3, alignment=TA_CENTER)
    ))

    doc.build(story)
    logger.success(f"Report saved: {out_path}")
    return out_path