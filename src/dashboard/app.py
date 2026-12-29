# src/dashboard/app.py
# Week 4 — Plotly Dash dashboard
# Run: python src/dashboard/app.py

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
from pathlib import Path
import sys
import os

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import ALERT_THRESHOLD, DASH_PORT, DASH_DEBUG, DASH_HOST, DATA_PROCESSED

from dash import dcc, html, Input, Output, State, callback

# ─── Theme ────────────────────────────────────────────────────────────────────
COLORS = {
    "bg_dark":    "#0D1117",
    "bg_card":    "#161B22",
    "bg_card2":   "#1C2128",
    "border":     "#30363D",
    "text":       "#E6EDF3",
    "text_muted": "#8B949E",
    "blue":       "#58A6FF",
    "blue_light": "#A5D6FF",
    "green":      "#3FB950",
    "yellow":     "#D29922",
    "red":        "#F85149",
    "orange":     "#FFA657",
    "purple":     "#BC8CFF",
}

CARD_STYLE = {
    "background": COLORS["bg_card"],
    "border": f"1px solid {COLORS['border']}",
    "borderRadius": "8px",
    "padding": "20px",
    "marginBottom": "16px",
}

FEATURE_LABEL_MAP = {
    "theta_alpha_ratio":       "θ/α Ratio",
    "frontal_alpha_asymmetry": "Frontal α Asymmetry",
    "beta_suppression":        "β Suppression",
    "spectral_entropy":        "Spectral Entropy",
    "alpha_power_fp1":         "α Power — Fp1",
    "alpha_power_fp2":         "α Power — Fp2",
    "theta_power_fz":          "θ Power — Fz",
}


def _metric_card(card_id, label, value, unit, subtitle_id=None):
    children = [
        html.Div(label, style={
            "color": "#C9D1D9",          # much brighter than before
            "fontSize": "11px",
            "textTransform": "uppercase",
            "letterSpacing": "1px",
            "marginBottom": "8px",
            "fontWeight": "600"
        }),
        html.Div(id=card_id, style={
            "fontSize": "28px",
            "fontWeight": "700",
            "color": "#FFFFFF",          # white, not blue
            "marginBottom": "4px"
        }),
        html.Div(unit, style={
            "color": "#8B949E",
            "fontSize": "11px",
            "fontWeight": "500",
            "marginBottom": "4px"
        }),
    ]
    if subtitle_id:
        children.append(
            html.Div(id=subtitle_id, style={
                "fontSize": "11px",
                "fontWeight": "600",
                "color": COLORS["green"],
            })
        )
    return dbc.Col(
        html.Div(style={**CARD_STYLE, "textAlign": "center", "padding": "16px"},
                 children=children),
        md=2
    )

# ─── App Init ─────────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="FrontalGuard",
    suppress_callback_exceptions=True,
    assets_folder=str(Path(__file__).parent / "assets"),
)
server = app.server


# ─── Layout ───────────────────────────────────────────────────────────────────
app.layout = html.Div(
    style={"background": COLORS["bg_dark"], "minHeight": "100vh",
           "fontFamily": "'IBM Plex Mono', monospace", "color": COLORS["text"]},
    children=[

        # Header
        html.Div(style={
    "background": COLORS["bg_card"],
    "borderBottom": f"1px solid {COLORS['border']}",
    "padding": "16px 32px",
}, children=[
    dbc.Row([
        dbc.Col([
            html.Div([
                html.Span("◈ ", style={"color": COLORS["blue"], "fontSize": "20px"}),
                html.Span("FrontalGuard", style={"fontWeight": "700", "fontSize": "20px"}),
                html.Span(" — Cognitive Fatigue Trajectory Monitor",
                          style={"color": COLORS["text_muted"], "fontSize": "14px",
                                 "marginLeft": "8px"}),
            ]),
            html.Div(
                "Monitors frontal EEG signals (Fp1, Fp2, Fz) to estimate cognitive "
                "fatigue evolution over time — identifying when vigilance degrades, "
                "how severe it becomes, and how well it recovers. "
                "Trained on Cao et al. driving EEG · Tested zero-shot on SEED-VIG.",
                style={"color": "#8B949E", "fontSize": "11px", "marginTop": "4px",
                       "maxWidth": "800px"}
            ),
        ], md=9),
        dbc.Col([
            html.Div(id="live-status",
                     style={"color": COLORS["green"], "fontSize": "12px",
                            "textAlign": "right", "paddingTop": "8px"},
                     children="● READY"),
        ], md=3),
    ])
]),

        # Main content
        html.Div(style={"padding": "24px 32px"}, children=[

            # Tabs
            dcc.Tabs(id="main-tabs", value="tab-monitor", style={
                "marginBottom": "24px",
                "fontFamily": "'IBM Plex Mono', monospace",
            }, children=[
                dcc.Tab(label="◈ Session Monitor", value="tab-monitor",
                        style={"backgroundColor": COLORS["bg_card"],
                               "color": COLORS["text_muted"],
                               "border": f"1px solid {COLORS['border']}"},
                        selected_style={"backgroundColor": COLORS["bg_dark"],
                                        "color": COLORS["blue"],
                                        "border": f"1px solid {COLORS['blue']}"}),
                dcc.Tab(label="◎ Cross-Dataset Validation", value="tab-validation",
                        style={"backgroundColor": COLORS["bg_card"],
                               "color": COLORS["text_muted"],
                               "border": f"1px solid {COLORS['border']}"},
                        selected_style={"backgroundColor": COLORS["bg_dark"],
                                        "color": COLORS["blue"],
                                        "border": f"1px solid {COLORS['blue']}"}),
                dcc.Tab(label="⬡ SHAP Explainability", value="tab-shap",
                        style={"backgroundColor": COLORS["bg_card"],
                              "color": COLORS["text_muted"],
                              "border": f"1px solid {COLORS['border']}"},
                        selected_style={"backgroundColor": COLORS["bg_dark"],
                                        "color": COLORS["blue"],
                                        "border": f"1px solid {COLORS['blue']}"}),
    
            ]), 

            # Tab content
            html.Div(id="tab-content"),

            # Hidden stores
            dcc.Store(id="session-data"),
            dcc.Store(id="threshold-store", data=ALERT_THRESHOLD),
            dcc.Download(id="download-report"),
        ]),
    ]
)


# ─── Tab Router ───────────────────────────────────────────────────────────────

@app.callback(
    Output("tab-content", "children"),
    Input("main-tabs", "value"),
)
def render_tab(tab):
    if tab == "tab-monitor":
        return _monitor_tab_layout()
    elif tab == "tab-validation":
        return _validation_tab_layout()
    elif tab == "tab-shap":
        return _shap_tab_layout()
    return html.Div("Unknown tab")
    

def _generate_recommendations(deg_pct, infl_sec, n_alert_zones,
                                aes_val, stab_val, baseline_mean):
    """Generate actionable recommendations based on session metrics."""
    recs = []

    try:
        aes  = float(aes_val)
        stab = float(stab_val)
        base = float(baseline_mean)
        deg  = float(deg_pct)
    except (TypeError, ValueError):
        return html.P("No data available.", style={"color": COLORS["text_muted"]})

    if infl_sec and infl_sec / 60 < 15:
        recs.append({
            "icon": "⚠",
            "color": COLORS["red"],
            "text": f"Early fatigue onset at {infl_sec/60:.0f} min — "
                    "consider scheduling high-focus tasks in morning sessions only."
        })

    if base > 0.35:
        recs.append({
            "icon": "😴",
            "color": COLORS["orange"],
            "text": "Elevated baseline fatigue detected — subject may have been "
                    "fatigued before session began. Ensure adequate rest before "
                    "high-stakes tasks."
        })

    if n_alert_zones >= 3:
        recs.append({
            "icon": "🔴",
            "color": COLORS["red"],
            "text": f"{n_alert_zones} fatigue episodes detected — "
                    "introduce scheduled 5-10 minute breaks every 20-25 minutes."
        })
    elif n_alert_zones == 0:
        recs.append({
            "icon": "✓",
            "color": COLORS["green"],
            "text": "No sustained fatigue episodes — vigilance maintained "
                    "throughout session. Current workload appears manageable."
        })

    if aes < 40:
        recs.append({
            "icon": "📉",
            "color": COLORS["orange"],
            "text": "Low attention recovery score — subject struggles to recover "
                    "after fatigue peaks. Consider reducing task density and "
                    "allowing longer recovery windows."
        })

    if stab < 40:
        recs.append({
            "icon": "📊",
            "color": COLORS["yellow"],
            "text": "Highly variable cognitive state — erratic fatigue pattern "
                    "may indicate external stressors, distraction, or inconsistent "
                    "engagement. Review task design."
        })

    if deg > 0.3:
        recs.append({
            "icon": "⬇",
            "color": COLORS["orange"],
            "text": f"{deg*100:.0f}% of session above alert threshold — "
                    "sustained cognitive overload. Reduce session length or "
                    "increase break frequency."
        })

    if not recs:
        recs.append({
            "icon": "✓",
            "color": COLORS["green"],
            "text": "Session within normal parameters. No immediate interventions required."
        })

    return html.Div([
        html.Div([
            html.Span(r["icon"] + "  ", style={"fontSize": "14px"}),
            html.Span(r["text"], style={"color": "#C9D1D9", "fontSize": "13px",
                                         "lineHeight": "1.7"}),
        ], style={"marginBottom": "10px", "paddingLeft": "4px",
                  "borderLeft": f"3px solid {r['color']}",
                  "paddingTop": "2px", "paddingBottom": "2px",
                  "marginLeft": "4px"})
        for r in recs
    ])

def _monitor_tab_layout():
    """Original session monitor layout."""
    return html.Div([
        # Subject selector + controls row
        dbc.Row([
            dbc.Col([
                html.Label("Subject", style={"color": COLORS["text_muted"],
                            "fontSize": "11px", "textTransform": "uppercase",
                            "letterSpacing": "1px"}),
                dcc.Dropdown(
                    id="subject-dropdown",
                    options=[],
                    placeholder="Select subject...",
                    style={
                       "backgroundColor": COLORS["bg_card2"],
                       "color": "#000000",
                       "border": f"1px solid {COLORS['border']}",
                   },
                ),
            ], md=3),
            dbc.Col([
                html.Label("Alert Threshold", style={"color": COLORS["text_muted"],
                            "fontSize": "11px", "textTransform": "uppercase",
                            "letterSpacing": "1px"}),
                dcc.Slider(
                    id="threshold-slider",
                    min=0.3, max=0.9, step=0.05,
                    value=ALERT_THRESHOLD,
                    marks={v: {"label": f"{v:.1f}", "style": {"color": "#C9D1D9", "fontSize": "11px"}}
               for v in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]},
                    tooltip={
                        "placement": "top", 
                        "always_visible": False,
                        "style": {
                             "background": "#1C2128",
                             "color": "#FFFFFF",
                             "border": "1px solid #58A6FF",
                             "borderRadius": "4px",
                             "fontSize": "12px",
                             "fontWeight": "700",
                        }
    },
                ),
            ], md=5),

            dbc.Col([
                html.Br(),
                dbc.Button("Run Demo (Synthetic)", id="demo-btn",
                           color="primary", size="sm",
                           style={"marginRight": "8px"}),
                dbc.Button("Generate Report", id="report-btn",
                           color="secondary", size="sm"),
            ], md=4),
        ], style={"marginBottom": "24px"}),
        dbc.Row([
    dbc.Col([
        html.Div([
            html.Span("Alert Threshold: ", style={"color": "#8B949E",
                       "fontSize": "11px", "fontWeight": "600"}),
            html.Span(
                "The fatigue score (0–1) above which a time window is flagged as an "
                "alert zone. Score is derived from frontal EEG band power features — "
                "higher = more fatigued. ",
                style={"color": "#8B949E", "fontSize": "11px"}
            ),
            html.Span("0.3 = flag mild fatigue (many zones).  ",
                      style={"color": COLORS["green"], "fontSize": "11px"}),
            html.Span("0.65 = flag moderate fatigue (recommended).  ",
                      style={"color": COLORS["yellow"], "fontSize": "11px"}),
            html.Span("0.9 = flag only severe fatigue (few zones).",
                      style={"color": COLORS["red"], "fontSize": "11px"}),
        ], style={"paddingTop": "4px", "paddingBottom": "12px"})
    ], md=12)
], style={"marginBottom": "8px"}),
        # Metric cards
        dbc.Row(id="metric-cards", children=[
            _metric_card("session-duration-card", "Session Duration",     "—", "min"),
            dbc.Col(html.Div(style={**CARD_STYLE, "textAlign": "center", "padding": "16px"}, children=[
    html.Div("BASELINE FATIGUE", style={"color": "#C9D1D9", "fontSize": "11px",
              "textTransform": "uppercase", "letterSpacing": "1px",
              "marginBottom": "8px", "fontWeight": "600"}),
    html.Div(id="baseline-card", style={"fontSize": "28px", "fontWeight": "700",
              "color": "#FFFFFF", "marginBottom": "4px"}),
    html.Div("starting fatigue level", style={"color": "#8B949E",
              "fontSize": "11px", "marginBottom": "4px"}),
    html.Div(id="baseline-label", style={"fontSize": "11px",
              "fontWeight": "600", "color": COLORS["green"]}),
]), md=2),
            _metric_card("aes-card",              "Attention Elasticity", "—", "/100"),
            _metric_card("stability-card",        "Stability Index",      "—", "/100"),
            _metric_card("alert-time-card",       "Time in Alert State",        "—", "min in warning state"),
            dbc.Col(html.Div(style={**CARD_STYLE, "textAlign": "center", "padding": "16px"}, children=[
    html.Div("FATIGUE ONSET", style={"color": "#C9D1D9", "fontSize": "11px",
              "textTransform": "uppercase", "letterSpacing": "1px",
              "marginBottom": "8px", "fontWeight": "600"}),
    html.Div(id="fatigue-onset-card", style={"fontSize": "28px", "fontWeight": "700",
              "color": "#FFFFFF", "marginBottom": "4px"}),
    html.Div("min into session", style={"color": "#8B949E", "fontSize": "11px",
              "marginBottom": "4px"}),
    html.Div(id="fatigue-onset-label", style={"fontSize": "11px",
              "fontWeight": "600", "color": COLORS["green"]}),
]), md=2),
        ]),

        # Trajectory plot
        html.Div(style=CARD_STYLE, children=[
            html.H6("Fatigue Trajectory", style={"color": COLORS["text_muted"],
                     "textTransform": "uppercase", "letterSpacing": "1px",
                     "fontSize": "11px", "marginBottom": "12px"}),
            dcc.Graph(id="trajectory-plot", style={"height": "340px"},
                      config={"displayModeBar": True, "displaylogo": False}),
        ]),
        html.Div(id="trajectory-interpretation",          # ← add this
                 style={**CARD_STYLE, "marginTop": "-8px", "padding": "12px 16px",
                        "fontSize": "13px", "color": "#C9D1D9", "lineHeight": "1.8"}),
        
        # Features + alert zones
        dbc.Row([
            dbc.Col([
                html.Div(style=CARD_STYLE, children=[
                    html.H6("Feature Contributions",
                            style={"color": COLORS["text_muted"], "fontSize": "11px",
                                   "textTransform": "uppercase", "letterSpacing": "1px",
                                   "marginBottom": "12px"}),
                    dcc.Graph(id="features-plot", style={"height": "260px"},
                              config={"displayModeBar": False}),
                ]),
                html.Div(style={**CARD_STYLE, "marginTop": "-8px", "padding": "12px 16px"}, children=[
                    html.Div(id="feature-interpretation",
                             style={"color": "#C9D1D9", "fontSize": "13px", "lineHeight": "1.8"}),
                ]),
            ], md=7),
            dbc.Col([
                html.Div(style=CARD_STYLE, children=[
                    html.H6("Alert Zone Detail",
                            style={"color": COLORS["text_muted"], "fontSize": "11px",
                                   "textTransform": "uppercase", "letterSpacing": "1px",
                                   "marginBottom": "12px"}),
                    html.Div(id="alert-zone-table"),
                ]),
            ], md=5),
        ]),                                      # closes dbc.Row

        html.Div(style=CARD_STYLE, children=[
            html.H6("RECOMMENDATIONS", style={"color": "#C9D1D9", "fontSize": "11px",
                     "textTransform": "uppercase", "letterSpacing": "1px",
                     "marginBottom": "16px", "fontWeight": "600"}),
            html.Div(id="recommendations-panel"),
        ]),                                      # closes recommendations card
        
        # Tooltips
        dbc.Tooltip("Mean fatigue score during the first 5 minutes. "
                    "Low < 0.2 | Moderate 0.2–0.4 | High > 0.4",
                    target="baseline-card", placement="bottom"),
        dbc.Tooltip("Measures how quickly attention recovers after fatigue peaks. "
                    "Derived from recovery slope / drop magnitude. "
                    "Heuristic metric. Higher = better recovery.",
                    target="aes-card", placement="bottom"),
        dbc.Tooltip("Consistency of fatigue score across the session. "
                    "Based on coefficient of variation. "
                    "Higher = more stable cognitive state.",
                    target="stability-card", placement="bottom"),
        dbc.Tooltip("Time when fatigue first exceeded baseline + 1SD "
                    "for 3+ consecutive windows. Earlier = worse.",
                    target="fatigue-onset-card", placement="bottom"),
        dbc.Tooltip(
    "Total time where fatigue score exceeded the alert threshold — "
    "i.e. time during which the system would have raised a fatigue warning. "
    "Higher = more sustained high-fatigue state.",
    target="alert-time-card", placement="bottom"
),

    ])                                           # closes outer html.Div
                                               
def _validation_tab_layout():
    """Cross-dataset validation results tab."""
    results_path = Path("outputs/reports/seedvig_results.json")

    if not results_path.exists():
        return html.Div(style={"padding": "40px", "textAlign": "center"}, children=[
            html.H4("No validation results found",
                    style={"color": COLORS["text_muted"]}),
            html.P("Run python run_seedvig_validation.py first",
                   style={"color": COLORS["text_muted"], "fontFamily": "monospace"}),
        ])

    import json
    with open(results_path) as f:
        results = json.load(f)

    sessions   = results["sessions"]
    rs         = [s["pearson_r"] for s in sessions]
    maes       = [s["mae"] for s in sessions]
    mean_r     = results["mean_pearson_r"]
    mean_mae   = results["mean_mae"]
    full_names = [s["name"] for s in sessions]
    n_valid    = results["n_valid"]
    n_total    = results["n_total"]
    n_pos      = results["n_positive"]

    def shorten_name(n):
        parts = n.split("_")
        num  = parts[0]
        time = parts[-1] if parts[-1] in ("noon", "night") else ""
        return f"S{num}-{time}" if time else f"S{num}"

    names = [shorten_name(n) for n in full_names]

    # computed before return — no assignments inside html calls
    r_status = "Moderate correlation" if mean_r > 0.5 else \
               "Weak to moderate correlation" if mean_r > 0.3 else \
               "Weak correlation" if mean_r > 0.15 else \
               "Little or no correlation"
    r_color  = COLORS["green"] if mean_r > 0.5 else \
               COLORS["yellow"] if mean_r > 0.15 else \
               COLORS["orange"]

    colors_bar = [COLORS["green"] if r > 0 else COLORS["red"] for r in rs]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=names, y=rs,
        marker_color=colors_bar,
        text=[f"{r:.3f}" for r in rs],
        textposition="outside",
        name="Pearson r"
    ))
    fig.add_hline(y=mean_r, line=dict(color=COLORS["blue"], width=2, dash="dash"),
                  annotation_text=f"Mean r={mean_r:.3f}",
                  annotation_font_color=COLORS["blue"])
    fig.add_hline(y=0, line=dict(color=COLORS["text_muted"], width=1))
    fig.update_layout(
        paper_bgcolor=COLORS["bg_card"], plot_bgcolor=COLORS["bg_card"],
        font=dict(color=COLORS["text"], family="IBM Plex Mono"),
        xaxis=dict(tickangle=-45, gridcolor=COLORS["border"]),
        yaxis=dict(title="Pearson r", gridcolor=COLORS["border"],
                   range=[-0.7, 0.9]),
        margin=dict(l=50, r=20, t=30, b=120),
        height=420,
        showlegend=False,
    )

    return html.Div([
        # Summary cards
        dbc.Row([
            dbc.Col(html.Div(style={**CARD_STYLE, "textAlign": "center"}, children=[
                html.Div("DATASET", style={"color": COLORS["text_muted"],
                          "fontSize": "10px", "letterSpacing": "1px"}),
                html.Div("SEED-VIG", style={"fontSize": "20px",
                          "fontWeight": "700", "color": COLORS["blue"]}),
                html.Div("Forehead EEG · PERCLOS labels",
                         style={"color": COLORS["text_muted"], "fontSize": "10px"}),
            ]), md=2),
            dbc.Col(html.Div(style={**CARD_STYLE, "textAlign": "center"}, children=[
                html.Div("SESSIONS", style={"color": COLORS["text_muted"],
                          "fontSize": "10px", "letterSpacing": "1px"}),
                html.Div(f"{n_valid}/{n_total}", style={"fontSize": "26px",
                          "fontWeight": "700", "color": COLORS["blue"]}),
                html.Div("valid sessions", style={"color": COLORS["text_muted"],
                          "fontSize": "10px"}),
            ]), md=2),
            dbc.Col(html.Div(style={**CARD_STYLE, "textAlign": "center"}, children=[
                html.Div("MEAN PEARSON R", style={"color": "#C9D1D9",
                          "fontSize": "10px", "letterSpacing": "1px",
                          "fontWeight": "600", "marginBottom": "8px"}),
                html.Div(f"{mean_r:.3f}", style={"fontSize": "26px",
                          "fontWeight": "700", "color": "#FFFFFF", "marginBottom": "4px"}),
                html.Div("zero-shot cross-dataset", style={"color": "#8B949E",
                          "fontSize": "10px", "marginBottom": "4px"}),
                html.Div(r_status, style={"color": r_color,
                          "fontSize": "11px", "fontWeight": "600"}),
            ]), md=2),
            dbc.Col(html.Div(style={**CARD_STYLE, "textAlign": "center"}, children=[
                html.Div("MEAN MAE", style={"color": COLORS["text_muted"],
                          "fontSize": "10px", "letterSpacing": "1px"}),
                html.Div(f"{mean_mae:.3f}", style={"fontSize": "26px",
                          "fontWeight": "700", "color": COLORS["blue"]}),
                html.Div("fatigue score error", style={"color": COLORS["text_muted"],
                          "fontSize": "10px"}),
            ]), md=2),
            dbc.Col(html.Div(style={**CARD_STYLE, "textAlign": "center"}, children=[
                html.Div("POSITIVE SESSIONS", style={"color": COLORS["text_muted"],
                          "fontSize": "10px", "letterSpacing": "1px"}),
                html.Div(f"{n_pos}/{n_valid}", style={"fontSize": "26px",
                          "fontWeight": "700", "color": COLORS["green"]}),
                html.Div("sessions with r > 0", style={"color": COLORS["text_muted"],
                          "fontSize": "10px"}),
            ]), md=2),
            dbc.Col(html.Div(style={**CARD_STYLE, "textAlign": "center"}, children=[
                html.Div("TRAINING DATA", style={"color": COLORS["text_muted"],
                          "fontSize": "10px", "letterSpacing": "1px"}),
                html.Div("Cao et al.", style={"fontSize": "20px",
                          "fontWeight": "700", "color": COLORS["blue"]}),
                html.Div("RT-based · 13 recordings", style={"color": COLORS["text_muted"],
                          "fontSize": "10px"}),
            ]), md=2),
        ], style={"marginBottom": "16px"}),

        # Bar chart
        html.Div(style=CARD_STYLE, children=[
            html.H6("Per-Session Pearson r — SEED-VIG Zero-Shot Validation",
                    style={"color": COLORS["text_muted"], "fontSize": "11px",
                           "textTransform": "uppercase", "letterSpacing": "1px",
                           "marginBottom": "12px"}),
            html.P("Green = positive correlation. "
                   "Red = negative correlation. "
                   "Blue dashed = mean.",
                   style={"color": COLORS["text_muted"], "fontSize": "11px",
                          "marginBottom": "8px"}),
            dcc.Graph(figure=fig, config={"displayModeBar": False}),
        ]),

        # Interpretation
        html.Div(style=CARD_STYLE, children=[
            html.H6("Interpretation",
                    style={"color": COLORS["text_muted"], "fontSize": "11px",
                           "textTransform": "uppercase", "letterSpacing": "1px",
                           "marginBottom": "12px"}),
            html.P([
                "Model trained on ",
                html.Strong("Cao et al. RT-based EEG"),
                " (13 recordings, 12 unique, driving simulation) and tested ",
                html.Strong("zero-shot"),
                " on ",
                html.Strong("SEED-VIG PERCLOS-based vigilance EEG"),
                f" ({n_total} sessions). Mean Pearson r={mean_r:.3f}, with "
                f"{n_pos}/{n_valid} sessions positive (r range: "
                f"{min(rs):.3f}–{max(rs):.3f}). This is a proof of concept: "
                "leave-one-subject-out performance within the Cao data is weak "
                "(r = 0.200, or 0.095 after removing a duplicated recording), "
                "spectral entropy is approximated on SEED-VIG by a gamma/total ratio, and "
                "the model does not yet beat its best single feature."
            ], style={"color": COLORS["text"], "fontSize": "15px", "lineHeight": "1.9"}),
        ]),
    ])
def _shap_tab_layout():
    """SHAP explainability tab."""
    processed = Path(DATA_PROCESSED)
    sessions  = sorted(processed.glob("session_sub*.pkl"))

    if not sessions:
        return html.Div(html.P("No sessions found. Run main.py first.",
                               style={"color": COLORS["text_muted"],
                                      "padding": "40px"}))

    options = []
    for s in sessions:
        num = int(s.stem.replace("session_sub", ""))
        options.append({"label": f"Subject {num:02d}", "value": num})

    return html.Div ([
        # Subject selector
        dbc.Row([
            dbc.Col([
                html.Label("Select Subject",
                           style={"color": COLORS["text_muted"],
                                  "fontSize": "11px",
                                  "textTransform": "uppercase",
                                  "letterSpacing": "1px"}),
                dcc.Dropdown(id="shap-subject-dropdown",
                             options=options,
                             value=options[0]["value"] if options else None,
                             style={"backgroundColor": COLORS["bg_card2"],
                                    "color": "#000000",
                                    "border": f"1px solid {COLORS['border']}" }),
            ], md=3),
        ], style={"marginBottom": "20px"}),

        # Explanation box
        html.Div(style={**CARD_STYLE,
                        "borderLeft": f"4px solid {COLORS['blue']}",
                        "marginBottom": "16px"}, children=[
            html.P([
    html.Strong("What is SHAP? "),
    "SHAP (SHapley Additive exPlanations) computes exactly how much "
    "each EEG feature contributed to each fatigue prediction. "
    "Unlike the feature time-series panel (which only shows feature values), "
    "SHAP shows true attribution — how much each feature ",
    html.Em("pushed the prediction up or down"),
    " from the model's baseline prediction."
],
style={
    "color": COLORS["text_muted"],
    "fontSize": "12px",
    "margin": "0",
    "lineHeight": "1.7"
})
        ]),

        # SHAP plots
        dcc.Loading(children=[
            html.Div(id="shap-content"),
        ], type="dot", color=COLORS["blue"]),
    ]) 
# ─── Callbacks ────────────────────────────────────────────────────────────────

@app.callback(
    Output("subject-dropdown", "options"),
    Output("subject-dropdown", "value"),
    Input("subject-dropdown", "id"),
)
def populate_subjects(_):
    """Scan data/processed/ for available sessions and auto-select first."""
    processed = Path(DATA_PROCESSED)
    sessions = sorted(processed.glob("session_sub*.pkl"))
    options = []
    for s in sessions:
        num = int(s.stem.replace("session_sub", ""))
        options.append({"label": f"Subject {num:02d}", "value": num})
    default = options[0]["value"] if options else None
    return options, default


@app.callback(
    Output("session-data", "data"),
    Output("live-status", "children"),
    Output("live-status", "style"),
    Input("demo-btn", "n_clicks"),
    Input("subject-dropdown", "value"),
)
def load_session(demo_clicks, subject_id):
    """Load or generate session data."""
    ctx = dash.callback_context
    if not ctx.triggered:
        return dash.no_update, dash.no_update, dash.no_update

    trigger = ctx.triggered[0]["prop_id"]

    if "demo-btn" in trigger:
        data = _generate_demo_data()
        status = ("● DEMO LOADED", {"color": COLORS["yellow"], "fontSize": "12px"})
    elif subject_id is not None:
        model_path = Path(DATA_PROCESSED) / f"model_sub{int(subject_id):02d}.pkl"
        if model_path.exists():
            data = _load_subject_data(int(subject_id))
            status = ("● SUBJECT LOADED", {"color": COLORS["green"], "fontSize": "12px"})
        else:
            data = _generate_demo_data(seed=int(subject_id))
            status = ("● DEMO (no processed data)", {"color": COLORS["yellow"], "fontSize": "12px"})
    else:
        return dash.no_update, dash.no_update, dash.no_update

    return data, status[0], status[1]


@app.callback(
    Output("trajectory-plot", "figure"),
    Output("features-plot", "figure"),
    Output("session-duration-card", "children"),
    Output("baseline-card", "children"),
    Output("aes-card", "children"),
    Output("stability-card", "children"),
    Output("alert-time-card", "children"),
    Output("fatigue-onset-card", "children"),
    Output("alert-zone-table", "children"),
    Output("baseline-label", "children"),
    Output("feature-interpretation", "children"), 
    Output("trajectory-interpretation", "children"),  # ← new
    Output("fatigue-onset-label", "children"),
    Output("recommendations-panel", "children"),
    Input("session-data", "data"),
    Input("threshold-slider", "value"),
    prevent_initial_call=True,
)


def update_dashboard(data, threshold):
    if data is None:
        empty_fig = go.Figure().update_layout(
            paper_bgcolor=COLORS["bg_card"], plot_bgcolor=COLORS["bg_card"],
            font_color=COLORS["text_muted"]
        )
        return empty_fig, empty_fig, "—", "—", "—", "—", "—", "—", html.P("No data loaded."), "", "", "", "", ""
        #                                                                                            ↑ extra empty string for feature-interpretation

    t = np.array(data["t"])
    raw = np.array(data["raw_scores"])
    smoothed = np.array(data["smoothed_scores"])
    features_matrix = np.array(data["features"])
    feature_names = data["feature_names"]

    from src.trajectory.engine import (
        detect_alert_zones, compute_baseline, compute_degradation_depth,
        compute_degradation_pct, detect_fatigue_onset
    )
    alert_zones = detect_alert_zones(smoothed, t, threshold)
    baseline_mean, baseline_std = compute_baseline(raw)
    deg_depth = compute_degradation_depth(raw, baseline_mean)
    deg_pct = compute_degradation_pct(smoothed, threshold)
    infl_idx = detect_fatigue_onset(smoothed)
    infl_sec = float(t[infl_idx]) if infl_idx is not None else None

    traj_fig = _build_trajectory_figure(t, raw, smoothed, alert_zones, baseline_mean,
                                         baseline_std, infl_sec, threshold)
    feat_fig = _build_features_figure(t, features_matrix, feature_names)

    dur           = f"{(t[-1] - t[0]) / 60:.1f}"
    base          = f"{baseline_mean:.3f}"
    aes_val       = f"{data.get('aes', 50.0):.1f}"
    stab_val      = f"{data.get('stability_index', 50.0):.1f}"
    alert_time    = f"{sum(z.duration_sec for z in alert_zones) / 60:.1f}"
    infl          = f"{infl_sec / 60:.1f}" if infl_sec else "—"
    baseline_val  = float(base)
    baseline_label = "Low Baseline" if baseline_val < 0.2 else \
                     "Moderate Baseline" if baseline_val < 0.4 else \
                     "High Baseline"
    zone_table = _build_zone_table(alert_zones)
    
    # Fatigue onset label
    if infl_sec:
        infl_min_val = infl_sec / 60
        fatigue_onset_label = "Early Onset" if infl_min_val < 15 else \
                              "Mid-Session" if infl_min_val < 35 else \
                              "Late Onset"
        inflection_color = COLORS["red"] if infl_min_val < 15 else \
                           COLORS["yellow"] if infl_min_val < 35 else \
                           COLORS["green"]
    else:
        fatigue_onset_label = "Not Detected"
        inflection_color = COLORS["green"]

    fatigue_onset_label_div = html.Div(fatigue_onset_label, style={
        "fontSize": "11px", "fontWeight": "600", "color": inflection_color
    })

    # Feature interpretation
    feat_means   = np.mean(np.abs(features_matrix), axis=0)
    top_feat_idx = int(np.argmax(feat_means))
    top_feat     = feature_names[top_feat_idx].replace("_", " ").title()

    ta_idx  = feature_names.index("theta_alpha_ratio") \
              if "theta_alpha_ratio" in feature_names else 0
    ta_vals = features_matrix[:, ta_idx]
    ta_trend = "rising" if ta_vals[-10:].mean() > ta_vals[:10].mean() else "stable"

    feat_interp = html.Div([
        html.Span("Key driver: ", style={"color": "#8B949E", "fontWeight": "600"}),
        html.Span(f"{top_feat}  ", style={"color": "#FFFFFF", "fontWeight": "700"}),
        html.Span("  |  ", style={"color": "#30363D"}),
        html.Span("θ/α ratio trend: ", style={"color": "#8B949E", "fontWeight": "600"}),
        html.Span(f"{ta_trend}  ", style={
            "color": COLORS["red"] if ta_trend == "rising" else COLORS["green"],
            "fontWeight": "700"
        }),
        html.Span("  |  ", style={"color": "#30363D"}),
        html.Span("Rising θ/α = increasing mental fatigue. "
                  "Falling α power = reduced relaxation. "
                  "Rising spectral entropy = irregular brain state.",
                  style={"color": "#8B949E", "fontSize": "12px"}),
    ])
    # Trajectory interpretation
    from config import BASELINE_WINDOWS
    first_half  = float(np.mean(smoothed[:len(smoothed)//2]))
    second_half = float(np.mean(smoothed[len(smoothed)//2:]))
    trend = "worsening across the session" if second_half > first_half + 0.05 \
            else "improving across the session" if first_half > second_half + 0.05 \
            else "relatively stable across the session"

    traj_interp = (
        f"Fatigue trend: {trend}. "
        f"Baseline: {baseline_mean:.2f} (first {int(BASELINE_WINDOWS * 0.5)} min). "
        + (f"First sustained fatigue onset at {infl_sec/60:.1f} min. " if infl_sec else
           "No sustained fatigue onset detected. ")
        + (f"{len(alert_zones)} alert episode(s) totalling "
           f"{sum(z.duration_sec for z in alert_zones)/60:.1f} min above threshold."
           if alert_zones else "Subject maintained vigilance throughout.")
    )
    recommendations = _generate_recommendations(
        deg_pct, infl_sec, len(alert_zones),
        aes_val, stab_val, baseline_mean
    )

    return (traj_fig, feat_fig, dur, base, aes_val, stab_val,
            alert_time, infl, zone_table, baseline_label, feat_interp, traj_interp, fatigue_onset_label_div, recommendations)



@app.callback(
    Output("shap-content", "children"),
    Input("shap-subject-dropdown", "value"),
    prevent_initial_call=False,
)
def update_shap_tab(subject_id):
    if subject_id is None:
        return html.P("Select a subject.", style={"color": COLORS["text_muted"]})

    import pickle
    import plotly.graph_objects as go

    pkl_path = Path(DATA_PROCESSED) / f"session_sub{int(subject_id):02d}.pkl"
    if not pkl_path.exists():
        return html.P("Session data not found.",
                      style={"color": COLORS["text_muted"]})

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    importance   = data.get("shap_importance")
    shap_values  = data.get("shap_values")
    feature_names= data.get("feature_names", [])
    t            = np.array(data.get("t", []))

    if importance is None:
        return html.Div([
            html.P("SHAP data not found in session pickle.",
                   style={"color": COLORS["text_muted"]}),
            html.P("Run: python main.py --subject " + str(subject_id),
                   style={"color": COLORS["text_muted"],
                          "fontFamily": "monospace"}),
        ])

    shap_arr = np.array(shap_values)

    # ── Bar chart — global importance
    labels = [FEATURE_LABEL_MAP.get(f, f) for f in feature_names]
    values = [importance.get(l, 0) for l in labels]
    order  = np.argsort(values)
    sorted_labels = [labels[i] for i in order]
    sorted_values = [values[i] for i in order]

    bar_fig = go.Figure(go.Bar(
        x=sorted_values, y=sorted_labels,
        orientation="h",
        marker_color=[COLORS["red"] if v > max(sorted_values) * 0.5
                      else COLORS["blue"] for v in sorted_values],
        text=[f"{v:.4f}" for v in sorted_values],
        textposition="outside",
    ))
    bar_fig.update_layout(
        title="Global Feature Importance — Mean |SHAP|",
        paper_bgcolor=COLORS["bg_card"],
        plot_bgcolor=COLORS["bg_card"],
        font=dict(color=COLORS["text"], family="IBM Plex Mono"),
        xaxis=dict(title="Mean |SHAP value|", gridcolor=COLORS["border"]),
        yaxis=dict(gridcolor=COLORS["border"]),
        margin=dict(l=20, r=80, t=40, b=40),
        height=320,
    )

    # ── SHAP trajectory
    palette = [COLORS["blue"], COLORS["green"], COLORS["orange"],
               "#BC8CFF", COLORS["yellow"], COLORS["red"], "#26C6DA"]
    t_min   = t / 60

    traj_fig = go.Figure()
    traj_fig.add_hline(y=0, line=dict(color=COLORS["border"], width=1, dash="dash"))
    for i, (feat, color) in enumerate(zip(feature_names, palette)):
        label = FEATURE_LABEL_MAP.get(feat, feat)
        traj_fig.add_trace(go.Scatter(
            x=t_min, y=shap_arr[:, i],
            mode="lines", name=label,
            line=dict(color=color, width=1.3),
            opacity=0.85,
        ))
    traj_fig.update_layout(
        title="SHAP Values Over Time — Which Features Drove Each Prediction",
        paper_bgcolor=COLORS["bg_card"],
        plot_bgcolor=COLORS["bg_card"],
        font=dict(color=COLORS["text"], family="IBM Plex Mono"),
        xaxis=dict(title="Time (min)", gridcolor=COLORS["border"]),
        yaxis=dict(title="SHAP value (+= pushes fatigue up)",
                   gridcolor=COLORS["border"]),
        legend=dict(orientation="h", yanchor="top", y=1.12,
                    xanchor="left", x=0, font=dict(size=9)),
        margin=dict(l=50, r=20, t=60, b=40),
        height=360,
        hovermode="x unified",
    )

    # ── Interpretation text
    top_feature = list(importance.keys())[0]
    top_val     = list(importance.values())[0]
    second      = list(importance.keys())[1] if len(importance) > 1 else ""

    interp = (
        f"For Subject {subject_id:02d}, "
        f"{top_feature} was the dominant driver of fatigue predictions "
        f"(mean |SHAP| = {top_val:.4f}). "
        f"{second + ' was the second most influential feature. ' if second else ''}"
        "Positive SHAP values (above the dashed line) indicate the feature "
        "was pushing the fatigue score upward at that moment. "
        "Negative values indicate the feature was suppressing the prediction."
    )

    return html.Div([
        html.Div(style=CARD_STYLE, children=[
            html.H6("Feature Importance", style={"color": COLORS["text_muted"],
                     "fontSize": "11px", "textTransform": "uppercase",
                     "letterSpacing": "1px", "marginBottom": "8px"}),
            dcc.Graph(figure=bar_fig, config={"displayModeBar": False}),
        ]),
        html.Div(style=CARD_STYLE, children=[
            html.H6("SHAP Trajectory — Feature Contributions Over Time",
                    style={"color": COLORS["text_muted"], "fontSize": "11px",
                           "textTransform": "uppercase", "letterSpacing": "1px",
                           "marginBottom": "8px"}),
            dcc.Graph(figure=traj_fig, config={"displayModeBar": False}),
        ]),
        html.Div(style={**CARD_STYLE,
                        "borderLeft": f"4px solid {COLORS['blue']}"}, children=[
            html.P(interp, style={"color": COLORS["text_muted"],
                                   "fontSize": "13px", "lineHeight": "1.8",
                                   "margin": "0"}),
        ]),
    ])


# ─── Plot Builders ────────────────────────────────────────────────────────────

def _build_trajectory_figure(t, raw, smoothed, alert_zones, baseline_mean, baseline_std,
                               infl_sec, threshold):
    fig = go.Figure()
    t_min = t / 60

    for i, zone in enumerate(alert_zones, 1):
        fig.add_vrect(
            x0=zone.start_sec/60, x1=zone.end_sec/60,
            fillcolor=COLORS["red"], opacity=0.20,
            line_width=1, line_color=COLORS["red"],
        )
        zone_width_min = (zone.end_sec - zone.start_sec) / 60
        if zone_width_min > 1.0:
            mid = (zone.start_sec + zone.end_sec) / 2 / 60
            fig.add_annotation(
                x=mid, y=0.96,
                text=f"⚠ Episode {i}",
                showarrow=False,
                font=dict(color=COLORS["red"], size=9),
                xanchor="center", yanchor="top",
            )

    fig.add_hrect(y0=baseline_mean - baseline_std, y1=baseline_mean + baseline_std,
                  fillcolor=COLORS["green"], opacity=0.10, line_width=0)

    fig.add_trace(go.Scatter(
        x=t_min, y=raw, mode="lines",
        line=dict(color=COLORS["blue_light"], width=0.8), opacity=0.4,
        name="Raw score", hovertemplate="%{y:.3f}<extra>raw</extra>"
    ))
    fig.add_trace(go.Scatter(
        x=t_min, y=smoothed, mode="lines",
        line=dict(color=COLORS["blue"], width=2.5),
        name="Smoothed", hovertemplate="%{y:.3f}<extra>smoothed</extra>"
    ))
    fig.add_hline(y=threshold, line=dict(color=COLORS["red"], width=1, dash="dot"),
                  annotation_text=f"Alert ({threshold:.2f})",
                  annotation_font_color=COLORS["red"], annotation_font_size=10)

    if infl_sec is not None:
        infl_min = infl_sec / 60
        infl_score = float(smoothed[np.argmin(np.abs(t - infl_sec))])
        fig.add_trace(go.Scatter(
            x=[infl_min], y=[infl_score], mode="markers",
            marker=dict(color=COLORS["orange"], size=12, symbol="diamond",
                        line=dict(color=COLORS["bg_dark"], width=2)),
            name=f"Fatigue Onset ({infl_min:.1f} min)",
        ))
        fig.add_vline(x=infl_min, line=dict(color=COLORS["orange"], width=1.5, dash="dash"))

    fig.update_layout(
        paper_bgcolor=COLORS["bg_card"], plot_bgcolor=COLORS["bg_card"],
        font=dict(color=COLORS["text"], family="IBM Plex Mono"),
        margin=dict(l=50, r=20, t=20, b=40),
        legend=dict(orientation="h", yanchor="top", y=1.1, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        xaxis=dict(title="Time (min)", gridcolor=COLORS["border"],
                   zeroline=False, showline=True, linecolor=COLORS["border"]),
        yaxis=dict(title="Fatigue score", range=[0, 1], gridcolor=COLORS["border"],
                   zeroline=False, showline=True, linecolor=COLORS["border"],
                   tickformat=".2f"),
        hovermode="x unified",
    )
    return fig


def _build_features_figure(t, features_matrix, feature_names):
    t_min = t / 60
    fig = go.Figure()
    palette = [COLORS["blue"], COLORS["green"], COLORS["orange"],
               COLORS["purple"], COLORS["yellow"], COLORS["red"], "#26C6DA"]

    for i, name in enumerate(feature_names):
        sig = features_matrix[:, i]
        rng = sig.max() - sig.min()
        sig_norm = (sig - sig.min()) / rng if rng > 0 else sig * 0

        fig.add_trace(go.Scatter(
            x=t_min, y=sig_norm, mode="lines",
            line=dict(color=palette[i % len(palette)], width=1.2),
            name=name.replace("_", " "),
            opacity=0.85,
        ))

    fig.update_layout(
        paper_bgcolor=COLORS["bg_card"], plot_bgcolor=COLORS["bg_card"],
        font=dict(color=COLORS["text"], family="IBM Plex Mono"),
        margin=dict(l=50, r=20, t=10, b=40),
        legend=dict(orientation="h", yanchor="top", y=1.15, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(size=9)),
        xaxis=dict(title="Time (min)", gridcolor=COLORS["border"],
                   showline=True, linecolor=COLORS["border"]),
        yaxis=dict(title="Normalised value", range=[0, 1], gridcolor=COLORS["border"],
                   showline=True, linecolor=COLORS["border"]),
        hovermode="x unified",
    )
    return fig


def _build_zone_table(alert_zones):
    if not alert_zones:
     return html.Div([
        html.P("✓ No sustained fatigue detected",
               style={"color": COLORS["green"], "fontSize": "13px",
                      "fontWeight": "600", "marginBottom": "4px"}),
        html.P("Subject maintained vigilance throughout the session. "
               "Consider lowering the alert threshold to detect "
               "brief fatigue episodes.",
               style={"color": COLORS["text_muted"], "fontSize": "11px"}),
    ])
    rows = []
    header = html.Tr([
        html.Th("Start", style={"padding": "4px 8px"}),
        html.Th("End",   style={"padding": "4px 8px"}),
        html.Th("Peak",  style={"padding": "4px 8px"}),
        html.Th("Dur",   style={"padding": "4px 8px"}),
    ], style={"color": COLORS["text_muted"], "fontSize": "10px", "textTransform": "uppercase"})

    for zone in alert_zones:
        rows.append(html.Tr([
            html.Td(f"{zone.start_sec / 60:.1f}m", style={"padding": "3px 8px", "fontSize": "12px"}),
            html.Td(f"{zone.end_sec / 60:.1f}m",   style={"padding": "3px 8px", "fontSize": "12px"}),
            html.Td(f"{zone.peak_score:.3f}",
                    style={"padding": "3px 8px", "fontSize": "12px", "color": COLORS["red"]}),
            html.Td(f"{zone.duration_sec:.0f}s",    style={"padding": "3px 8px", "fontSize": "12px"}),
        ]))

    return html.Table(
        [header] + rows,
        style={"width": "100%", "borderCollapse": "collapse", "color": COLORS["text"]}
    )


# ─── Data Helpers ─────────────────────────────────────────────────────────────

def _generate_demo_data(seed: int = 42) -> dict:
    from src.trajectory.engine import smooth_trajectory
    from config import WINDOW_SAMPLES, SFREQ

    np.random.seed(seed)
    n = 80
    t = np.linspace(0, 2400, n)

    raw = (
        0.15
        + 0.00015 * t
        + 0.0000001 * t ** 2
        + 0.04 * np.random.randn(n)
    ).clip(0, 1).astype(np.float32)

    smoothed = smooth_trajectory(raw)

    feature_names = ["theta_alpha_ratio", "frontal_alpha_asymmetry",
                     "beta_suppression", "spectral_entropy",
                     "alpha_power_fp1", "alpha_power_fp2", "theta_power_fz"]
    features = np.column_stack([
        raw + 0.05 * np.random.randn(n),
        -0.1 * t / t.max() + 0.05 * np.random.randn(n),
        0.2 + 0.4 * raw + 0.05 * np.random.randn(n),
        0.5 - 0.2 * raw + 0.03 * np.random.randn(n),
        0.3 + 0.3 * np.random.randn(n),
        0.3 + 0.3 * np.random.randn(n),
        0.1 + 0.4 * raw + 0.04 * np.random.randn(n),
    ]).astype(np.float32)

    return {
        "t": t.tolist(),
        "raw_scores": raw.tolist(),
        "smoothed_scores": smoothed.tolist(),
        "features": features.tolist(),
        "feature_names": feature_names,
        "subject_id": seed,
    }


def _load_subject_data(subject_id: int) -> dict:
    import pickle
    path = Path(DATA_PROCESSED) / f"session_sub{subject_id:02d}.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)

@app.callback(
    Output("download-report", "data"),
    Output("report-btn", "children"),
    Output("report-btn", "color"),
    Input("report-btn", "n_clicks"),
    State("session-data", "data"),
    prevent_initial_call=True,
)
def generate_and_download_report(n_clicks, data):
    if not data or not n_clicks:
        return dash.no_update, "Generate Report", "secondary"

    try:
        import pickle
        import numpy as np
        from src.trajectory.engine import analyse_trajectory
        from src.reports.session_report import generate_report

        t           = np.array(data["t"])
        raw_scores  = np.array(data["raw_scores"])
        smoothed    = np.array(data["smoothed_scores"])
        subject_id  = data.get("subject_id", 0)
        feat_names  = data.get("feature_names", [])
        features    = np.array(data.get("features", []))

        # Rebuild TrajectoryResult from stored data
        result = analyse_trajectory(raw_scores, t, subject_id=subject_id)

        # Generate PDF
        pdf_path = generate_report(
            result,
            feature_names=feat_names,
            features_matrix=features if len(features) > 0 else None,
        )

        # Send file to browser for download
        return dcc.send_file(pdf_path), "✓ Downloaded", "success"

    except Exception as e:
        print(f"Report generation error: {e}")
        return dash.no_update, "⚠ Error", "danger"
# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\n  FrontalGuard Dashboard starting on http://localhost:{DASH_PORT}\n")
    app.run(debug=DASH_DEBUG, host=DASH_HOST, port=DASH_PORT)