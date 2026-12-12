"""
AquaScreen — Water Quality Prediction and Analysis
White-and-blue Streamlit web application with a top navigation bar,
custom vector SVG icons, smooth hover micro-interactions, interactive
potability screening with potable & unpotable demo presets, and benchmarks.
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# -----------------------------------------------------------------------------
# Page Configuration (Collapsed Sidebar / No Left Panel)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AquaScreen | Water Quality Prediction & Analysis",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -----------------------------------------------------------------------------
# Inline Vector SVG Icon Library (Crisp 2px Stroke, Theme-Adaptive)
# -----------------------------------------------------------------------------
ICONS = {
    "droplet": """<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"/></svg>""",
    "flask": """<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10 2v7.31"/><path d="M14 9.3V1.99"/><path d="M8.5 2h7"/><path d="M14 9.3a6.5 6.5 0 1 1-4 0"/><path d="M5.52 16h12.96"/></svg>""",
    "chart": """<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>""",
    "shield": """<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>""",
    "layers": """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>""",
    "sliders": """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>""",
    "cpu": """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2" ry="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>""",
    "database": """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>""",
    "activity": """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>""",
    "check": """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>""",
    "alert": """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>""",
    "arrow": """<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>""",
}

# -----------------------------------------------------------------------------
# White & Blue CSS (Left Sidebar Hidden + Top Navigation Bar + Top Offset)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --blue-950: #0a1f44;
        --blue-900: #0f2e66;
        --blue-700: #1d4ed8;
        --blue-600: #2563eb;
        --blue-500: #3b82f6;
        --blue-100: #dbeafe;
        --blue-50:  #eff6ff;
        --ice-bg:   #f8fbff;
        --white:    #ffffff;
        --slate-900:#0f172a;
        --slate-600:#475569;
        --slate-500:#64748b;
        --border:   #e2e8f0;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--slate-900);
    }

    .stApp {
        background-color: var(--white);
    }

    /* Keep Streamlit Cloud toolbar transparent and prevent clipping */
    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    /* Completely remove left sidebar and collapse toggle */
    section[data-testid="stSidebar"],
    div[data-testid="collapsedControl"],
    button[kind="headerNoPadding"] {
        display: none !important;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .block-container {
        padding-top: 4.2rem;
        padding-bottom: 3.5rem;
        max-width: 1180px;
    }

    /* Top Header & Status Bar */
    .top-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.85rem;
        padding: 0.75rem 1.15rem;
        margin-bottom: 1.1rem;
        background: var(--ice-bg);
        border: 1px solid var(--blue-100);
        border-radius: 16px;
    }
    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 0.7rem;
    }
    .brand-mark {
        width: 38px;
        height: 38px;
        border-radius: 10px;
        background: linear-gradient(135deg, #1d4ed8, #3b82f6);
        color: #ffffff;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 6px 14px rgba(37, 99, 235, 0.25);
        transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1);
    }
    .brand-lockup:hover .brand-mark {
        transform: scale(1.08) rotate(-4deg);
    }
    .brand-name {
        font-size: 1.12rem;
        font-weight: 800;
        color: var(--blue-950);
        letter-spacing: -0.02em;
        line-height: 1.1;
    }
    .brand-tag {
        font-size: 0.75rem;
        color: var(--slate-500);
        font-weight: 500;
    }
    .top-meta {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        flex-wrap: wrap;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.38rem 0.8rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: #ffffff;
        color: var(--blue-700);
        border: 1px solid var(--blue-100);
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #2563eb;
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.2);
    }
    .source-chip {
        font-size: 0.76rem;
        color: var(--slate-500);
        font-weight: 500;
    }

    /* Demo Banner */
    .demo-strip {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
        background: var(--blue-50);
        border: 1px solid var(--blue-100);
        border-radius: 12px;
        padding: 0.65rem 1rem;
        margin-bottom: 0.85rem;
    }
    .demo-strip-title {
        font-size: 0.85rem;
        font-weight: 700;
        color: var(--blue-950);
    }
    .demo-strip-sub {
        font-size: 0.78rem;
        color: var(--slate-600);
    }

    /* Hero Section */
    .hero-shell {
        background: linear-gradient(135deg, #ffffff 0%, #f0f7ff 55%, #dbeafe 100%);
        border: 1px solid #bfdbfe;
        border-radius: 22px;
        padding: 3.1rem 3.2rem;
        margin-top: 0.6rem;
        margin-bottom: 1.7rem;
        position: relative;
        overflow: hidden;
        box-shadow: 0 18px 45px rgba(15, 46, 102, 0.07);
    }
    .hero-shell::after {
        content: "";
        position: absolute;
        top: -80px;
        right: -80px;
        width: 300px;
        height: 300px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(37, 99, 235, 0.16) 0%, rgba(37, 99, 235, 0) 70%);
        pointer-events: none;
    }
    .hero-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        background: #ffffff;
        border: 1px solid #bfdbfe;
        color: var(--blue-700);
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.38rem 0.9rem;
        border-radius: 999px;
        margin-bottom: 1.1rem;
        box-shadow: 0 2px 8px rgba(37, 99, 235, 0.08);
    }
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        line-height: 1.14;
        color: var(--blue-950);
        letter-spacing: -0.025em;
        margin: 0 0 0.9rem 0;
        max-width: 760px;
    }
    .hero-title span {
        color: var(--blue-600);
    }
    .hero-subtitle {
        font-size: 1.06rem;
        line-height: 1.65;
        color: var(--slate-600);
        max-width: 700px;
        margin: 0;
    }

    /* Interactive Streamlit Buttons */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #1d4ed8, #2563eb);
        color: #ffffff;
        border: none;
        border-radius: 10px;
        padding: 0.62rem 1.2rem;
        font-weight: 600;
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.24);
        transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.28s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 26px rgba(37, 99, 235, 0.34);
    }
    div.stButton > button[kind="secondary"] {
        background: #ffffff;
        color: var(--blue-700);
        border: 1.5px solid #bfdbfe;
        border-radius: 10px;
        padding: 0.62rem 1.2rem;
        font-weight: 600;
        transition: all 0.28s cubic-bezier(0.22, 1, 0.36, 1);
    }
    div.stButton > button[kind="secondary"]:hover {
        background: var(--blue-50);
        border-color: var(--blue-600);
        transform: translateY(-2px);
    }

    /* Section Headings */
    .section-kicker {
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: var(--blue-600);
        margin: 1.8rem 0 0.2rem 0;
    }
    .section-title {
        font-size: 1.4rem;
        font-weight: 800;
        color: var(--blue-950);
        letter-spacing: -0.015em;
        margin: 0 0 1rem 0;
    }

    /* Reusable Smooth Icon Badge */
    .icon-badge {
        width: 44px;
        height: 44px;
        border-radius: 12px;
        background: var(--blue-50);
        color: var(--blue-700);
        border: 1px solid var(--blue-100);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 0.85rem;
        transition:
            background-color 0.32s cubic-bezier(0.22, 1, 0.36, 1),
            color 0.32s cubic-bezier(0.22, 1, 0.36, 1),
            transform 0.32s cubic-bezier(0.22, 1, 0.36, 1),
            box-shadow 0.32s ease;
    }

    /* KPI Cards with Smooth Icon Interaction */
    .kpi-card {
        background: var(--white);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.35rem 1.4rem;
        height: 100%;
        box-shadow: 0 4px 16px rgba(15, 46, 102, 0.03);
        transition:
            transform 0.32s cubic-bezier(0.22, 1, 0.36, 1),
            border-color 0.32s ease,
            box-shadow 0.32s ease;
    }
    .kpi-card:hover {
        transform: translateY(-5px);
        border-color: var(--blue-500);
        box-shadow: 0 16px 32px rgba(37, 99, 235, 0.12);
    }
    .kpi-card:hover .icon-badge {
        background: var(--blue-700);
        color: #ffffff;
        border-color: var(--blue-700);
        transform: scale(1.08) rotate(-4deg);
        box-shadow: 0 8px 18px rgba(29, 78, 216, 0.28);
    }
    .kpi-value {
        font-size: 1.9rem;
        font-weight: 800;
        color: var(--blue-950);
        letter-spacing: -0.02em;
        line-height: 1.1;
    }
    .kpi-label {
        font-size: 0.88rem;
        font-weight: 600;
        color: var(--slate-900);
        margin-top: 0.35rem;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: var(--slate-500);
        margin-top: 0.2rem;
    }

    /* Capability Cards */
    .feature-card {
        background: var(--ice-bg);
        border: 1px solid var(--blue-100);
        border-radius: 16px;
        padding: 1.55rem 1.5rem;
        height: 100%;
        transition:
            transform 0.32s cubic-bezier(0.22, 1, 0.36, 1),
            background-color 0.32s ease,
            border-color 0.32s ease,
            box-shadow 0.32s ease;
    }
    .feature-card:hover {
        background: var(--white);
        transform: translateY(-5px);
        border-color: var(--blue-600);
        box-shadow: 0 18px 36px rgba(37, 99, 235, 0.11);
    }
    .feature-card:hover .icon-badge {
        background: var(--blue-600);
        color: #ffffff;
        border-color: var(--blue-600);
        transform: scale(1.1) translateY(-2px);
        box-shadow: 0 10px 20px rgba(37, 99, 235, 0.28);
    }
    .feature-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--blue-950);
        margin-bottom: 0.45rem;
    }
    .feature-desc {
        font-size: 0.9rem;
        line-height: 1.6;
        color: var(--slate-600);
        margin: 0;
    }

    /* Pipeline Step Cards with Interactive Arrow Motion */
    .step-card {
        background: var(--white);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.35rem 1.35rem;
        height: 100%;
        transition:
            transform 0.32s cubic-bezier(0.22, 1, 0.36, 1),
            border-color 0.32s ease,
            box-shadow 0.32s ease;
    }
    .step-card:hover {
        transform: translateY(-4px);
        border-color: var(--blue-500);
        box-shadow: 0 14px 28px rgba(37, 99, 235, 0.10);
    }
    .step-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.85rem;
    }
    .step-num {
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: var(--blue-700);
        background: var(--blue-50);
        border: 1px solid var(--blue-100);
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        transition: background-color 0.3s ease, color 0.3s ease;
    }
    .step-arrow {
        color: var(--blue-500);
        display: inline-flex;
        transition: transform 0.3s cubic-bezier(0.22, 1, 0.36, 1), color 0.3s ease;
    }
    .step-card:hover .step-num {
        background: var(--blue-700);
        color: #ffffff;
        border-color: var(--blue-700);
    }
    .step-card:hover .step-arrow {
        transform: translateX(5px);
        color: var(--blue-700);
    }
    .step-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: var(--blue-950);
        margin-bottom: 0.35rem;
    }
    .step-text {
        font-size: 0.85rem;
        line-height: 1.55;
        color: var(--slate-600);
        margin: 0;
    }

    /* Safety Notice Banner */
    .safety-card {
        display: flex;
        align-items: flex-start;
        gap: 1rem;
        background: var(--ice-bg);
        border: 1px solid #bfdbfe;
        border-left: 4px solid var(--blue-700);
        border-radius: 14px;
        padding: 1.25rem 1.45rem;
        margin-top: 2rem;
    }
    .safety-icon {
        color: var(--blue-700);
        flex-shrink: 0;
        margin-top: 2px;
    }
    .safety-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: var(--blue-950);
        margin: 0 0 0.3rem 0;
    }
    .safety-body {
        font-size: 0.88rem;
        line-height: 1.6;
        color: var(--slate-600);
        margin: 0;
    }

    /* Prediction Output Cards: Blue for Potable, Red for Unpotable */
    .result-potable {
        background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
        border: 1.5px solid #3b82f6;
        border-left: 6px solid #1d4ed8;
        border-radius: 14px;
        padding: 1.35rem 1.55rem;
        margin-top: 1.1rem;
        box-shadow: 0 10px 24px rgba(37, 99, 235, 0.12);
    }
    .result-unpotable {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border: 1.5px solid #ef4444;
        border-left: 6px solid #dc2626;
        border-radius: 14px;
        padding: 1.35rem 1.55rem;
        margin-top: 1.1rem;
        box-shadow: 0 10px 24px rgba(220, 38, 38, 0.12);
    }
    .result-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.6rem;
        margin-bottom: 0.55rem;
    }
    .result-title-wrap {
        display: flex;
        align-items: center;
        gap: 0.55rem;
    }
    .score-pill-blue {
        display: inline-flex;
        align-items: center;
        padding: 0.32rem 0.85rem;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 700;
        background: #1d4ed8;
        color: #ffffff;
    }
    .score-pill-red {
        display: inline-flex;
        align-items: center;
        padding: 0.32rem 0.85rem;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 700;
        background: #dc2626;
        color: #ffffff;
    }
    .score-track {
        width: 100%;
        height: 10px;
        background: rgba(255, 255, 255, 0.85);
        border-radius: 999px;
        overflow: hidden;
        margin-top: 0.85rem;
    }
    .score-fill-blue {
        height: 100%;
        background: linear-gradient(90deg, #1d4ed8, #3b82f6);
        border-radius: 999px;
    }
    .score-fill-red {
        height: 100%;
        background: linear-gradient(90deg, #b91c1c, #ef4444);
        border-radius: 999px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Data & Model Loaders (Supports Root, saved_models/, & Auto-Train Fallback)
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent


def resolve_artifact(filename: str) -> Path:
    root_candidate = BASE_DIR / filename
    if root_candidate.exists():
        return root_candidate
    nested_candidate = BASE_DIR / "saved_models" / filename
    if nested_candidate.exists():
        return nested_candidate
    return root_candidate


MODEL_PATH = resolve_artifact("best_water_potability_model.joblib")
META_PATH = resolve_artifact("model_metadata.json")
DATA_PATH = BASE_DIR / "water_potability.csv"

FEATURE_COLS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

DEMO_SAMPLES = {
    "Potable Demo (Safe Profile)": {
        "ph": 9.44,
        "Hardness": 145.80,
        "Solids": 13168.53,
        "Chloramines": 9.44,
        "Sulfate": 310.58,
        "Conductivity": 592.66,
        "Organic_carbon": 8.61,
        "Trihalomethanes": 77.58,
        "Turbidity": 3.88,
        "miss_ph": False,
        "miss_sulf": False,
    },
    "Unpotable Demo (High Risk)": {
        "ph": 3.80,
        "Hardness": 295.00,
        "Solids": 48000.00,
        "Chloramines": 11.40,
        "Sulfate": 455.00,
        "Conductivity": 690.00,
        "Organic_carbon": 24.00,
        "Trihalomethanes": 112.00,
        "Turbidity": 6.10,
        "miss_ph": False,
        "miss_sulf": False,
    },
}

BENCHMARK_DF = pd.DataFrame(
    [
        {"Model": "SVM (RBF)", "CV ROC-AUC (%)": 70.36, "Test Acc (%)": 62.20, "Test F1 (%)": 51.18, "Precision (%)": 51.59, "Recall (%)": 50.78, "False Positives": "122 / 400"},
        {"Model": "Extra Trees", "CV ROC-AUC (%)": 70.14, "Test Acc (%)": 66.77, "Test F1 (%)": 45.50, "Precision (%)": 63.19, "Recall (%)": 35.55, "False Positives": "53 / 400"},
        {"Model": "Random Forest", "CV ROC-AUC (%)": 69.28, "Test Acc (%)": 63.87, "Test F1 (%)": 48.59, "Precision (%)": 54.63, "Recall (%)": 43.75, "False Positives": "93 / 400"},
        {"Model": "HistGradientBoosting", "CV ROC-AUC (%)": 66.90, "Test Acc (%)": 63.87, "Test F1 (%)": 50.73, "Precision (%)": 54.22, "Recall (%)": 47.66, "False Positives": "103 / 400"},
        {"Model": "KNN (k=15)", "CV ROC-AUC (%)": 66.10, "Test Acc (%)": 62.04, "Test F1 (%)": 33.24, "Precision (%)": 52.99, "Recall (%)": 24.22, "False Positives": "55 / 400"},
        {"Model": "Logistic Regression", "CV ROC-AUC (%)": 47.68, "Test Acc (%)": 52.44, "Test F1 (%)": 46.58, "Precision (%)": 41.46, "Recall (%)": 53.12, "False Positives": "192 / 400"},
    ]
)

RF_IMPORTANCE_DF = pd.DataFrame(
    {
        "Feature": ["ph", "Sulfate", "Hardness", "Chloramines", "Solids", "Conductivity", "Turbidity", "Organic_carbon", "Trihalomethanes"],
        "Importance (%)": [13.26, 12.85, 12.28, 11.58, 11.20, 10.01, 9.76, 9.55, 9.53],
    }
).set_index("Feature")


@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass

    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        fallback_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )
        fallback_pipeline.fit(df[FEATURE_COLS], df["Potability"])
        return fallback_pipeline

    return None


@st.cache_data
def load_metadata():
    if META_PATH.exists():
        try:
            return json.loads(META_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


@st.cache_data
def load_dataset():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None


def predict_sample(model, sample_dict: dict) -> tuple[int, float]:
    input_df = pd.DataFrame([sample_dict])
    pred = int(model.predict(input_df)[0])
    if hasattr(model, "predict_proba"):
        prob_potable = float(model.predict_proba(input_df)[0, 1])
    else:
        score = float(model.decision_function(input_df)[0])
        prob_potable = float(1.0 / (1.0 + np.exp(-score)))
    return pred, prob_potable


def render_prediction_card(pred: int, prob_potable: float):
    potable_pct = min(max(prob_potable * 100.0, 0.0), 100.0)
    unpotable_pct = min(max((1.0 - prob_potable) * 100.0, 0.0), 100.0)

    if pred == 1:
        st.markdown(
            f"""
            <div class="result-potable">
                <div class="result-header">
                    <div class="result-title-wrap">
                        <span style="color:#1d4ed8; display:inline-flex;">{ICONS['check']}</span>
                        <span style="font-size:1.08rem; font-weight:800; color:#1e3a8a;">
                            Screening Output: Potable (Class 1)
                        </span>
                    </div>
                    <span class="score-pill-blue">Potability Score: {potable_pct:.2f}%</span>
                </div>
                <div style="font-size:0.9rem; color:#1e40af; line-height:1.55;">
                    Model predicts <strong>Potable</strong> with a <strong>{potable_pct:.2f}%</strong> confidence score.
                    Use strictly as an early physicochemical screen; verify with certified lab analysis.
                </div>
                <div class="score-track">
                    <div class="score-fill-blue" style="width:{potable_pct:.2f}%;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result-unpotable">
                <div class="result-header">
                    <div class="result-title-wrap">
                        <span style="color:#dc2626; display:inline-flex;">{ICONS['alert']}</span>
                        <span style="font-size:1.08rem; font-weight:800; color:#7f1d1d;">
                            Screening Output: Unpotable (Class 0)
                        </span>
                    </div>
                    <span class="score-pill-red">Unpotable Risk Score: {unpotable_pct:.2f}% (Potable: {potable_pct:.2f}%)</span>
                </div>
                <div style="font-size:0.9rem; color:#991b1b; line-height:1.55;">
                    Model predicts <strong>Unpotable</strong> (estimated potable probability: <strong>{potable_pct:.2f}%</strong>).
                    Flagged for treatment review or accredited laboratory verification.
                </div>
                <div class="score-track">
                    <div class="score-fill-red" style="width:{unpotable_pct:.2f}%;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# -----------------------------------------------------------------------------
# Top Navigation Bar (No Left Panel)
# -----------------------------------------------------------------------------
PAGES = ["Overview", "Potability Predictor", "Model Benchmarks", "Methodology & Safety"]
if "page" not in st.session_state:
    st.session_state["page"] = "Overview"


def go_to(page_name: str):
    st.session_state["page"] = page_name


pipeline_ready = MODEL_PATH.exists() or DATA_PATH.exists()
status_label = "Pipeline Ready" if pipeline_ready else "Dataset Missing"

st.markdown(
    f"""
    <div class="top-bar">
        <div class="brand-lockup">
            <div class="brand-mark">{ICONS['droplet']}</div>
            <div>
                <div class="brand-name">AquaScreen</div>
                <div class="brand-tag">Water Quality Intelligence</div>
            </div>
        </div>
        <div class="top-meta">
            <span class="source-chip">water_potability.csv &bull; 3,276 samples</span>
            <div class="status-pill">
                <span class="status-dot"></span>
                <span>{status_label}</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

nav_cols = st.columns(len(PAGES))
for col, page_name in zip(nav_cols, PAGES):
    btn_type = "primary" if st.session_state["page"] == page_name else "secondary"
    if col.button(page_name, key=f"nav_{page_name}", type=btn_type, use_container_width=True):
        if st.session_state["page"] != page_name:
            go_to(page_name)
            st.rerun()


# =============================================================================
# PAGE 1: WHITE & BLUE LANDING PAGE
# =============================================================================
def render_home():
    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-eyebrow">{ICONS['droplet']} Machine Learning Screening Platform &bull; VOIS Major Project</div>
            <h1 class="hero-title">Water Quality <span>Prediction &amp; Analysis</span></h1>
            <p class="hero-subtitle">
                Evaluate drinking-water potability across nine physicochemical measurements using a leak-free
                scikit-learn pipeline—combining automated median imputation, six-model cross-validation,
                and transparent safety diagnostics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta1, cta2, _ = st.columns([1.35, 1.35, 2.3])
    with cta1:
        if st.button("Launch Potability Predictor", type="primary", use_container_width=True):
            go_to("Potability Predictor")
            st.rerun()
    with cta2:
        if st.button("View Model Benchmarks", type="secondary", use_container_width=True):
            go_to("Model Benchmarks")
            st.rerun()

    st.markdown('<div class="section-kicker">Dataset &amp; Evaluation</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Project Metrics at a Glance</div>', unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        ("database", "3,276", "Water Samples", "9 numeric features, 0 duplicates"),
        ("sliders", "38.61%", "Incomplete Rows", "Handled via train-only imputation"),
        ("activity", "70.36%", "Top CV ROC-AUC", "Class-balanced RBF SVM pipeline"),
        ("shield", "66.77%", "Top Test Accuracy", "Extra Trees, 53/400 False Positives"),
    ]
    for col, (icon_key, val, label, sub) in zip([k1, k2, k3, k4], kpis):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="icon-badge">{ICONS[icon_key]}</div>
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-kicker">Capabilities</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Built for Clear Analysis &amp; Screening</div>', unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3)
    features = [
        (
            "flask",
            "Live Physicochemical Screening",
            "Test custom water parameters or compare side-by-side Potable vs. Unpotable demo profiles across all nine physicochemical indicators.",
        ),
        (
            "chart",
            "Six-Model Benchmark Explorer",
            "Compare SVM, Extra Trees, Random Forest, HistGradientBoosting, KNN, and Logistic Regression side by side on ROC-AUC, F1-score, precision, recall, and false positives.",
        ),
        (
            "shield",
            "Transparent Safety Diagnostics",
            "Inspect where models succeed and where they fall short, highlighting why physicochemical ML supports early prioritization rather than laboratory certification.",
        ),
    ]
    for col, (icon_key, title, desc) in zip([f1, f2, f3], features):
        with col:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div class="icon-badge">{ICONS[icon_key]}</div>
                    <div class="feature-title">{title}</div>
                    <p class="feature-desc">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-kicker">Architecture</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Leak-Free Machine Learning Workflow</div>', unsafe_allow_html=True)

    s1, s2, s3, s4 = st.columns(4)
    steps = [
        ("STEP 01", "Stratified Split", "80/20 split (2,620 train / 656 test) preserving the 60.99% / 39.01% class ratio."),
        ("STEP 02", "Pipeline Cleaning", "Median imputation and z-score scaling fit strictly inside each training fold."),
        ("STEP 03", "Cross-Validation", "5-fold Stratified CV benchmarking six classifiers on imbalance-aware metrics."),
        ("STEP 04", "Saved Inference", "Top pipeline exported via joblib for repeatable screening on new water profiles."),
    ]
    for col, (num, title, text) in zip([s1, s2, s3, s4], steps):
        with col:
            st.markdown(
                f"""
                <div class="step-card">
                    <div class="step-top">
                        <span class="step-num">{num}</span>
                        <span class="step-arrow">{ICONS['arrow']}</span>
                    </div>
                    <div class="step-title">{title}</div>
                    <p class="step-text">{text}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        f"""
        <div class="safety-card">
            <div class="safety-icon">{ICONS['alert']}</div>
            <div>
                <div class="safety-title">Laboratory Safety Boundary</div>
                <p class="safety-body">
                    Predictions in AquaScreen are for educational and early-screening purposes only.
                    This dataset covers nine physicochemical indicators and excludes biological pathogens
                    (<em>E. coli</em>, fecal coliforms, viruses), heavy metals (lead, arsenic), and nitrates.
                    Certified laboratory testing is always required before declaring water safe to drink.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# PAGE 2: LIVE POTABILITY PREDICTOR (Both Potable & Unpotable Demos + Form)
# =============================================================================
def render_predictor():
    st.markdown('<div class="section-kicker">Inference</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Live Water Potability Screening</div>', unsafe_allow_html=True)
    st.write("Test both Potable and Unpotable demo profiles below, or enter custom physicochemical parameters to run live inference.")

    model = load_model()
    if model is None:
        st.info(
            "Neither `best_water_potability_model.joblib` nor `water_potability.csv` was found "
            "in the project directory."
        )
        return

    defaults = DEMO_SAMPLES["Potable Demo (Safe Profile)"]
    for k, v in defaults.items():
        st.session_state.setdefault(f"in_{k}", v)

    st.markdown(
        """
        <div class="demo-strip">
            <span class="demo-strip-title">Quick Demo: Potable &amp; Unpotable Samples</span>
            <span class="demo-strip-sub">Click a preset to load its parameters, or click "Show Both Predictions" to compare side by side</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    demo_triggered = False
    show_both = False
    d1, d2, d3 = st.columns(3)
    with d1:
        if st.button("Potable Demo (Safe Profile)", key="btn_demo_potable", type="secondary", use_container_width=True):
            for k, v in DEMO_SAMPLES["Potable Demo (Safe Profile)"].items():
                st.session_state[f"in_{k}"] = v
            demo_triggered = True
    with d2:
        if st.button("Unpotable Demo (High Risk)", key="btn_demo_unpotable", type="secondary", use_container_width=True):
            for k, v in DEMO_SAMPLES["Unpotable Demo (High Risk)"].items():
                st.session_state[f"in_{k}"] = v
            demo_triggered = True
    with d3:
        if st.button("Show Both Predictions", key="btn_show_both", type="primary", use_container_width=True):
            show_both = True

    if show_both:
        b1, b2 = st.columns(2)
        with b1:
            st.markdown("**1. Potable Sample Output**")
            pot_payload = {k: DEMO_SAMPLES["Potable Demo (Safe Profile)"][k] for k in FEATURE_COLS}
            p_pred, p_prob = predict_sample(model, pot_payload)
            render_prediction_card(p_pred, p_prob)
        with b2:
            st.markdown("**2. Unpotable Sample Output**")
            unpot_payload = {k: DEMO_SAMPLES["Unpotable Demo (High Risk)"][k] for k in FEATURE_COLS}
            u_pred, u_prob = predict_sample(model, unpot_payload)
            render_prediction_card(u_pred, u_prob)

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            miss_ph = st.checkbox("Missing pH (NaN)", key="in_miss_ph")
            ph = st.number_input("pH (0 - 14)", min_value=0.0, max_value=14.0, step=0.05, key="in_ph", disabled=miss_ph)
            hardness = st.number_input("Hardness (mg/L)", min_value=0.0, max_value=500.0, step=1.0, key="in_Hardness")
            solids = st.number_input("Total Dissolved Solids (ppm)", min_value=0.0, max_value=70000.0, step=100.0, key="in_Solids")
        with c2:
            chloramines = st.number_input("Chloramines (ppm)", min_value=0.0, max_value=20.0, step=0.1, key="in_Chloramines")
            miss_sulf = st.checkbox("Missing Sulfate (NaN)", key="in_miss_sulf")
            sulfate = st.number_input("Sulfate (mg/L)", min_value=0.0, max_value=600.0, step=1.0, key="in_Sulfate", disabled=miss_sulf)
            conductivity = st.number_input("Conductivity (uS/cm)", min_value=0.0, max_value=1000.0, step=5.0, key="in_Conductivity")
        with c3:
            organic_carbon = st.number_input("Organic Carbon (ppm)", min_value=0.0, max_value=40.0, step=0.1, key="in_Organic_carbon")
            trihalomethanes = st.number_input("Trihalomethanes (ug/L)", min_value=0.0, max_value=150.0, step=0.5, key="in_Trihalomethanes")
            turbidity = st.number_input("Turbidity (NTU)", min_value=0.0, max_value=10.0, step=0.1, key="in_Turbidity")

        submitted = st.form_submit_button("Run Potability Screening", type="primary", use_container_width=True)

    if submitted or demo_triggered:
        sample_payload = {
            "ph": np.nan if st.session_state["in_miss_ph"] else st.session_state["in_ph"],
            "Hardness": st.session_state["in_Hardness"],
            "Solids": st.session_state["in_Solids"],
            "Chloramines": st.session_state["in_Chloramines"],
            "Sulfate": np.nan if st.session_state["in_miss_sulf"] else st.session_state["in_Sulfate"],
            "Conductivity": st.session_state["in_Conductivity"],
            "Organic_carbon": st.session_state["in_Organic_carbon"],
            "Trihalomethanes": st.session_state["in_Trihalomethanes"],
            "Turbidity": st.session_state["in_Turbidity"],
        }
        pred, prob_potable = predict_sample(model, sample_payload)
        render_prediction_card(pred, prob_potable)


# =============================================================================
# PAGE 3: MODEL BENCHMARKS
# =============================================================================
def render_insights():
    st.markdown('<div class="section-kicker">Evaluation</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Model Benchmarks &amp; Feature Importance</div>', unsafe_allow_html=True)
    st.write("Holdout test-set results across six classifiers evaluated on the stratified 20% split (`n = 656`: 400 non-potable, 256 potable).")

    st.dataframe(BENCHMARK_DF, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Holdout Performance Comparison")
        chart_df = BENCHMARK_DF.set_index("Model")[["CV ROC-AUC (%)", "Test Acc (%)", "Test F1 (%)"]]
        st.bar_chart(chart_df, color=["#0f2e66", "#2563eb", "#93c5fd"])
    with c2:
        st.markdown("#### Random Forest Feature Importances (%)")
        st.bar_chart(RF_IMPORTANCE_DF, color="#1d4ed8")

    df = load_dataset()
    if df is not None:
        with st.expander("Preview raw water_potability.csv (first 20 rows)"):
            st.dataframe(df.head(20), use_container_width=True)


# =============================================================================
# PAGE 4: METHODOLOGY & SAFETY
# =============================================================================
def render_safety():
    st.markdown('<div class="section-kicker">Governance</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Methodology &amp; Safety Limitations</div>', unsafe_allow_html=True)
    st.markdown(
        """
        ### Why Model Predictions Cannot Replace Official Lab Testing
        - **Missing Biological & Toxicant Assays:** `water_potability.csv` measures 9 physicochemical features and excludes biological pathogens (*E. coli*, fecal coliforms, viruses), heavy metals (lead, arsenic, mercury), nitrates, PFAS, and pesticides.
        - **False-Positive Exposure:** On the 656-sample holdout test set, even the highest-precision model (**Extra Trees**) misclassified **53 of 400 non-potable samples (13.3%)** as potable, while **SVM (RBF)** misclassified **122 of 400 (30.5%)**.
        - **Imputation Uncertainty:** Nearly a quarter of `Sulfate` (**23.84%**) and **14.99%** of `ph` measurements are missing and imputed with training medians—the exact two features with the highest Random Forest importance.

        ### Leak-Free Pipeline Architecture
        1. **Stratified 80/20 Split First:** Separates 2,620 training rows and 656 test rows before any preprocessing.
        2. **Pipeline Encapsulation:** `SimpleImputer(strategy="median")` and `StandardScaler()` are fit strictly inside training folds during 5-fold Stratified Cross-Validation.
        3. **Imbalance-Aware Metrics:** Evaluates ROC-AUC, F1-Score, Precision, Recall, and False Positives rather than raw accuracy alone.
        """
    )
    meta = load_metadata()
    if meta:
        with st.expander("Inspect Saved Model Metadata (model_metadata.json)"):
            st.json(meta)


# -----------------------------------------------------------------------------
# Router
# -----------------------------------------------------------------------------
if st.session_state["page"] == "Overview":
    render_home()
elif st.session_state["page"] == "Potability Predictor":
    render_predictor()
elif st.session_state["page"] == "Model Benchmarks":
    render_insights()
else:
    render_safety()
