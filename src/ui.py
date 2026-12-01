"""Shared Streamlit helpers: theme CSS, Plotly styling, topic cards, cached data."""
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:               # lets pages import `src.*` on any OS
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.config import COL, PALETTE
from src.data_loader import load

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {{
    --ease-out-expo: cubic-bezier(0.16, 1, 0.3, 1);
    --ease-spring: cubic-bezier(0.22, 1, 0.36, 1);
}}
@keyframes fadeSlideUp {{
    from {{ opacity: 0; transform: translateY(14px) scale(0.988); }}
    to {{ opacity: 1; transform: translateY(0) scale(1); }}
}}
@keyframes livePulse {{
    0% {{ box-shadow: 0 0 0 0 rgba(182, 244, 92, 0.7); transform: scale(1); }}
    50% {{ transform: scale(1.18); }}
    70% {{ box-shadow: 0 0 0 10px rgba(182, 244, 92, 0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(182, 244, 92, 0); transform: scale(1); }}
}}
@keyframes spinSeam {{
    from {{ transform: rotate(0deg); }}
    to {{ transform: rotate(360deg); }}
}}
@keyframes waveBar {{
    0%, 100% {{ transform: scaleY(0.35); opacity: 0.55; }}
    50% {{ transform: scaleY(1.0); opacity: 1; }}
}}
@keyframes ambientSweep {{
    0% {{ background-position: 0% 50%; }}
    50% {{ background-position: 100% 50%; }}
    100% {{ background-position: 0% 50%; }}
}}
@keyframes floatHeart {{
    0% {{ transform: translateY(0) scale(0.8); opacity: 1; }}
    100% {{ transform: translateY(-48px) scale(1.35); opacity: 0; }}
}}
html, body, [class*="css"], .stMarkdown, .stText {{
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
    -webkit-font-smoothing: antialiased;
}}
.block-container {{ padding-top: 1.6rem; max-width: 1320px; }}
h1 {{
    font-weight: 800; letter-spacing: -0.03em;
    animation: fadeSlideUp 0.42s var(--ease-out-expo) both;
}}
h2, h3 {{ font-weight: 600; letter-spacing: -0.015em; }}

/* Sidebar & Nav Motion */
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #0c0e12 0%, {COL['bg2']} 100%);
    border-right: 1px solid rgba(255, 255, 255, 0.07);
}}
[data-testid="stSidebarNav"] a {{
    border-radius: 8px;
    transition: transform 0.18s var(--ease-out-expo), background-color 0.18s ease, color 0.18s ease;
}}
[data-testid="stSidebarNav"] a:hover {{
    transform: translateX(3px);
    background-color: rgba(182, 244, 92, 0.08);
}}

/* Tactile Metric Cards with Tabular Numerals */
[data-testid="stMetric"] {{
    background: linear-gradient(160deg, {COL['card']}, #1a1d24);
    border: 1px solid rgba(255, 255, 255, 0.08);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05), 0 4px 16px rgba(0, 0, 0, 0.25);
    border-radius: 12px; padding: 14px 16px;
    font-variant-numeric: tabular-nums;
    transition: transform 0.24s var(--ease-out-expo), border-color 0.22s ease, box-shadow 0.24s ease;
    animation: fadeSlideUp 0.46s var(--ease-out-expo) both;
}}
[data-testid="stMetric"]:hover {{
    transform: translateY(-2px);
    border-color: rgba(182, 244, 92, 0.55);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 10px 26px rgba(0, 0, 0, 0.4);
}}
[data-testid="stMetricLabel"] p {{ color: {COL['muted']}; font-size: 0.78rem; font-weight: 500; }}
[data-testid="stMetricValue"] {{ font-variant-numeric: tabular-nums; }}

/* Chart Containers */
[data-testid="stPlotlyChart"] {{
    background: {COL['card']};
    border: 1px solid rgba(255, 255, 255, 0.08);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
    border-radius: 14px;
    padding: 8px;
    transition: transform 0.25s var(--ease-out-expo), border-color 0.25s ease, box-shadow 0.25s ease;
    animation: fadeSlideUp 0.5s var(--ease-out-expo) both;
}}
[data-testid="stPlotlyChart"]:hover {{
    border-color: rgba(85, 166, 255, 0.45);
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.38);
}}

/* Buttons, Expanders & Tabs */
.stButton > button {{
    border-radius: 10px;
    transition: transform 0.16s var(--ease-out-expo), border-color 0.16s ease, box-shadow 0.16s ease;
}}
.stButton > button:hover {{ transform: translateY(-1px); }}
.stButton > button:active {{ transform: scale(0.97); }}
[data-testid="stExpander"] {{
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    background: rgba(23, 25, 30, 0.6);
    animation: fadeSlideUp 0.45s var(--ease-out-expo) both;
}}
.stTabs [data-baseweb="tab"] {{
    transition: color 0.18s ease, transform 0.18s var(--ease-out-expo);
}}
.stTabs [data-baseweb="tab"]:hover {{ transform: translateY(-1px); }}
[data-testid="stDataFrame"] {{
    border-radius: 12px;
    overflow: hidden;
    animation: fadeSlideUp 0.48s var(--ease-out-expo) both;
}}

/* Brand & Status Pills */
.cricdit-brand {{
    display: flex; align-items: center; gap: 10px;
    padding: 10px 12px; margin-bottom: 10px;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(182, 244, 92, 0.10), rgba(85, 166, 255, 0.06));
    border: 1px solid rgba(182, 244, 92, 0.25);
}}
.cricdit-wordmark {{
    font-size: 1.15rem; font-weight: 800; letter-spacing: -0.03em; color: #F5F5F5;
}}
.cricdit-sub {{ font-size: 0.7rem; color: {COL['muted']}; letter-spacing: 0.04em; text-transform: uppercase; }}
.cricdit-ball {{
    width: 24px; height: 24px; animation: spinSeam 6s linear infinite; flex-shrink: 0;
}}
.wave-eq {{
    display: inline-flex; align-items: flex-end; gap: 3px; height: 16px; margin-left: 8px;
}}
.wave-eq span {{
    width: 3px; height: 100%; border-radius: 2px; background: {COL['lime']};
    transform-origin: bottom; animation: waveBar 1.1s ease-in-out infinite;
}}
.wave-eq span:nth-child(2) {{ animation-delay: 0.18s; background: {COL['blue']}; }}
.wave-eq span:nth-child(3) {{ animation-delay: 0.36s; background: {COL['lime']}; }}
.wave-eq span:nth-child(4) {{ animation-delay: 0.54s; background: {COL['orange']}; }}
[data-testid="column"]:nth-child(1) [data-testid="stMetric"] {{ animation-delay: 0.04s; }}
[data-testid="column"]:nth-child(2) [data-testid="stMetric"] {{ animation-delay: 0.10s; }}
[data-testid="column"]:nth-child(3) [data-testid="stMetric"] {{ animation-delay: 0.16s; }}
[data-testid="column"]:nth-child(4) [data-testid="stMetric"] {{ animation-delay: 0.22s; }}
[data-testid="column"]:nth-child(5) [data-testid="stMetric"] {{ animation-delay: 0.28s; }}
.tag {{ display:inline-block; padding:2px 10px; border-radius:99px; font-size:0.72rem; font-weight:600;
    border:1px solid {COL['border']}; color:{COL['muted']}; margin-right:6px; }}
.tag.real {{ color:{COL['bg']}; background:{COL['lime']}; border-color:{COL['lime']}; }}
.tag.edu {{ color:{COL['bg']}; background:{COL['orange']}; border-color:{COL['orange']}; }}
.tag.ml {{ color:{COL['bg']}; background:{COL['blue']}; border-color:{COL['blue']}; }}
.live-pill {{
    display:inline-flex; align-items:center; gap:8px; padding:4px 12px; border-radius:99px;
    background: rgba(182, 244, 92, 0.12); border: 1px solid rgba(182, 244, 92, 0.55);
    color: {COL['lime']}; font-size: 0.74rem; font-weight: 700; letter-spacing: 0.05em;
}}
.live-dot {{
    width: 8px; height: 8px; border-radius: 50%; background: {COL['lime']};
    animation: livePulse 1.6s infinite;
}}
.motion-hero {{
    background: linear-gradient(125deg, #0f1218, #161b25, #11161f);
    background-size: 200% 200%;
    animation: ambientSweep 12s ease infinite, fadeSlideUp 0.5s var(--ease-out-expo) both;
    border: 1px solid rgba(255, 255, 255, 0.09);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 18px 40px rgba(0, 0, 0, 0.35);
    border-radius: 16px;
    padding: 22px 26px;
    margin-bottom: 16px;
}}
.interp {{ border-left: 3px solid {COL['lime']}; background:{COL['card']}; padding:10px 14px;
    border-radius:0 8px 8px 0; color:{COL['text']}; margin: 6px 0 14px 0; }}
.small {{ color:{COL['muted']}; font-size:0.85rem; }}
hr {{ border-color: {COL['border']}; }}

@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
    }}
}}
</style>
"""


def setup(title, subtitle=None, tag=None):
    """Page config + Cricdit motion-graphic CSS + sidebar brand + header."""
    logo_path = Path(__file__).resolve().parent.parent / "logo" / "WhatsApp Image 2026-12-01 at 2.29.39 PM.jpeg"
    logo_arg = str(logo_path) if logo_path.exists() else "🏏"
    st.set_page_config(page_title=f"{title} | Cricdit", layout="wide", page_icon=logo_arg)
    if logo_path.exists():
        try:
            st.logo(str(logo_path), size="large")
        except TypeError:
            st.logo(str(logo_path))
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(
            """
            <div class="cricdit-brand">
              <svg class="cricdit-ball" viewBox="0 0 32 32" fill="none">
                <circle cx="16" cy="16" r="13" fill="#FF914D" stroke="#F5F5F5" stroke-width="1.5"/>
                <path d="M9 6 C14 13, 14 19, 9 26" stroke="#101114" stroke-width="1.8" stroke-dasharray="2.2 2"/>
                <path d="M23 6 C18 13, 18 19, 23 26" stroke="#101114" stroke-width="1.8" stroke-dasharray="2.2 2"/>
              </svg>
              <div>
                <div class="cricdit-wordmark">cricdit</div>
                <div class="cricdit-sub">Motion Cricket AI</div>
              </div>
              <div class="wave-eq"><span></span><span></span><span></span><span></span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.title(title)
    if subtitle:
        st.markdown(f"<span class='small'>{subtitle}</span>", unsafe_allow_html=True)
    if tag:
        st.markdown(tag, unsafe_allow_html=True)


TAG_REAL = "<span class='tag real'>REAL IPL DATA</span>"
TAG_EDU = "<span class='tag edu'>EDUCATIONAL DEMONSTRATION</span>"
TAG_ML = "<span class='tag ml'>GENUINE ML MODEL</span>"


def style(fig, height=380, title=None, legend=True):
    """Apply the dark motion-graphic theme consistently to a Plotly figure."""
    fig.update_layout(template="plotly_dark", paper_bgcolor=COL["card"], plot_bgcolor=COL["card"],
                      font=dict(family="Inter, sans-serif", color=COL["text"], size=12), height=height,
                      margin=dict(l=50, r=20, t=50 if title or fig.layout.title.text else 20, b=50),
                      colorway=PALETTE, showlegend=legend,
                      transition=dict(duration=450, easing="cubic-in-out"),
                      hoverlabel=dict(bgcolor=COL["bg2"], bordercolor=COL["lime"], font_size=12),
                      legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=COL["muted"])))
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=15)))
    fig.update_xaxes(gridcolor=COL["border"], zerolinecolor=COL["border"])
    fig.update_yaxes(gridcolor=COL["border"], zerolinecolor=COL["border"])
    return fig


def topic(title, definition, formula=None, func=None, interpretation=None, expanded=False):
    """Standard card: name, definition, formula, Python source. Caller renders result + chart after."""
    st.markdown(f"### {title}")
    st.markdown(definition)
    if formula:
        st.latex(formula)
    if func is not None:
        with st.expander("Python implementation"):
            funcs = func if isinstance(func, (list, tuple)) else [func]
            st.code("\n\n".join(inspect.getsource(f) for f in funcs), language="python")
    return interpretation


def interpret(text):
    st.markdown(f"<div class='interp'><b>Interpretation.</b> {text}</div>", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading IPL data...")
def get(name):
    return load(name)


@st.cache_data(show_spinner=False)
def decided_matches():
    m = get("matches")
    return m[m.winner.notna()].copy()


@st.cache_data(show_spinner=False)
def clean_innings(exclude_dls=True):
    """Innings 1-2 totals; rain-affected (D/L) matches optionally removed."""
    i = get("innings")
    return i[i.dls == 0].copy() if exclude_dls else i.copy()


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"
