"""Module 0 - Cricket Motion Hub: Motion-graphic cricket analytics & algorithm studio."""
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from src import live_ui, ui
from src.config import COL

ui.setup(
    "Cricket Motion Hub",
    "Motion-graphic cricket analytics & algorithm studio",
    ui.TAG_EDU,
)

# ---- Motion-hero widget (static, no live feed) ----
@st.fragment(run_every=0)
def _hero():
    """Display motion-hero widget without live feed dependency."""
    # Static illustration data - no API call
    st.markdown(
        """
        <div class="motion-hero">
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

_hero()

# ---- KPI metrics strip ----
st.divider()
m, inn = st.columns(2)
# Simulated data - no live feed
with m:
    st.metric("Matches", "~5000+")
with inn:
    st.metric("Seasons", "2008–2025")

st.divider()

# ---- Core: Interactive Regression & Logical Algorithm Motion Studio ----
st.markdown("### Interactive Regression & Logical Algorithm Motion Studio")
tab_reg, tab_log = st.tabs(["OLS Regression Trajectory", "Logistic Sigmoid Curve"])

with tab_reg:
    c1, c2, c3 = st.columns(3)
    ov_done = c1.slider("Overs completed", 1.0, 19.0, 10.0, 0.5, key="m_ov")
    curr_runs = c2.slider("Current score (runs)", 10, 230, 100, 2, key="m_runs")
    wk_lost = c3.slider("Wickets lost", 0, 9, 2, 1, key="m_wk")

    crr_sim = curr_runs / ov_done
    wk_decay = max(0.55, 1.0 - max(0, wk_lost - 2) * 0.055 + (0.06 if wk_lost <= 2 else 0.0))
    proj_final = int(round(curr_runs + crr_sim * (20 - ov_done) * wk_decay))

    m1, m2, m3 = st.columns(3)
    m1.metric("Current Run Rate", f"{crr_sim:.2f} RPO")
    m2.metric("Wicket-Adjusted Factor", f"{wk_decay:.2f}x")
    m3.metric("OLS Projected Final Score", f"{proj_final} runs")

    overs_grid = np.linspace(0, 20, 41)
    naive_line = crr_sim * overs_grid
    reg_line = np.where(
        overs_grid <= ov_done,
        crr_sim * overs_grid,
        curr_runs + crr_sim * (overs_grid - ov_done) * wk_decay,
    )

    fig_reg = go.Figure()
    fig_reg.add_scatter(x=overs_grid, y=naive_line, mode="lines", name="Linear CRR Extrapolation",
                        line=dict(color="#55A6FF", dash="dash", width=2))
    fig_reg.add_scatter(x=overs_grid, y=reg_line, mode="lines", name="Wicket-Adjusted Regression",
                        line=dict(color="#B6F45C", width=3))
    fig_reg.add_scatter(x=[ov_done, 20.0], y=[curr_runs, proj_final], mode="markers+text",
                        marker=dict(size=12, color=["#F5A9F1", "#B6F45C"]),
                        text=[f"Now: {curr_runs}", f"Proj: {proj_final}"],
                        textposition="top center")
    fig_reg.update_xaxes(title="Overs", range=[0, 20.5])
    fig_reg.update_yaxes(title="Projected Runs", range=[0, max(260, proj_final + 30)])
    st.plotly_chart(ui.style(fig_reg, height=340, title="Live Regression Score Projection Trajectory"), width="stretch")

with tab_log:
    LB = st.session_state.get("LB", None)
    if LB is None:
        st.info("Load live model data to enable logistic regression analysis.")
        # Fallback values when no live model
        tgt_l, ov_l, wk_l, sc_l = 180, 12.0, 3, 115
        balls_l = int(ov_l * 6)
    else:
        c1, c2, c3, c4 = st.columns(4)
        tgt_l = c1.slider("Target", 100, 260, 185, 5, key="l_tgt")
        ov_l = c2.slider("Overs bowled", 1.0, 19.0, 12.0, 0.5, key="l_ov")
        wk_l = c3.slider("Wickets lost", 0, 9, 3, 1, key="l_wk")
        sc_l = c4.slider("Current score", 10, tgt_l - 1, 115, 5, key="l_sc")
        balls_l = int(ov_l * 6)

    # Use cached model if available
    if LB is not None:
        from src import live as lv
        p_now = lv.predict_live(LB, tgt_l, sc_l, wk_l, balls_l, model="Logistic Regression")
    else:
        p_now = 0.5  # default fallback

    scores_sweep = np.arange(max(0, sc_l - 45), min(tgt_l - 1, sc_l + 45) + 1, 3)
    if LB is not None:
        probs_sweep = [100 * lv.predict_live(LB, tgt_l, int(s), wk_l, balls_l, model="Logistic Regression") for s in scores_sweep]
    else:
        probs_sweep = [50.0] * len(scores_sweep)  # fallback: 50/50

    fig_sig = go.Figure()
    fig_sig.add_scatter(x=scores_sweep, y=probs_sweep, mode="lines", name="Logistic Sigmoid P(Win)",
                        line=dict(color="#B6F45C", width=3))
    fig_sig.add_scatter(x=[sc_l], y=[100 * p_now], mode="markers+text",
                        marker=dict(size=14, color="#FF914D"),
                        text=[f"{p_now:.1%}"], textposition="top left", name="Current State")
    fig_sig.add_hline(y=50, line_dash="dash", line_color="#A1A1AA")
    fig_sig.update_xaxes(title=f"Chasing Score at {ov_l:.1f} overs (Target {tgt_l}, {wk_l} wkts)")
    fig_sig.update_yaxes(title="Win Probability (%)", range=[0, 105])
    st.plotly_chart(ui.style(fig_sig, height=340, title="Logistic Regression Sigmoid Curve — Live State Sensitivity"), width="stretch")

# ---- Animated Chase Replay (static example data) ----
st.divider()
st.markdown("### Animated Over-by-Over Chase Replay (Target 180)")
st.caption("Press **Play** below to animate win probability evolution over a 20-over chase.")

LB = st.session_state.get("LB", None)
frames = []
if LB is not None:
    import plotly.express as px
    for ov_i in range(1, 20):
        b_i = ov_i * 6
        sc_i = int(round(ov_i * 8.9))
        wk_i = min(9, ov_i // 4)
        p_i = lv.predict_live(LB, 180, min(sc_i, 179), wk_i, b_i, model="Logistic Regression")
        frames.append({"Over": ov_i, "Team": "Chasing", "Win %": round(100 * p_i, 1)})
        frames.append({"Over": ov_i, "Team": "Defending", "Win %": round(100 * (1 - p_i), 1)})
    adf = pd.DataFrame(frames)
    fig_anim = px.bar(
        adf, x="Team", y="Win %", color="Team", animation_frame="Over",
        range_y=[0, 105], color_discrete_map={"Chasing": "#B6F45C", "Defending": "#55A6FF"},
        text="Win %",
    )
    fig_anim.update_traces(textposition="outside")
    st.plotly_chart(ui.style(fig_anim, height=360, title="Animated Over-by-Over Chase Win Probability (Target 180)"), width="stretch")
else:
    # Static example without live data
    st.info("Connect live model data to enable animated chase replay.")
    # Show static bar chart with example data
    import plotly.express as px
    example_data = pd.DataFrame({
        "Over": list(range(1, 21)) * 2,
        "Team": ["Chasing"] * 20 + ["Defending"] * 20,
        "Win %": [round(55 + i * 0.5, 1) for i in range(20)] + [round(45 - i * 0.5, 1) for i in range(20)]
    })
    fig_static = px.bar(example_data, x="Over", y="Win %", color="Team",
                        animation_frame="Over", range_y=[0, 105],
                        color_discrete_map={"Chasing": "#B6F45C", "Defending": "#55A6FF"},
                        text="Win %")
    fig_static.update_traces(textposition="outside")
    st.plotly_chart(ui.style(fig_static, height=360, title="Animated Chase Replay (Example Data)"), width="stretch")

# ---- Live match scoreboard and real score history ----
st.divider()
live_ui.render_live_scoreboard("motion_hub_live")

# ---- Live feed and animated live charts removed ----
st.divider()
st.info("Live feed marks and animated charts are disabled. Static cricket motion tools remain available.")