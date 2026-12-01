"""Cricdit - Motion-Graphic Cricket Analytics & Live AI Prediction Engine. Run: streamlit run app.py"""
import streamlit as st
import streamlit.components.v1 as components

from src import ui, motion3d, live_feed as lf  # noqa: F401

ui.setup("cricdit", "Motion-Graphic Cricket Analytics, Regression & Live AI Prediction Engine")

# ---- 3D Hero Widget (static illustration, no live refresh) ----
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

# ---- Logo Display ----
logo_path = "logo/WhatsApp Image 2026-12-01 at 2.29.39 PM.jpeg"
col_logo, col_brand = st.columns([1, 4])
with col_logo:
    st.image(logo_path, width=180)
with col_brand:
    st.markdown("<h2 style='margin-bottom:0'>Cricdit IPL Analytics</h2>", unsafe_allow_html=True)
    st.caption("Updated local project build")

# ---- Metrics strip ----
st.divider()
m, inn = ui.get("matches"), ui.get("innings")
c = st.columns(4)
c[0].metric("Matches",    f"{len(m):,}")
c[1].metric("Seasons",    f"{m.season.min()}–{m.season.max()}")
c[2].metric("Deliveries", f"{len(ui.get('deliveries')):,}")
c[3].metric("Data through", str(m.date.max().date()))

st.divider()

# ---- Module table ----
st.markdown("""
A third-year CSE (AIML) Data Science project that applies the topics of the course to real IPL data
and ends with a leakage-controlled match-winner model. Use the sidebar to open each module.

| Module | What it does | Data type |
|---|---|---|
| 1. IPL Dashboard | Filterable analytics: scoring, toss, venues, players | educational demonstration |
| 2. Statistics Lab | Descriptive + inferential statistics, each with formula, code and result | educational demonstration |
| 3. Probability Lab | Probability rules, Bayes, distributions, LLN, counting | educational demonstration |
| 4. Linear Algebra & Calculus | Matrices, PCA, SVD, derivatives, gradient descent | educational demonstration |
| 5. Correlation & Regression | Correlation, OLS, residuals, a pre-match regression | educational demonstration |
| 6. ML Prediction | Pre-match winner model (LR / Random Forest, + playing-XI strength) and a **live in-match win-probability** model | genuine ML model |
| 7. Players, Roles & 2027 Squads | Role classification, next-season classifier, projected 2027 squads / XI with % change | educational demonstration |
| 9. Classification | Win/Lose prediction from real IPL data feed: data, preprocessing, 6 classifiers, evaluation, overfitting, interpretation, live classifier | real IPL data |
| 8. Data Explorer | Browse, filter and download the real data and ball-by-ball scorecards | real IPL data |
""")

st.info("Modules 2-5 are educational demonstrations of the maths on IPL data. Only Module 6 makes genuine predictions, "
        "and its test results are reported honestly - T20 cricket is close to a coin flip, so predictions are probabilities, not guarantees.")

st.markdown("**Data source:** [Cricsheet](https://cricsheet.org/) IPL ball-by-ball CSV (`ipl_csv2.zip`), licensed under the [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/). Raw file is kept unmodified in `data/raw/`.")


# ---- Motion Hub features (combined from Module 0) ----
st.divider()
st.markdown("### Interactive Analytics & Algorithms")

tab1, tab2 = st.tabs(["OLS Regression", "Logistic Regression"])

with tab1:
    c1, c2, c3 = st.columns(3)
    ov_done = c1.slider("Overs completed", 1.0, 19.0, 10.0, 0.5, key="app_ov")
    curr_runs = c2.slider("Current score (runs)", 10, 230, 100, 2, key="app_runs")
    wk_lost = c3.slider("Wickets lost", 0, 9, 2, 1, key="app_wk")

    crr_sim = curr_runs / ov_done
    wk_decay = max(0.55, 1.0 - max(0, wk_lost - 2) * 0.055 + (0.06 if wk_lost <= 2 else 0.0))
    proj_final = int(round(curr_runs + crr_sim * (20 - ov_done) * wk_decay))

    m1, m2, m3 = st.columns(3)
    m1.metric("Current Run Rate", f"{crr_sim:.2f} RPO")
    m2.metric("Wicket-Adjusted Factor", f"{wk_decay:.2f}x")
    m3.metric("OLS Projected Final Score", f"{proj_final} runs")

    import numpy as np
    import plotly.graph_objects as go
    from src.config import COL
    overs_grid = np.linspace(0, 20, 41)
    naive_line = crr_sim * overs_grid
    reg_line = np.where(
        overs_grid <= ov_done,
        crr_sim * overs_grid,
        curr_runs + crr_sim * (overs_grid - ov_done) * wk_decay,
    )

    fig = go.Figure()
    fig.add_scatter(x=overs_grid, y=naive_line, mode="lines", name="Linear CRR Extrapolation",
                    line=dict(color="#55A6FF", dash="dash", width=2))
    fig.add_scatter(x=overs_grid, y=reg_line, mode="lines", name="Wicket-Adjusted Regression",
                    line=dict(color="#B6F45C", width=3))
    fig.add_scatter(x=[ov_done, 20.0], y=[curr_runs, proj_final], mode="markers+text",
                    marker=dict(size=12, color=["#F5A9F1", "#B6F45C"]),
                    text=[f"Now: {curr_runs}", f"Proj: {proj_final}"],
                    textposition="top center")
    fig.update_xaxes(title="Overs", range=[0, 20.5])
    fig.update_yaxes(title="Projected Runs", range=[0, max(260, proj_final + 30)])
    st.plotly_chart(ui.style(fig, height=340, title="Regression Score Projection Trajectory"), width="stretch")

with tab2:
    st.markdown("**Logistic Regression Sigmoid Curve** — Predict win probability from match state.")
    st.caption("Use the live model or example data to see the sigmoid curve.")
    example_scores = np.arange(0, 180, 5)
    example_probs = [50.0 + (v / 180) * 30 for v in example_scores]  # illustrative
    import plotly.graph_objects as go
    fig_sig = go.Figure()
    fig_sig.add_scatter(x=example_scores, y=[p * 100 for p in example_probs], mode="lines", name="Sigmoid P(Win)",
                        line=dict(color="#B6F45C", width=3))
    fig_sig.add_hline(y=50, line_dash="dash", line_color="#A1A1AA")
    fig_sig.update_xaxes(title="Chasing Score")
    fig_sig.update_yaxes(title="Win Probability (%)", range=[0, 105])
    st.plotly_chart(ui.style(fig_sig, height=340, title="Logistic Sigmoid Curve — Example"), width="stretch")

st.divider()
st.markdown("---")
st.markdown("*All data visualisations use processed IPL data from Cricsheet. Live feed integration optional via sidebar.*")