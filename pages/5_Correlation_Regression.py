"""Module 5 - Correlation and regression on IPL data."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from src import live_ui
from src import regression as rg
from src import ui
from src.config import COL

ui.setup("Correlation & Regression", "Relationships between batting, bowling, history and winning", ui.TAG_EDU)
# live_ui.render_stack_live_banner(5, "Wicket-Adjusted Score Projection", "p5")  # Live feed removed

inn = rg.add_opponent_conceded(ui.clean_innings(True))
inn = inn.dropna(subset=["opp_runs"])
LAB = {"runs": "Team score", "run_rate": "Run rate", "boundary_pct": "Boundary % of runs", "dot_pct": "Dot-ball %", "sixes": "Sixes",
       "fours": "Fours", "pp_runs": "Powerplay runs", "wickets": "Wickets lost (batting)", "wickets_taken": "Wickets taken (bowling)",
       "runs_conceded": "Runs conceded (bowling)", "won": "Won (1/0)"}
cols = list(LAB)
tab_c, tab_s, tab_m, tab_p = st.tabs(["Correlation", "Simple regression", "Multiple regression", "Pre-match regression"])

with tab_c:
    ui.topic("1. Covariance, Pearson and Spearman correlation",
             "**Covariance** shows whether two variables move together (its size depends on units). **Pearson r** standardises it to [−1, 1] and measures linear association. "
             "**Spearman ρ** is Pearson on ranks and captures monotonic relationships, robust to outliers.",
             r"cov(X,Y)=\frac{\sum(x_i-\bar x)(y_i-\bar y)}{n-1},\quad r=\frac{cov(X,Y)}{s_Xs_Y},\quad \rho=r(\text{rank}X,\text{rank}Y)",
             [rg.covariance, rg.pearson_manual, rg.corr_summary])
    c1, c2 = st.columns(2)
    xv = c1.selectbox("X", cols, index=cols.index("pp_runs"), format_func=LAB.get)
    yv = c2.selectbox("Y", cols, index=cols.index("runs"), format_func=LAB.get)
    d2 = inn[[xv, yv]].dropna()
    cs = rg.corr_summary(d2[xv], d2[yv])
    st.dataframe(pd.DataFrame({"Measure": ["Covariance", "Pearson r (manual)", "Pearson r (scipy)", "Pearson p-value", "Spearman ρ", "Spearman p-value", "R² = r²"],
                               "Value": [cs["covariance"], cs["pearson_manual"], cs["pearson"], cs["pearson_p"], cs["spearman"], cs["spearman_p"], cs["r_squared"]]}).round(4),
                 hide_index=True, width="stretch")
    f = px.scatter(d2.sample(min(len(d2), 1500), random_state=1), x=xv, y=yv, trendline="ols", opacity=.5, labels=LAB)
    f.update_traces(marker_color=COL["blue"], selector=dict(mode="markers"))
    st.plotly_chart(ui.style(f, title=f"{LAB[yv]} vs {LAB[xv]}  (r = {cs['pearson']:.2f})", legend=False), width="stretch")
    st.divider()

    ui.topic("2. Correlation matrix and heatmap",
             "The correlation matrix holds r for every pair of variables. Reading it shows which batting and bowling measures move with winning.", None, None)
    meth = st.radio("Method", ["pearson", "spearman"], horizontal=True)
    cm = inn[cols].corr(method=meth)
    f = px.imshow(cm.rename(index=LAB, columns=LAB).round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    st.plotly_chart(ui.style(f, height=620, title=f"{meth.title()} correlation matrix (one row per team innings)"), width="stretch")
    wc = cm["won"].drop("won").sort_values(key=abs, ascending=False)
    f = px.bar(x=wc.values, y=[LAB[i] for i in wc.index], orientation="h", labels={"x": f"{meth} correlation with winning", "y": ""})
    f.update_traces(marker_color=[COL["lime"] if v > 0 else COL["orange"] for v in wc.values])
    st.plotly_chart(ui.style(f, height=360, title="Association of each measure with winning the match", legend=False), width="stretch")
    st.warning("**Correlation does not imply causation.** Match-level measures such as team score or wickets taken are *outcomes of the same match* as the result. "
               "They describe what winning looks like; they are not pre-match predictors and do not prove that, say, hitting more sixes causes wins. "
               "Confounders (pitch, opposition, chasing a target) affect both. A fall in 'runs conceded' tends to accompany a win partly because the match ended.")
    ui.interpret(f"Strongest association with winning: **{LAB[wc.index[0]]}** (r = {wc.iloc[0]:.2f}). The second innings is truncated when a chase succeeds, "
                 "so chasing teams' totals and run rates are mechanically linked to the result.")

with tab_s:
    ui.topic("3. Simple linear regression",
             "Models Y as a straight line of one predictor: ŷ = β₀ + β₁x. Least squares chooses β₀, β₁ to minimise the sum of squared residuals.",
             r"\hat\beta_1=\frac{cov(X,Y)}{Var(X)},\quad \hat\beta_0=\bar y-\hat\beta_1\bar x,\quad R^2=1-\frac{SS_{res}}{SS_{tot}}", [rg.simple_ols, rg.residual_diagnostics])
    c1, c2 = st.columns(2)
    xs_ = c1.selectbox("Predictor", [c for c in cols if c != "won"], index=[c for c in cols if c != "won"].index("pp_runs"), format_func=LAB.get, key="sx")
    ys_ = c2.selectbox("Response", [c for c in cols if c != "won"], index=0, format_func=LAB.get, key="sy")
    dd = inn[[xs_, ys_]].dropna()
    res = rg.simple_ols(dd[xs_], dd[ys_])
    c = st.columns(4)
    c[0].metric("Intercept β₀", f"{res.params.iloc[0]:.2f}")
    c[1].metric("Slope β₁", f"{res.params.iloc[1]:.3f}", f"p = {res.pvalues.iloc[1]:.2g}")
    c[2].metric("R²", f"{res.rsquared:.3f}")
    c[3].metric("n", f"{int(res.nobs):,}")
    xg = np.linspace(dd[xs_].min(), dd[xs_].max(), 100)
    f = go.Figure()
    f.add_scatter(x=dd[xs_], y=dd[ys_], mode="markers", marker=dict(color=COL["blue"], size=5, opacity=.4), name="Innings")
    f.add_scatter(x=xg, y=res.params.iloc[0] + res.params.iloc[1] * xg, name="Regression line", line=dict(color=COL["lime"], width=3))
    f.update_xaxes(title=LAB[xs_])
    f.update_yaxes(title=LAB[ys_])
    st.plotly_chart(ui.style(f, title="Regression line"), width="stretch")
    fit, resid = res.fittedvalues, res.resid
    a_, b_ = st.columns(2)
    f = px.scatter(x=dd[ys_], y=fit, labels={"x": f"Actual {LAB[ys_]}", "y": f"Predicted {LAB[ys_]}"}, opacity=.4)
    lim = [min(dd[ys_].min(), fit.min()), max(dd[ys_].max(), fit.max())]
    f.add_scatter(x=lim, y=lim, mode="lines", line=dict(color=COL["lime"], dash="dash"), name="Perfect fit")
    f.update_traces(marker_color=COL["blue"], selector=dict(mode="markers"))
    a_.plotly_chart(ui.style(f, height=360, title="Actual vs predicted", legend=False), width="stretch")
    f = px.scatter(x=fit, y=resid, labels={"x": "Fitted value", "y": "Residual"}, opacity=.4)
    f.add_hline(y=0, line_color=COL["lime"])
    f.update_traces(marker_color=COL["orange"])
    b_.plotly_chart(ui.style(f, height=360, title="Residual plot (should be patternless around 0)", legend=False), width="stretch")
    f = px.histogram(resid, nbins=40, labels={"value": "Residual"})
    f.update_traces(marker_color=COL["purple"])
    st.plotly_chart(ui.style(f, height=300, title="Residual distribution", legend=False), width="stretch")
    dg = rg.residual_diagnostics(res)
    st.write(f"Residual mean = {dg['mean']:.2e}, std = {dg['std']:.2f}; Shapiro-Wilk p = {dg['shapiro_p']:.3g}; Durbin-Watson = {dg['durbin_watson']:.2f}; Breusch-Pagan p = {dg['breusch_pagan_p']:.3g}.")
    ui.interpret(f"Each extra unit of {LAB[xs_].lower()} is associated with {res.params.iloc[1]:+.2f} units of {LAB[ys_].lower()}; the line explains {res.rsquared:.0%} of the variation. "
                 "A patternless residual plot supports the linear model; a fan shape (small Breusch-Pagan p) signals unequal variance.")

with tab_m:
    ui.topic("4. Multiple linear regression (statsmodels OLS)",
             "Uses several predictors at once: ŷ = β₀ + β₁x₁ + … + β_kx_k. Each coefficient is the effect of its variable holding the others fixed.",
             r"\hat\beta=(X^TX)^{-1}X^Ty", [rg.multiple_ols])
    preds = st.multiselect("Predictors of team score", ["pp_runs", "pp_wkts", "wickets", "fours", "sixes", "dot_pct", "legal_balls", "season"],
                           default=["pp_runs", "wickets", "sixes", "dot_pct"])
    if len(preds) >= 1:
        mres = rg.multiple_ols(inn.dropna(subset=preds + ["runs"]), "runs", preds)
        c = st.columns(3)
        c[0].metric("R²", f"{mres.rsquared:.3f}")
        c[1].metric("Adj. R²", f"{mres.rsquared_adj:.3f}")
        c[2].metric("F-test p", f"{mres.f_pvalue:.2g}")
        ct = pd.DataFrame({"coef": mres.params, "std err": mres.bse, "t": mres.tvalues, "p-value": mres.pvalues,
                           "CI low": mres.conf_int()[0], "CI high": mres.conf_int()[1]}).round(4)
        st.dataframe(ct, width="stretch")
        a_, b_ = st.columns(2)
        f = px.scatter(x=mres.model.endog, y=mres.fittedvalues, opacity=.35, labels={"x": "Actual score", "y": "Predicted score"})
        f.add_scatter(x=[40, 260], y=[40, 260], mode="lines", line=dict(color=COL["lime"], dash="dash"))
        f.update_traces(marker_color=COL["blue"], selector=dict(mode="markers"))
        a_.plotly_chart(ui.style(f, height=360, title="Actual vs predicted team score", legend=False), width="stretch")
        f = px.scatter(x=mres.fittedvalues, y=mres.resid, opacity=.35, labels={"x": "Fitted", "y": "Residual"})
        f.add_hline(y=0, line_color=COL["lime"])
        f.update_traces(marker_color=COL["orange"])
        b_.plotly_chart(ui.style(f, height=360, title="Residuals vs fitted", legend=False), width="stretch")
        ui.interpret("Predictors that describe the same innings (e.g. sixes and score) overlap heavily, so this explains the score rather than forecasting it. "
                     "Check p-values and CIs, and beware multicollinearity when predictors are correlated.")
    else:
        st.info("Select at least one predictor.")

with tab_p:
    ui.topic("5. Pre-match regression: predicting a first-innings score",
             "A genuinely predictive regression: only information known **before** the match is used (average scores of the venue, the batting team and the "
             "bowling team up to the previous match, plus a time trend). Train on seasons ≤ 2024, test on 2025-26 (chronological split).",
             r"\hat y=\beta_0+\beta_1\,\text{venue avg}+\beta_2\,\text{batting team avg}+\beta_3\,\text{opposition conceded avg}+\beta_4\,\text{year}", [rg.prematch_regression_table, rg.chronological_regression])
    tbl = rg.prematch_regression_table(ui.get("innings"))
    fe = st.multiselect("Features", ["venue_prior", "bat_prior", "bowl_prior", "year_trend"], default=["venue_prior", "bat_prior", "bowl_prior"])
    if fe:
        mdl, te, mt, mb = rg.chronological_regression(tbl, fe)
        st.dataframe(pd.DataFrame({"Model": ["Linear regression", "Baseline: predict training mean"], "R² (test)": [mt["R2"], mb["R2"]],
                                   "RMSE (runs)": [mt["RMSE"], mb["RMSE"]], "MAE (runs)": [mt["MAE"], mb["MAE"]]}).round(3), hide_index=True, width="stretch")
        a_, b_ = st.columns(2)
        f = px.scatter(te, x="runs", y="pred", hover_data=["season", "batting_team"], labels={"runs": "Actual score", "pred": "Predicted score"})
        f.add_scatter(x=[80, 260], y=[80, 260], mode="lines", line=dict(color=COL["lime"], dash="dash"))
        f.update_traces(marker_color=COL["blue"], selector=dict(mode="markers"))
        a_.plotly_chart(ui.style(f, height=360, title="Test set: actual vs predicted", legend=False), width="stretch")
        f = px.scatter(te, x="pred", y="resid", labels={"pred": "Predicted", "resid": "Residual"})
        f.add_hline(y=0, line_color=COL["lime"])
        f.update_traces(marker_color=COL["orange"])
        b_.plotly_chart(ui.style(f, height=360, title="Test residuals", legend=False), width="stretch")
        st.write("Coefficients: " + ", ".join(f"{k} = {v:.3f}" for k, v in zip(fe, mdl.coef_)) + f"; intercept = {mdl.intercept_:.1f}")
        ui.interpret(f"On unseen seasons the model has test R² = {mt['R2']:.2f} (baseline {mb['R2']:.2f}). Mean test residual = {te.resid.mean():+.1f} runs: "
                     "if this is clearly positive, scoring in the test seasons was systematically higher than what history predicted (a regime shift). "
                     "Cricket scores are hard to predict from past averages alone.")
