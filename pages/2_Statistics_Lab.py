"""Module 2 - Descriptive and inferential statistics on IPL data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from src import descriptive as ds
from src import inferential as inf
from src import live_ui, ui
from src.config import COL

ui.setup("Statistics Lab", "Descriptive and inferential statistics - every number below is calculated live from IPL data", ui.TAG_EDU)
# live_ui.render_stack_live_banner(2, "Par Z-Score", "p2")  # Live feed removed

inn_all = ui.clean_innings(True)
with st.sidebar:
    st.header("Data scope")
    var_label = st.selectbox("Variable", ["Innings total (runs)", "Run rate (runs/over)", "Sixes per innings", "Wickets lost"])
    col = {"Innings total (runs)": "runs", "Run rate (runs/over)": "run_rate", "Sixes per innings": "sixes", "Wickets lost": "wickets"}[var_label]
    inn_sel = st.radio("Innings", ["Both innings", "First innings only"])
    s0, s1 = st.slider("Seasons", 2008, 2026, (2008, 2026))
    st.caption("Rain-affected (D/L) matches are excluded. Super Overs are excluded.")
df = inn_all[inn_all.season.between(s0, s1)]
if inn_sel == "First innings only":
    df = df[df.innings == 1]
x = df[col].dropna()
unit = {"runs": "runs", "run_rate": "runs/over", "sixes": "sixes", "wickets": "wickets"}[col]
st.markdown(f"**Working variable:** {var_label} - {len(x):,} innings from {s0}-{s1}.")
tab_d, tab_i = st.tabs(["Descriptive statistics", "Inferential statistics"])

# =====================================================================  DESCRIPTIVE
with tab_d:
    # 1 population & sample
    ui.topic("1. Population and sample",
             "The **population** is every innings in the selected scope; a **sample** is a smaller subset drawn from it. "
             "Sample statistics (x̄, s) estimate population parameters (μ, σ).",
             r"\mu=\frac{1}{N}\sum_{i=1}^{N}x_i \qquad \bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_i", ds.population_sample)
    n_s = st.slider("Sample size n", 10, 500, 50, 10, key="nsamp")
    seed = st.number_input("Random seed", 0, 9999, 42)
    ps = ds.population_sample(x, n_s, int(seed))
    c = st.columns(4)
    c[0].metric("Population N", f"{ps['pop_n']:,}")
    c[1].metric("Population mean μ", f"{ps['pop_mean']:.2f}")
    c[2].metric("Sample mean x̄", f"{ps['sample_mean']:.2f}", f"{ps['sample_mean'] - ps['pop_mean']:+.2f} vs μ")
    c[3].metric("Sample std s", f"{ps['sample_std']:.2f}")
    ui.interpret(f"A random sample of {n_s} innings gives x̄ = {ps['sample_mean']:.2f} {unit} against the true μ = {ps['pop_mean']:.2f}. "
                 "Change the seed to see the estimate move around the true value.")
    st.divider()

    # 2 central tendency
    ui.topic("2. Mean, median and mode",
             "The **mean** is the arithmetic average, the **median** the middle value, the **mode** the most frequent value.",
             r"\bar{x}=\frac{\sum x_i}{n},\quad \text{median}=x_{((n+1)/2)},\quad \text{mode}=\arg\max_x f(x)", ds.central_tendency)
    ct = ds.central_tendency(x)
    c = st.columns(3)
    c[0].metric("Mean", f"{ct['mean']:.2f}")
    c[1].metric("Median", f"{ct['median']:.2f}")
    c[2].metric("Mode", f"{ct['mode']}", f"occurs {ct['mode_count']} times")
    f = px.histogram(x, nbins=40, labels={"value": f"{var_label}", "count": "Innings"})
    f.update_traces(marker_color=COL["blue"], opacity=.85)
    for k, v, colr in (("Mean", ct["mean"], COL["lime"]), ("Median", ct["median"], COL["orange"]), ("Mode", ct["mode"], COL["purple"])):
        f.add_vline(x=v, line_color=colr, line_dash="dash", annotation_text=k)
    st.plotly_chart(ui.style(f, title="Histogram with mean, median, mode", legend=False), width="stretch")
    ui.interpret("When mean ≈ median ≈ mode the distribution is roughly symmetric. A mean pulled away from the median signals skew.")
    st.divider()

    # 3 dispersion
    ui.topic("3. Range, variance, standard deviation and IQR",
             "Measures of spread. **Variance** is the average squared deviation; **standard deviation** is its square root "
             "(same units as the data). The **IQR** is the spread of the middle 50%. Sample variance divides by n-1 (Bessel's correction).",
             r"R=x_{max}-x_{min},\quad s^2=\frac{\sum (x_i-\bar{x})^2}{n-1},\quad s=\sqrt{s^2},\quad IQR=Q_3-Q_1", ds.dispersion)
    dp = ds.dispersion(x)
    st.dataframe(pd.DataFrame({"Statistic": ["Range", "Population variance (÷N)", "Sample variance (÷n-1)", "Population std", "Sample std",
                                             "Q1", "Q3", "IQR", "Coefficient of variation"],
                               "Value": [dp["range"], dp["var_pop"], dp["var_sample"], dp["std_pop"], dp["std_sample"],
                                         dp["q1"], dp["q3"], dp["iqr"], dp["cv"]]}).round(3), hide_index=True, width="stretch")
    ui.interpret(f"A typical innings is about {dp['std_sample']:.1f} {unit} away from the mean (CV = {dp['cv']:.1%}). "
                 f"The middle half of all innings lies within {dp['iqr']:.1f} {unit}.")
    st.divider()

    # 4 skewness
    ui.topic("4. Skewness and kurtosis",
             "**Skewness** measures asymmetry (0 = symmetric, >0 long right tail, <0 long left tail). "
             "**Excess kurtosis** measures tail weight relative to a normal distribution (0 = normal).",
             r"\text{skew}=\frac{1}{n}\sum\left(\frac{x_i-\bar{x}}{s}\right)^3", ds.shape)
    sh = ds.shape(x)
    c = st.columns(3)
    c[0].metric("Skewness", f"{sh['skewness']:.3f}")
    c[1].metric("Excess kurtosis", f"{sh['excess_kurtosis']:.3f}")
    c[2].metric("D'Agostino normality p", f"{sh['normaltest_p']:.2e}")
    ui.interpret(("Right-skewed: a few huge totals stretch the right tail. " if sh["skewness"] > .3 else
                  "Left-skewed: a few collapses stretch the left tail. " if sh["skewness"] < -.3 else "Close to symmetric. ")
                 + ("The normality test rejects exact normality (p < 0.05), though the shape may still be roughly bell-like." if sh["normaltest_p"] < .05
                    else "The normality test does not reject normality."))
    st.divider()

    # 5 normal distribution + empirical rule
    ui.topic("5. Normal distribution and the empirical rule",
             "A bell-shaped distribution described by μ and σ. For a normal variable about 68%, 95% and 99.7% of values fall within 1, 2, 3 σ.",
             r"f(x)=\frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x-\mu)^2}{2\sigma^2}}", ds.empirical_rule)
    mu, sd = x.mean(), x.std(ddof=1)
    grid = np.linspace(x.min(), x.max(), 300)
    f = go.Figure()
    f.add_histogram(x=x, histnorm="probability density", nbinsx=40, name="Observed", marker_color=COL["blue"], opacity=.7)
    f.add_scatter(x=grid, y=stats.norm.pdf(grid, mu, sd), name="Normal(μ, σ)", line=dict(color=COL["lime"], width=3))
    f.update_xaxes(title=var_label)
    f.update_yaxes(title="Density")
    st.plotly_chart(ui.style(f, title="Observed distribution vs fitted normal curve"), width="stretch")
    # Matplotlib Q-Q plot: points on the line <=> normal
    fig_qq, ax = plt.subplots(figsize=(5, 3.6), facecolor=COL["card"])
    ax.set_facecolor(COL["card"])
    (osm, osr), (slope, icpt, _) = stats.probplot(x, dist="norm")
    ax.scatter(osm, osr, s=6, color=COL["blue"], alpha=.6)
    ax.plot(osm, slope * np.asarray(osm) + icpt, color=COL["lime"])
    ax.set_xlabel("Theoretical normal quantiles", color=COL["muted"])
    ax.set_ylabel(f"Observed ({unit})", color=COL["muted"])
    ax.set_title("Q-Q plot against the normal distribution", color=COL["text"], fontsize=11)
    ax.tick_params(colors=COL["muted"])
    for sp in ax.spines.values():
        sp.set_color(COL["border"])
    st.pyplot(fig_qq, width="content")
    plt.close(fig_qq)
    er = ds.empirical_rule(x)
    st.dataframe(pd.DataFrame({"Within": ["±1σ", "±2σ", "±3σ"], "Observed": [er[1], er[2], er[3]], "Normal theory": [.6827, .9545, .9973]}).round(4),
                 hide_index=True, width="stretch")
    ui.interpret("If the observed percentages are close to the theoretical ones, a normal model is a reasonable approximation.")
    st.divider()

    # 6 z-scores
    ui.topic("6. Z-scores",
             "A z-score says how many standard deviations a value lies from the mean, allowing comparison across different scales.",
             r"z=\frac{x-\mu}{\sigma}", ds.zscores)
    val = st.slider(f"Pick a value ({unit})", float(x.min()), float(x.max()), float(np.round(x.quantile(.9), 1)))
    z = (val - x.mean()) / x.std(ddof=0)
    st.metric("z-score", f"{z:+.2f}", f"{stats.norm.cdf(z):.1%} of innings are below this value (normal model)")
    zz = df.assign(z=ds.zscores(df[col])).sort_values("z", ascending=False)
    st.dataframe(zz[["season", "batting_team", "bowling_team", col, "z"]].head(5).round(2), hide_index=True, width="stretch")
    ui.interpret(f"{val:.1f} {unit} sits {abs(z):.2f} standard deviations {'above' if z >= 0 else 'below'} the mean. |z| > 2 is unusual; |z| > 3 is rare.")
    st.divider()

    # 7 outliers
    ui.topic("7. Outlier detection (IQR rule and z-score rule)",
             "Outliers are unusual observations. **IQR rule:** flag values outside [Q1 - 1.5·IQR, Q3 + 1.5·IQR]. **Z-rule:** flag |z| > 3.",
             r"\text{fences}=Q_1-1.5\,IQR,\; Q_3+1.5\,IQR", [ds.outliers_iqr, ds.outliers_z])
    lo, hi, out_iqr = ds.outliers_iqr(df, col)
    out_z = ds.outliers_z(df, col)
    c = st.columns(3)
    c[0].metric("Lower / upper fence", f"{lo:.1f} / {hi:.1f}")
    c[1].metric("IQR-rule outliers", len(out_iqr))
    c[2].metric("|z|>3 outliers", len(out_z))
    st.dataframe(out_iqr.sort_values(col)[["season", "batting_team", "bowling_team", col]].head(15), hide_index=True, width="stretch")
    ui.interpret("Low outliers can be collapses or short innings (e.g. a chase that finishes early); high outliers are record totals. "
                 "Outliers here are real cricket events, so they are inspected rather than deleted.")
    st.divider()

    # 8 histogram + box plot
    ui.topic("8. Histograms and box plots",
             "A histogram shows the shape of one distribution; a box plot compares several groups through the median, quartiles and whiskers.",
             None, None)
    f = px.box(df, x="season", y=col, points="outliers", labels={col: var_label, "season": "Season"})
    f.update_traces(marker_color=COL["lime"], line_color=COL["lime"])
    st.plotly_chart(ui.style(f, height=420, title=f"{var_label} by season", legend=False), width="stretch")
    ui.interpret("Compare the medians (centre lines) across seasons: if they drift, the distribution is not stable over time, which is one reason a single pooled mean can mislead.")

# =====================================================================  INFERENTIAL
with tab_i:
    pop = df[col].dropna().values
    # 1 sampling methods
    ui.topic("1. Sampling methods",
             "How a sample is chosen affects its accuracy. We repeatedly draw samples of the same size with four methods and compare "
             "the estimates with the true population mean.",
             r"\text{bias}=E[\hat{\mu}]-\mu", [inf.sample_simple, inf.sample_systematic, inf.sample_stratified, inf.sample_cluster])
    n_m = st.slider("Sample size", 30, 300, 60, 10, key="nm")
    reps = st.slider("Repetitions", 100, 600, 200, 100)
    res, mu_true = inf.compare_sampling_methods(df.reset_index(drop=True), col, n_m, reps)
    st.dataframe(res.round(3), hide_index=True, width="stretch")
    f = px.bar(res, x="method", y="std_error", color="method", labels={"std_error": "Standard error of the estimate", "method": ""})
    st.plotly_chart(ui.style(f, height=320, title="Precision of each sampling method (lower is better)", legend=False), width="stretch")
    best_m, worst_m = res.loc[res.std_error.idxmin(), "method"], res.loc[res.std_error.idxmax(), "method"]
    ui.interpret(f"Bias is close to zero for every method; they differ in precision. In this run **{best_m}** had the smallest standard error and "
                 f"**{worst_m}** the largest. Stratifying by season removes between-season variation, while cluster sampling suffers because innings at one ground resemble each other.")
    st.divider()

    # 2 sampling distribution + SE
    ui.topic("2. Sampling distribution and standard error",
             "The **sampling distribution** is the distribution of a statistic (here x̄) over many samples. Its standard deviation is the **standard error**.",
             r"SE(\bar{x})=\frac{\sigma}{\sqrt{n}}", [inf.sampling_distribution, inf.standard_error_table])
    se_tab = inf.standard_error_table(pop)
    st.dataframe(se_tab.round(3), hide_index=True, width="stretch")
    f = go.Figure()
    f.add_scatter(x=se_tab.n, y=se_tab.theoretical_SE, name="σ/√n (theory)", mode="lines+markers", line=dict(color=COL["lime"]))
    f.add_scatter(x=se_tab.n, y=se_tab.simulated_SE, name="Simulated (2000 samples)", mode="markers", marker=dict(size=11, color=COL["orange"]))
    f.update_xaxes(title="Sample size n")
    f.update_yaxes(title=f"Standard error ({unit})")
    st.plotly_chart(ui.style(f, height=340, title="Standard error shrinks with √n"), width="stretch")
    ui.interpret("Quadrupling the sample size halves the standard error. Simulation matches the formula closely.")
    st.divider()

    # 3 CLT
    ui.topic("3. Central Limit Theorem",
             "For large n the distribution of the sample mean is approximately normal, **whatever the shape of the population**. "
             "We use runs scored off a single ball - a strongly skewed discrete variable (many 0s and 1s, few 4s and 6s).",
             r"\bar{X}_n \;\xrightarrow{d}\; \mathcal{N}\!\left(\mu,\frac{\sigma^2}{n}\right)", inf.clt_demo)
    balls = ui.get("deliveries")
    balls = balls[(balls.is_super_over == 0) & (balls.legal == 1)].total_runs.values
    clt = inf.clt_demo(balls, ns=(1, 5, 30, 100))
    cols = st.columns(4)
    for cc, (n_, means) in zip(cols, clt.items()):
        f = px.histogram(means, nbins=35)
        f.update_traces(marker_color=COL["purple"])
        f.update_xaxes(title="Sample mean (runs/ball)")
        cc.plotly_chart(ui.style(f, height=260, title=f"n = {n_}  (skew {stats.skew(means):.2f})", legend=False), width="stretch")
    ui.interpret(f"A single ball is highly skewed (skew {stats.skew(balls):.2f}) but means of 30+ balls already look bell-shaped. "
                 "This is why t-tests and confidence intervals work even for non-normal cricket data.")
    st.divider()

    # 4 CI
    ui.topic("4. Confidence intervals and margin of error",
             "A confidence interval is a range built so that, over repeated sampling, it contains the true mean with the stated frequency. "
             "The **margin of error** is half its width.",
             r"\bar{x}\pm t_{\alpha/2,\,n-1}\frac{s}{\sqrt{n}},\qquad MOE=t^*\frac{s}{\sqrt n}", [inf.mean_ci, inf.prop_ci, inf.ci_coverage])
    c1, c2 = st.columns(2)
    conf = c1.select_slider("Confidence level", [0.80, 0.90, 0.95, 0.99], 0.95)
    nci = c2.slider("Sample size", 10, 500, 30, 10, key="nci")
    sm = pd.Series(pop).sample(nci, random_state=7)
    ci = inf.mean_ci(sm, conf)
    c = st.columns(4)
    c[0].metric("Sample mean", f"{ci['mean']:.2f}")
    c[1].metric("Standard error", f"{ci['se']:.2f}")
    c[2].metric("Margin of error", f"±{ci['moe']:.2f}")
    c[3].metric(f"{conf:.0%} CI", f"[{ci['low']:.1f}, {ci['high']:.1f}]")
    cov, mu_pop = inf.ci_coverage(pop, nci, conf, 100)
    cov["i"] = range(len(cov))
    f = go.Figure()
    for r in cov.itertuples():
        f.add_scatter(x=[r.low, r.high], y=[r.i, r.i], mode="lines", line=dict(color=COL["lime"] if r.covers else COL["orange"], width=2), showlegend=False)
    f.add_vline(x=mu_pop, line_dash="dash", line_color=COL["text"], annotation_text="true μ")
    f.update_xaxes(title=var_label)
    f.update_yaxes(title="Repeated sample #")
    st.plotly_chart(ui.style(f, height=420, title=f"100 simulated {conf:.0%} intervals ({cov.covers.mean():.0%} contain the true mean)", legend=False), width="stretch")
    m_dec = ui.decided_matches()
    pc = inf.prop_ci(int((m_dec.bat_first_won == 0).sum()), len(m_dec), conf)
    st.write(f"**Proportion example:** chasing teams won {pc['p']:.1%} of {len(m_dec)} decided matches; Wilson {conf:.0%} CI = [{pc['low']:.1%}, {pc['high']:.1%}].")
    ui.interpret("Orange intervals miss the true mean - about (1 - confidence) of them should. Higher confidence or smaller n gives a wider interval.")
    st.divider()

    # 5 hypothesis testing
    ui.topic("5. Hypothesis testing, p-values and t-tests",
             "State a null hypothesis H₀ (no effect) and an alternative H₁. The **p-value** is the probability of data at least this extreme if H₀ is true. "
             "Reject H₀ when p < α (usually 0.05).",
             r"t=\frac{\bar{x}-\mu_0}{s/\sqrt{n}},\qquad t_{Welch}=\frac{\bar{x}_1-\bar{x}_2}{\sqrt{s_1^2/n_1+s_2^2/n_2}}",
             [inf.one_sample_t, inf.welch_t, inf.paired_t, inf.binomial_toss, inf.chi2_toss_decision])
    st.markdown("**(a) One-sample t-test** - H₀: mean = μ₀  vs  H₁: mean ≠ μ₀")
    mu0 = st.number_input(f"Hypothesised mean μ₀ ({unit})", value=float(round(np.mean(pop) - 5, 1)))
    r = inf.one_sample_t(pop, mu0)
    st.write(f"t = {r['t']:.3f}, df = {r['df']}, **p = {r['p']:.4g}** -> " + ("reject H₀ at α = 0.05." if r["p"] < .05 else "fail to reject H₀ at α = 0.05."))
    st.markdown("**(b) Two-sample Welch t-test** - did scoring change between eras?")
    cut = st.slider("Era split: before vs from season", 2010, 2025, 2018)
    a_, b_ = df[df.season < cut][col].dropna(), df[df.season >= cut][col].dropna()
    if len(a_) > 2 and len(b_) > 2:
        w = inf.welch_t(a_, b_)
        st.write(f"Mean before {cut}: {w['mean_a']:.2f}; from {cut}: {w['mean_b']:.2f}; t = {w['t']:.2f}; **p = {w['p']:.3g}**; Cohen's d = {w['cohen_d']:.2f}.")
    st.markdown("**(c) Paired t-test** - Powerplay vs Death-over run rate in the same innings")
    pr = inf.phase_rate_pairs(ui.get("deliveries"))
    pt = inf.paired_t(pr.death_rpo, pr.powerplay_rpo)
    st.write(f"Mean death-over rate {pr.death_rpo.mean():.2f} vs powerplay {pr.powerplay_rpo.mean():.2f} runs/over; t = {pt['t']:.2f}; **p = {pt['p']:.3g}** (n = {len(pr)} innings).")
    st.markdown("**(d) Binomial test** - is the toss winner more likely to win?  H₀: P(toss winner wins) = 0.5")
    bt = inf.binomial_toss(m_dec)
    st.write(f"Toss winner won {bt['k']} of {bt['n']} ({bt['p_hat']:.1%}); **p = {bt['p']:.3f}** -> " + ("significant." if bt["p"] < .05 else "no significant toss advantage."))
    st.markdown("**(e) Chi-square test of independence** - is toss decision associated with winning?")
    tab, chi = inf.chi2_toss_decision(m_dec)
    st.dataframe(tab.rename(columns={0.0: "Toss winner lost", 1.0: "Toss winner won"}), width="stretch")
    st.write(f"χ² = {chi['chi2']:.2f}, df = {chi['dof']}, **p = {chi['p']:.4f}**.")
    ui.interpret("Statistical significance is not the same as practical importance: check effect sizes (Cohen's d, win-rate differences). "
                 "Testing many hypotheses raises the chance of a false positive.")
    st.divider()

    # 6 type I/II + power
    ui.topic("6. Type I error, Type II error and statistical power",
             "**Type I error (α):** rejecting a true H₀. **Type II error (β):** failing to reject a false H₀. **Power = 1 - β**, the chance of detecting a real effect. "
             "Both are measured below by simulation on the real data.",
             r"\alpha=P(\text{reject }H_0\mid H_0\text{ true}),\quad \beta=P(\text{fail to reject}\mid H_1\text{ true}),\quad \text{power}=1-\beta",
             [inf.type1_simulation, inf.type2_simulation, inf.power_curve, inf.required_n])
    c1, c2, c3 = st.columns(3)
    alpha = c1.select_slider("α", [0.01, 0.05, 0.10], 0.05)
    nn = c2.slider("n per group", 10, 200, 30, 5, key="pw")
    eff = c3.slider(f"True difference ({unit})", 1.0, 30.0, 10.0, 1.0) if col == "runs" else c3.slider("True difference (in σ units)", 0.1, 1.0, 0.3, 0.1) * float(np.std(pop))
    t1 = inf.type1_simulation(pop, nn, alpha, 1000)
    t2 = inf.type2_simulation(pop, eff, nn, alpha, 1000)
    c = st.columns(3)
    c[0].metric("Simulated Type I rate (H₀ true)", f"{t1:.3f}", f"target α = {alpha}")
    c[1].metric("Simulated power", f"{t2['power']:.3f}")
    c[2].metric("Type II error β", f"{t2['beta']:.3f}")
    sd_ = float(np.std(pop, ddof=1))
    pcv, d_ = inf.power_curve(sd_, eff, list(range(5, 301, 5)), alpha)
    f = px.line(pcv, x="n_per_group", y="power", labels={"n_per_group": "Sample size per group", "power": "Power (1 - β)"})
    f.add_hline(y=.8, line_dash="dash", line_color=COL["muted"], annotation_text="0.80 target")
    f.update_traces(line_color=COL["lime"])
    st.plotly_chart(ui.style(f, height=340, title=f"Power curve (effect = {eff:.1f} {unit}, Cohen's d = {d_:.2f})", legend=False), width="stretch")
    st.write(f"Sample size needed per group for 80% power: **{inf.required_n(sd_, eff, .8, alpha):.0f}**.")
    ui.interpret("The simulated Type I rate matches α by construction. Small effects need large samples - an underpowered test can miss a genuine change.")
    st.divider()

    # 7 sampling bias
    ui.topic("7. Sampling bias",
             "A sample is biased when some innings are more likely to be included than others. We estimate the mean from convenient but unrepresentative subsets "
             "and check whether their 95% CI contains the true population mean.",
             r"\text{bias}=E[\hat\theta]-\theta", inf.sampling_bias_demo)
    sb = inf.sampling_bias_demo(df)
    st.dataframe(sb.round(2), hide_index=True, width="stretch")
    f = go.Figure()
    f.add_scatter(x=sb["mean"], y=sb["sample"], mode="markers", marker=dict(size=10, color=[COL["lime"] if c_ else COL["orange"] for c_ in sb.contains_pop_mean]),
                  error_x=dict(type="data", symmetric=False, array=sb.ci_high - sb["mean"], arrayminus=sb["mean"] - sb.ci_low), showlegend=False)
    f.add_vline(x=pop.mean(), line_dash="dash", line_color=COL["text"], annotation_text="true μ")
    f.update_xaxes(title=var_label)
    st.plotly_chart(ui.style(f, height=340, title="Mean and 95% CI by sampling frame", legend=False), width="stretch")
    ui.interpret("Orange samples miss the true mean even though their CIs are narrow: a larger biased sample is still biased. "
                 "Notably, second-innings totals are cut short once the target is reached, so using first innings only is itself a selection effect.")
