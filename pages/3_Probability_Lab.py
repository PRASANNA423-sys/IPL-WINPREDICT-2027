"""Module 3 - Probability for machine learning, computed on IPL data."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from src import live_ui
from src import probability as pr
from src import ui
from src.config import COL

ui.setup("Probability Lab", "Probability rules and distributions, calculated from real IPL matches", ui.TAG_EDU)

m = ui.decided_matches()
inn = ui.get("innings")
inn = inn[(inn.dls == 0)]
deliv = ui.get("deliveries")
deliv = deliv[deliv.is_super_over == 0]
ev = pr.event_masks(m)
A, B, C, D = (ev[k] for k in ev)
st.caption(f"Sample space: {len(m):,} decided IPL matches (no-result matches excluded). Each match is one outcome.")

t1, t2, t3, t4 = st.tabs(["Rules & events", "Bayes & total probability", "Random variables & distributions", "LLN & counting"])

with t1:
    ui.topic("1. Basic probability, events and complement rule",
             "An **event** is a set of outcomes. Probability = favourable outcomes / total outcomes. The **complement** of A is 'A does not happen'.",
             r"P(E)=\frac{|E|}{|S|},\qquad P(A^c)=1-P(A)", pr.prob)
    tp = pr.team_win_prob(m)
    team = st.selectbox("Team", list(tp.index), key="team1")
    p_t = float(tp.loc[team, "P(win)"])
    c = st.columns(4)
    c[0].metric(f"P({team} wins)", f"{p_t:.3f}")
    c[1].metric("Complement P(loses)", f"{1 - p_t:.3f}")
    c[2].metric("P(toss winner wins)", f"{pr.prob(A):.3f}")
    c[3].metric("P(chasing team wins)", f"{pr.prob(B):.3f}")
    c2 = st.columns(2)
    thr = c2[0].slider("Innings score threshold", 120, 240, 180, 5)
    pa = pr.prob_above(inn.runs, thr)
    c2[1].metric(f"P(innings score ≥ {thr})", f"{pa['empirical']:.3f}", f"normal model: {pa['normal_model']:.3f}")
    f = px.bar(tp.reset_index().sort_values("P(win)"), x="P(win)", y="team", orientation="h", hover_data=["wins", "matches"])
    f.update_traces(marker_color=COL["lime"])
    st.plotly_chart(ui.style(f, height=440, title="P(win) for every franchise (all seasons)", legend=False), width="stretch")
    ui.interpret(f"{team} has won {p_t:.1%} of its decided matches. P(win) + P(lose) = 1 by the complement rule.")
    st.divider()

    ui.topic("2. Addition rule, mutually exclusive and independent events",
             "**Addition rule:** P(A∪B) = P(A) + P(B) − P(A∩B). **Mutually exclusive** events cannot both happen (P(A∩B)=0). "
             "**Independent** events satisfy P(A∩B) = P(A)·P(B).",
             r"P(A\cup B)=P(A)+P(B)-P(A\cap B),\qquad A\perp B \iff P(A\cap B)=P(A)P(B)", [pr.addition_rule, pr.independence_check])
    ar = pr.addition_rule(A, B)
    st.write(f"**A** = toss winner wins, **B** = chasing team wins.")
    st.dataframe(pd.DataFrame({"Quantity": ["P(A)", "P(B)", "P(A∩B)", "P(A)+P(B)−P(A∩B)", "P(A∪B) by direct counting"],
                               "Value": [ar["pA"], ar["pB"], ar["pAB"], ar["by_rule"], ar["direct"]]}).round(4), hide_index=True, width="stretch")
    me = pr.prob(B & C)
    st.write(f"**Mutually exclusive:** 'chasing team wins' and 'bat-first team wins' -> P(B∩C) = {me:.1f} (cannot both happen), so P(B∪C) = P(B)+P(C) = {pr.prob(B) + pr.prob(C):.3f}.")
    ind = pr.independence_check(A, B)
    st.write(f"**Independence check:** P(A∩B) = {ind['pAB']:.4f} vs P(A)·P(B) = {ind['pA_pB']:.4f}; chi-square p = {ind['chi2_p']:.4f} -> "
             + ("evidence of dependence between these events (the toss winner chooses the role, which is linked to chasing)." if ind["chi2_p"] < .05 else "no evidence of dependence at the 5% level."))
    ui.interpret("The addition rule matches direct counting exactly. Whether two events are independent is a question for the data: compare P(A∩B) with P(A)·P(B) and the chi-square p-value above.")
    st.divider()

    ui.topic("3. Multiplication rule and conditional probability",
             "**Conditional probability** is the probability of A once we know G happened. **Multiplication rule:** P(A∩G) = P(G)·P(A|G).",
             r"P(A\mid G)=\frac{P(A\cap G)}{P(G)},\qquad P(A\cap G)=P(G)\,P(A\mid G)", pr.conditional)
    toss_dec = m.toss_decision == "field"
    rows = [("P(win | won the toss)", pr.conditional(m.winner == m.toss_winner, m.toss_winner.notna())),
            ("P(win | chasing)", pr.conditional(B, B | C)),
            ("P(chasing team wins | toss winner chose to field)", pr.conditional(B, toss_dec)),
            ("P(bat-first team wins | toss winner chose to bat)", pr.conditional(C, ~toss_dec)),
            ("P(chasing team wins | score1 ≥ 180)", pr.conditional(B, m.score1 >= 180)),
            ("P(chasing team wins | score1 < 150)", pr.conditional(B, m.score1 < 150))]
    cd = pd.DataFrame(rows, columns=["Conditional probability", "Value"])
    st.dataframe(cd.round(4), hide_index=True, width="stretch")
    f = px.bar(cd, x="Value", y="Conditional probability", orientation="h")
    f.add_vline(x=.5, line_dash="dash", line_color=COL["muted"])
    f.update_traces(marker_color=COL["blue"])
    st.plotly_chart(ui.style(f, height=330, title="Conditional win probabilities", legend=False), width="stretch")
    mult = pr.prob(toss_dec) * pr.conditional(B, toss_dec)
    st.write(f"Multiplication rule check: P(field)·P(chase wins | field) = {pr.prob(toss_dec):.3f} × {pr.conditional(B, toss_dec):.3f} = {mult:.4f} = P(field ∩ chase wins) = {pr.prob(toss_dec & B):.4f}.")
    ui.interpret("Conditioning on extra information (the toss decision or the first-innings total) changes the probability. Compare each bar with the 0.5 reference line.")

with t2:
    ui.topic("4. Total probability, prior, likelihood, posterior and Bayes' theorem",
             "**Total probability:** split the sample space into a partition and add. **Bayes' theorem** reverses a conditional: "
             "it updates a **prior** belief with evidence through the **likelihood** to give the **posterior**.",
             r"P(H)=\sum_i P(H\mid B_i)P(B_i),\qquad P(H\mid E)=\frac{P(E\mid H)\,P(H)}{P(E\mid H)P(H)+P(E\mid \neg H)P(\neg H)}",
             [pr.bayes, pr.bayes_score_example])
    ph = float((m.toss_decision == "bat").mean())
    pw_bat = pr.conditional(m.winner == m.toss_winner, m.toss_decision == "bat")
    pw_fld = pr.conditional(m.winner == m.toss_winner, m.toss_decision == "field")
    st.markdown("**Total probability** - partition by the toss decision:")
    st.write(f"P(toss winner wins) = P(win|bat)·P(bat) + P(win|field)·P(field) = {pw_bat:.3f}×{ph:.3f} + {pw_fld:.3f}×{1 - ph:.3f} = "
             f"**{pw_bat * ph + pw_fld * (1 - ph):.4f}** (direct count: {pr.prob(A):.4f}).")
    st.markdown("**Bayes' theorem** - H = 'team wins', E = 'team scores at least X'")
    X = st.slider("Score threshold X", 140, 220, 180, 5, key="bayes")
    iw = inn.dropna(subset=["won"])
    br = pr.bayes_score_example(iw, X)
    st.dataframe(pd.DataFrame({"Term": ["Prior P(win)", "Likelihood P(≥X | win)", "Evidence P(≥X)", "Posterior P(win | ≥X) by Bayes", "Posterior by direct counting"],
                               "Value": [br["prior"], br["likelihood"], br["evidence"], br["posterior"], br["direct_check"]]}).round(4), hide_index=True, width="stretch")
    f = go.Figure(go.Bar(x=["Prior P(win)", "Posterior P(win | score ≥ X)"], y=[br["prior"], br["posterior"]], marker_color=[COL["muted"], COL["lime"]]))
    f.update_yaxes(title="Probability", range=[0, 1])
    st.plotly_chart(ui.style(f, height=300, title="Prior -> posterior after seeing a high score", legend=False), width="stretch")
    ui.interpret(f"Before the match a team wins with probability {br['prior']:.2f}; after learning it scored ≥ {X}, that becomes {br['posterior']:.2f}. "
                 "Bayes' theorem and direct counting agree, which verifies the calculation.")
    st.markdown("**Prior -> posterior over seasons (Beta-Binomial)** - belief about a team's win rate, updated season by season")
    team_b = st.selectbox("Team", list(pr.team_win_prob(m).index), key="team_b")
    tm = m[(m.team1 == team_b) | (m.team2 == team_b)]
    ws = {int(s): (int((g.winner == team_b).sum()), int((g.winner != team_b).sum())) for s, g in tm.groupby("season")}
    post = pr.beta_update(ws)
    f = go.Figure()
    f.add_scatter(x=post.season, y=post.high90, line=dict(width=0), showlegend=False)
    f.add_scatter(x=post.season, y=post.low90, fill="tonexty", fillcolor="rgba(182,244,92,0.18)", line=dict(width=0), name="90% credible interval")
    f.add_scatter(x=post.season, y=post.posterior_mean, mode="lines+markers", name="Posterior mean", line=dict(color=COL["lime"]))
    f.update_xaxes(title="Season")
    f.update_yaxes(title="Win probability", range=[0, 1])
    st.plotly_chart(ui.style(f, height=340, title=f"{team_b}: posterior win probability (prior Beta(1,1))"), width="stretch")

with t3:
    ui.topic("5. Random variables, PMF, PDF, CDF, expected value and variance",
             "A **random variable** maps outcomes to numbers. A **discrete** one has a **PMF**; a **continuous** one has a **PDF**; both have a **CDF** F(x)=P(X≤x).",
             r"E[X]=\sum x\,p(x),\quad Var(X)=E[(X-E[X])^2],\quad F(x)=P(X\le x)=\int_{-\infty}^{x}f(t)\,dt", [pr.pmf_table, pr.normal_fit])
    st.markdown("**Discrete: wickets lost in an innings (X)**")
    p, ex, var = pr.pmf_table(inn.wickets)
    c = st.columns(3)
    c[0].metric("E[X]", f"{ex:.3f}")
    c[1].metric("Var(X)", f"{var:.3f}")
    c[2].metric("Std", f"{np.sqrt(var):.3f}")
    a, b = st.columns(2)
    f = px.bar(x=p.index, y=p.values, labels={"x": "Wickets lost", "y": "P(X = x)"})
    f.update_traces(marker_color=COL["blue"])
    a.plotly_chart(ui.style(f, height=320, title="PMF of wickets lost", legend=False), width="stretch")
    f = go.Figure(go.Scatter(x=p.index, y=np.cumsum(p.values), mode="lines+markers", line_shape="hv", line_color=COL["lime"]))
    f.update_xaxes(title="Wickets lost")
    f.update_yaxes(title="P(X ≤ x)")
    b.plotly_chart(ui.style(f, height=320, title="CDF of wickets lost", legend=False), width="stretch")
    st.markdown("**Continuous: innings total modelled as Normal(μ, σ)**")
    mu, sd = pr.normal_fit(inn.runs)
    g = np.linspace(60, 260, 300)
    a, b = st.columns(2)
    f = go.Figure()
    f.add_histogram(x=inn.runs, histnorm="probability density", nbinsx=40, marker_color=COL["blue"], opacity=.6, name="Observed")
    f.add_scatter(x=g, y=stats.norm.pdf(g, mu, sd), name="Normal PDF", line_color=COL["lime"])
    f.update_xaxes(title="Innings total (runs)")
    f.update_yaxes(title="Density")
    a.plotly_chart(ui.style(f, height=320, title=f"PDF: N({mu:.1f}, {sd:.1f}²)"), width="stretch")
    xs = np.sort(inn.runs.values)
    f = go.Figure()
    f.add_scatter(x=xs, y=np.arange(1, len(xs) + 1) / len(xs), name="Empirical CDF", line_color=COL["orange"])
    f.add_scatter(x=g, y=stats.norm.cdf(g, mu, sd), name="Normal CDF", line_color=COL["lime"])
    f.update_xaxes(title="Innings total (runs)")
    f.update_yaxes(title="P(X ≤ x)")
    b.plotly_chart(ui.style(f, height=320, title="CDF: empirical vs Normal"), width="stretch")
    ui.interpret("Teams lose about 6 wickets per innings on average. The normal curve tracks the empirical CDF closely, so normal-model probabilities (e.g. P(score ≥ 180)) are reasonable.")
    st.divider()

    ui.topic("6. Binomial distribution",
             "Number of successes in n independent trials with success probability p. Example: wins in a 14-match league stage.",
             r"P(X=k)=\binom{n}{k}p^k(1-p)^{n-k},\quad E[X]=np,\quad Var(X)=np(1-p)", pr.binomial_season)
    tpw = pr.team_win_prob(m)
    tb = st.selectbox("Team (p = historical win rate)", list(tpw.index), key="binom_team")
    p0 = float(tpw.loc[tb, "P(win)"])
    c1, c2 = st.columns(2)
    p_user = c1.slider("Win probability p per match", 0.05, 0.95, round(p0, 2), 0.01)
    qual = c2.slider("Wins needed to (roughly) qualify", 5, 10, 8)
    bn = pr.binomial_season(p_user, 14, qual)
    f = go.Figure(go.Bar(x=bn["k"], y=bn["pmf"], marker_color=[COL["lime"] if k >= qual else COL["blue"] for k in bn["k"]]))
    f.update_xaxes(title="Wins in 14 matches")
    f.update_yaxes(title="P(X = k)")
    st.plotly_chart(ui.style(f, height=320, title=f"Binomial(14, {p_user:.2f}); green = qualifying wins", legend=False), width="stretch")
    st.write(f"Expected wins = {bn['mean']:.2f}, variance = {bn['var']:.2f}, **P(≥ {qual} wins) = {bn['p_qualify']:.3f}**.")
    ui.interpret("This is a simplified model: it assumes the same p against every opponent and independent matches.")
    st.divider()

    ui.topic("7. Poisson distribution",
             "Counts of rare independent events in a fixed interval. Example: sixes hit in one over. A Poisson has mean = variance.",
             r"P(X=k)=\frac{\lambda^k e^{-\lambda}}{k!},\quad E[X]=Var(X)=\lambda", pr.poisson_fit)
    what = st.radio("Count per over", ["Sixes", "Wickets"], horizontal=True)
    cnt = deliv.groupby(["match_id", "innings", "over"])["is_six" if what == "Sixes" else "is_wicket"].sum().values
    pf = pr.poisson_fit(cnt)
    f = go.Figure()
    f.add_bar(x=pf["k"], y=pf["observed"], name="Observed", marker_color=COL["blue"])
    f.add_scatter(x=pf["k"], y=pf["poisson"], name=f"Poisson(λ={pf['lam']:.3f})", mode="lines+markers", line_color=COL["lime"])
    f.update_xaxes(title=f"{what} in an over")
    f.update_yaxes(title="Probability")
    st.plotly_chart(ui.style(f, height=320, title=f"{what} per over: observed vs Poisson"), width="stretch")
    st.write(f"Mean λ = {pf['lam']:.3f}, variance = {pf['variance']:.3f} (variance/mean = {pf['variance'] / pf['lam']:.2f}).")
    ui.interpret("A variance/mean ratio near 1 supports the Poisson model; a ratio above 1 (overdispersion) means events cluster - e.g. batters 'going after' a bowler.")

with t4:
    ui.topic("8. Law of Large Numbers",
             "As the number of observations grows, the sample average converges to the true expected value.",
             r"\bar{X}_n \xrightarrow{n\to\infty} \mu", pr.lln_running)
    which = st.radio("Quantity", ["Chasing team wins (proportion)", "Runs per ball (mean)"], horizontal=True)
    seed = st.number_input("Shuffle seed", 0, 999, 0, key="lln")
    if which.startswith("Chas"):
        vals = (m.bat_first_won == 0).astype(float).values
    else:
        vals = deliv[deliv.legal == 1].total_runs.values[:20000]
    run, mu_ = pr.lln_running(vals, int(seed))
    f = go.Figure()
    f.add_scatter(y=run, mode="lines", line_color=COL["lime"], name="Running average")
    f.add_hline(y=mu_, line_dash="dash", line_color=COL["orange"], annotation_text=f"true value {mu_:.3f}")
    f.update_xaxes(title="Number of observations", type="log")
    f.update_yaxes(title="Running average")
    st.plotly_chart(ui.style(f, height=340, title="Running average converges to the true value", legend=False), width="stretch")
    ui.interpret("Early averages swing wildly; after a few hundred observations they settle. Short IPL seasons (14 games) are therefore very noisy measures of team quality.")
    st.divider()

    ui.topic("9. Permutations and combinations",
             "**Permutation:** ordered arrangements. **Combination:** unordered selections.",
             r"P(n,r)=\frac{n!}{(n-r)!},\qquad C(n,r)=\binom{n}{r}=\frac{n!}{r!(n-r)!}", pr.counting_examples)
    st.dataframe(pd.DataFrame(list(pr.counting_examples().items()), columns=["Cricket question", "Count"]), hide_index=True, width="stretch")
    n_ = st.slider("n", 2, 20, 11)
    r_ = st.slider("r", 0, n_, min(3, n_))
    import math
    st.write(f"P({n_},{r_}) = **{math.perm(n_, r_):,}**   |   C({n_},{r_}) = **{math.comb(n_, r_):,}**")
    ui.interpret("Order matters for batting positions (permutations) but not for selecting a squad (combinations).")
