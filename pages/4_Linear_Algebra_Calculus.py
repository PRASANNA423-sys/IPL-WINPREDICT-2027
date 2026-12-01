"""Module 4 - Linear algebra and calculus demonstrated on IPL feature matrices."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import optimize

from src import calculus as ca
from src import linear_algebra as la
from src import live_ui, ui
from src.config import COL

ui.setup("Linear Algebra & Calculus", "Matrices, PCA, SVD, derivatives and gradient descent on IPL team data", ui.TAG_EDU)
# live_ui.render_stack_live_banner(4, "Win-Probability Gradients (dP/d6 & dP/dWkt)", "p4")  # Live feed removed
tab_la, tab_ca = st.tabs(["Linear algebra", "Calculus & optimisation"])

M = la.team_season_matrix(ui.get("innings"))
FEATS = la.FEATURES

# ================================================================= LINEAR ALGEBRA
with tab_la:
    st.caption(f"Feature matrix: {len(M)} team-seasons (rows) x {len(FEATS)} features (columns) from real IPL results. "
               "Each row is one team in one season (min. 10 matches).")
    with st.expander("Show the feature matrix"):
        st.dataframe(M[["label", "matches"] + FEATS].round(2), hide_index=True, width="stretch")

    labels = list(M.label)
    ui.topic("1. Vectors", "A vector is an ordered list of numbers. A team-season's feature vector summarises its style and results.",
             r"\mathbf{v}=(v_1,v_2,\dots,v_n)\in\mathbb{R}^n", None)
    c1, c2 = st.columns(2)
    la_ = c1.selectbox("Vector a", labels, index=labels.index(next(l for l in labels if l.startswith("Chennai") and l.endswith("2018"))) if any(l.startswith("Chennai") and l.endswith("2018") for l in labels) else 0)
    lb_ = c2.selectbox("Vector b", labels, index=min(5, len(labels) - 1))
    a = M.loc[M.label == la_, FEATS].iloc[0].values.astype(float)
    b = M.loc[M.label == lb_, FEATS].iloc[0].values.astype(float)
    st.dataframe(pd.DataFrame([a, b], index=[la_, lb_], columns=FEATS).round(2), width="stretch")
    st.write(f"a + b = {np.round(a + b, 2)}   |   a − b = {np.round(a - b, 2)}   |   2a = {np.round(2 * a, 2)}")
    st.divider()

    ui.topic("2. Dot product, cross product and vector norms",
             "The **dot product** measures alignment, the **cross product** (3-D only) gives a perpendicular vector, and a **norm** measures length.",
             r"\mathbf a\cdot\mathbf b=\sum a_ib_i=\|a\|\|b\|\cos\theta,\quad \|v\|_p=\Big(\sum|v_i|^p\Big)^{1/p}", [la.norms])
    st.write(f"**a · b** = {np.dot(a, b):,.2f}")
    nm = la.norms(a)
    st.write(f"Norms of a: L1 = {nm['L1']:.2f}, L2 = {nm['L2']:.2f}, L∞ = {nm['Linf']:.2f}")
    i3 = [FEATS.index(f) for f in ("avg_score", "avg_conceded", "win_pct")]
    a3, b3 = a[i3], b[i3]
    st.write(f"**Cross product** (3-D sub-vectors of avg_score, avg_conceded, win_pct): a × b = {np.round(np.cross(a3, b3), 2)}. "
             f"It is perpendicular to both inputs: (a×b)·a = {np.dot(np.cross(a3, b3), a3):.6f}.")
    ui.interpret("Raw feature vectors are dominated by large-valued columns (scores near 170, dot% near 35), which is why we standardise before PCA or comparing teams.")
    st.divider()

    ui.topic("3. Matrix addition, subtraction, multiplication and determinant",
             "Matrices are tables of numbers. Addition/subtraction work element-wise; multiplication combines rows with columns; "
             "the determinant is a scalar that is zero when the matrix cannot be inverted.",
             r"(A+B)_{ij}=A_{ij}+B_{ij},\quad (AB)_{ij}=\sum_k A_{ik}B_{kj},\quad \det A", None)
    seasons = sorted(M.season.unique())
    sA, sB = st.select_slider("Compare seasons", seasons, value=(seasons[-5], seasons[-1]))
    common = sorted(set(M[M.season == sA].batting_team) & set(M[M.season == sB].batting_team))[:3]
    f3 = ["avg_score", "avg_conceded", "win_pct"]
    if len(common) == 3:
        A = M[(M.season == sA) & M.batting_team.isin(common)].set_index("batting_team").loc[common, f3].values
        B = M[(M.season == sB) & M.batting_team.isin(common)].set_index("batting_team").loc[common, f3].values
        dfm = lambda X: pd.DataFrame(X, index=common, columns=f3).round(2)
        c = st.columns(3)
        c[0].write(f"**A** (season {sA})"); c[0].dataframe(dfm(A))
        c[1].write(f"**B** (season {sB})"); c[1].dataframe(dfm(B))
        c[2].write("**B − A** (change)"); c[2].dataframe(dfm(B - A))
        st.write("**A + B**"); st.dataframe(dfm(A + B), width="stretch")
        st.write("**A · Bᵀ** (3×3 product: how aligned each team in A is with each team in B)"); st.dataframe(dfm(A @ B.T), width="stretch")
        st.write(f"**det(A)** = {np.linalg.det(A):,.2f}   |   **det(A·Bᵀ)** = {np.linalg.det(A @ B.T):,.2f}")
    else:
        st.info("Fewer than 3 common teams for these two seasons; choose other seasons.")
    st.divider()

    Z = la.standardize(M[FEATS].values)
    C, evals, evecs, scores = la.manual_pca(Z)
    ui.topic("4. Eigenvalues and eigenvectors",
             "For a square matrix C, an eigenvector v keeps its direction under C and is only scaled by the eigenvalue λ. "
             "For the covariance (here: correlation) matrix of the standardised features, eigenvectors are the principal directions of variation.",
             r"C\mathbf v=\lambda\mathbf v,\qquad \det(C-\lambda I)=0", [la.manual_pca])
    st.write("**Covariance matrix of the standardised features** (= correlation matrix)")
    f = px.imshow(pd.DataFrame(C, index=FEATS, columns=FEATS).round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    st.plotly_chart(ui.style(f, height=420, title="Covariance of standardised features"), width="stretch")
    st.dataframe(pd.DataFrame({"Eigenvalue λ": evals, "Share of variance": evals / evals.sum()},
                              index=[f"λ{i + 1}" for i in range(len(evals))]).round(4), width="stretch")
    resid = np.abs(C @ evecs[:, 0] - evals[0] * evecs[:, 0]).max()
    st.write(f"Verification: max |C·v₁ − λ₁·v₁| = {resid:.2e} (zero up to rounding). Sum of eigenvalues = {evals.sum():.3f} = trace(C) = {np.trace(C):.3f}.")
    st.divider()

    ui.topic("5. Principal Component Analysis (PCA)",
             "PCA rotates standardised data onto orthogonal directions (principal components) that capture the most variance, "
             "reducing 7 correlated features to a few. **Features are standardised first** so no column dominates by its units.",
             r"Z=\frac{X-\mu}{\sigma},\quad \text{scores}=Z\,V_k", [la.sklearn_pca])
    sk, sk_scores = la.sklearn_pca(Z, 2)
    st.write(f"Manual eigen-decomposition explained variance (PC1, PC2): {evals[0] / evals.sum():.4f}, {evals[1] / evals.sum():.4f}  |  "
             f"scikit-learn PCA: {sk.explained_variance_ratio_[0]:.4f}, {sk.explained_variance_ratio_[1]:.4f}  (they agree).")
    a_, b_ = st.columns(2)
    f = go.Figure()
    f.add_bar(x=[f"PC{i + 1}" for i in range(len(evals))], y=evals / evals.sum(), name="Variance share", marker_color=COL["blue"])
    f.add_scatter(x=[f"PC{i + 1}" for i in range(len(evals))], y=np.cumsum(evals / evals.sum()), name="Cumulative", line_color=COL["lime"])
    f.update_yaxes(title="Explained variance ratio")
    a_.plotly_chart(ui.style(f, height=380, title="Scree plot"), width="stretch")
    sc = pd.DataFrame({"PC1": scores[:, 0], "PC2": scores[:, 1], "label": M.label, "win_pct": M.win_pct, "season": M.season})
    f = px.scatter(sc, x="PC1", y="PC2", color="win_pct", hover_name="label", color_continuous_scale="Viridis")
    f.update_xaxes(title=f"PC1 ({evals[0] / evals.sum():.0%})")
    f.update_yaxes(title=f"PC2 ({evals[1] / evals.sum():.0%})")
    b_.plotly_chart(ui.style(f, height=380, title="Team-seasons in PCA space (colour = win %)"), width="stretch")
    load = pd.DataFrame(evecs[:, :2], index=FEATS, columns=["PC1", "PC2"]).round(3)
    st.write("**Loadings** (how each feature contributes to a component):")
    st.dataframe(load.T, width="stretch")
    ui.interpret("PC1 (explaining ~68% of variance) loads on score, runs conceded, run rate, sixes and boundaries together with one sign: it measures the "
                 "scoring environment of a team's matches (high-scoring era/style), not team strength. PC2 is dominated by win % - winning is largely "
                 "independent of how high-scoring the matches were. (The overall sign of a component is arbitrary.)")
    st.divider()

    ui.topic("6. Singular Value Decomposition (SVD)",
             "Any matrix factorises as Z = U Σ Vᵀ. Singular values σ relate to PCA eigenvalues by λ = σ²/(n−1); keeping only the largest k gives the best rank-k approximation.",
             r"Z=U\Sigma V^{T},\qquad \lambda_i=\frac{\sigma_i^2}{n-1}", [la.svd, la.low_rank])
    U, S, Vt = la.svd(Z)
    st.write("σ²/(n−1) vs PCA eigenvalues: ", np.round(S ** 2 / (len(Z) - 1), 4), "vs", np.round(evals, 4))
    ks = list(range(1, len(S) + 1))
    err = [np.linalg.norm(Z - la.low_rank(U, S, Vt, k)) / np.linalg.norm(Z) for k in ks]
    f = px.line(x=ks, y=err, markers=True, labels={"x": "Rank k kept", "y": "Relative reconstruction error"})
    f.update_traces(line_color=COL["orange"])
    st.plotly_chart(ui.style(f, height=320, title="Low-rank approximation error", legend=False), width="stretch")
    ui.interpret(f"Rank 2 already reconstructs the data with {err[1]:.0%} relative error; this is the same compression PCA achieves.")
    st.divider()

    ui.topic("7. Cosine similarity",
             "Cosine of the angle between two vectors: 1 = same direction (similar style), 0 = unrelated, −1 = opposite. We use standardised features.",
             r"\cos\theta=\frac{\mathbf a\cdot\mathbf b}{\|\mathbf a\|\,\|\mathbf b\|}", [la.cosine_matrix])
    ssel = st.selectbox("Season", seasons, index=len(seasons) - 1, key="cos_s")
    idx = np.where(M.season.values == ssel)[0]
    cm = la.cosine_matrix(Z[idx])
    nm_ = M.batting_team.values[idx]
    f = px.imshow(pd.DataFrame(cm, index=nm_, columns=nm_).round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    st.plotly_chart(ui.style(f, height=520, title=f"Cosine similarity of team profiles, {ssel}"), width="stretch")
    ui.interpret("Values near 1 mean two teams played with a similar statistical profile that season (relative to all team-seasons).")

# ================================================================= CALCULUS
with tab_ca:
    d = ui.get("deliveries")
    cum = ca.over_by_over_cumulative(d)
    overs = np.arange(1, 21)
    poly = ca.fit_poly(overs, cum, 3)
    ui.topic("1. Limits",
             "A limit describes the value a function approaches. The derivative is defined as the limit of a difference quotient as h → 0.",
             r"\lim_{h\to 0}\frac{f(x_0+h)-f(x_0)}{h}", [ca.difference_quotient_table])
    x0 = st.slider("Point x₀ (over number)", 2.0, 19.0, 10.0, 0.5)
    dq = ca.difference_quotient_table(poly, x0)
    st.dataframe(dq.style.format({"h": "{:g}", "(f(x0+h)-f(x0))/h": "{:.6f}"}), hide_index=True, width="stretch")
    st.write(f"As h → 0 the quotient converges to f′({x0}) = {ca.numeric_derivative(poly, x0):.4f} runs per over (central difference).")
    st.divider()

    ui.topic("2. Derivatives",
             "The derivative is the instantaneous rate of change. Here f(over) = average cumulative runs after that over (a cubic fitted to real first-innings data), "
             "so f′ is the scoring rate at that point of the innings.",
             r"f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h},\qquad \text{for } f=ax^3+bx^2+cx+d:\; f'=3ax^2+2bx+c", [ca.fit_poly, ca.numeric_derivative])
    g = np.linspace(1, 20, 200)
    a_, b_ = st.columns(2)
    f = go.Figure()
    f.add_scatter(x=overs, y=cum, mode="markers", name="Observed average", marker_color=COL["blue"])
    f.add_scatter(x=g, y=poly(g), name="Cubic fit f(x)", line_color=COL["lime"])
    f.update_xaxes(title="Over")
    f.update_yaxes(title="Average cumulative runs")
    a_.plotly_chart(ui.style(f, height=340, title="Cumulative runs by over (1st innings)"), width="stretch")
    f = go.Figure(go.Scatter(x=g, y=poly.deriv()(g), line_color=COL["orange"]))
    f.update_xaxes(title="Over")
    f.update_yaxes(title="f′(x) = runs per over")
    b_.plotly_chart(ui.style(f, height=340, title="Derivative: instantaneous scoring rate", legend=False), width="stretch")
    ui.interpret(f"Scoring accelerates from ≈{poly.deriv()(1):.1f} runs/over early on to ≈{poly.deriv()(20):.1f} at the death; the slope of the cumulative curve is the run rate.")
    st.divider()

    # data for loss functions: powerplay runs (standardised) -> final score
    t1 = ui.clean_innings(True)
    t1 = t1[t1.innings == 1].dropna(subset=["pp_runs"])
    xr = ((t1.pp_runs - t1.pp_runs.mean()) / t1.pp_runs.std()).values
    yr = t1.runs.values.astype(float)
    ui.topic("3. Partial derivatives and gradients",
             "For a function of several variables, a **partial derivative** differentiates with respect to one variable holding the others fixed. "
             "The **gradient** stacks them and points toward steepest ascent. Loss: predict final score y from standardised powerplay runs x with ŷ = a + b·x.",
             r"L(a,b)=\frac1n\sum(y_i-a-bx_i)^2,\quad \frac{\partial L}{\partial a}=-\frac2n\sum r_i,\quad \frac{\partial L}{\partial b}=-\frac2n\sum r_ix_i",
             [ca.mse_loss, ca.mse_grad, ca.numeric_grad])
    pa, pb = st.columns(2)
    a0 = pa.slider("a (intercept)", 100.0, 200.0, 140.0, 1.0)
    b0 = pb.slider("b (slope per 1 std of powerplay runs)", -10.0, 40.0, 5.0, 0.5)
    p0 = np.array([a0, b0])
    ag, ng = ca.mse_grad(p0, xr, yr), ca.numeric_grad(lambda p: ca.mse_loss(p, xr, yr), p0)
    st.dataframe(pd.DataFrame({"Analytic gradient": ag, "Numerical gradient": ng}, index=["∂L/∂a", "∂L/∂b"]).round(4), width="stretch")
    st.write(f"Loss L(a,b) = {ca.mse_loss(p0, xr, yr):,.1f} (MSE, runs²). The two gradients agree, which verifies the derivative formulas.")
    st.divider()

    ui.topic("4. Gradient descent",
             "Repeatedly step opposite to the gradient to minimise the loss. The **learning rate** η controls the step size: too small is slow, too large diverges.",
             r"\theta_{t+1}=\theta_t-\eta\,\nabla L(\theta_t)", [ca.gradient_descent, ca.closed_form])
    c1, c2, c3 = st.columns(3)
    lr = c1.select_slider("Learning rate η", [0.001, 0.01, 0.05, 0.1, 0.3, 0.6, 1.0, 1.05], 0.1)
    steps = c2.slider("Steps", 5, 300, 80, 5)
    start_a = c3.slider("Start a", 0.0, 200.0, 0.0, 10.0)
    path, losses = ca.gradient_descent(xr, yr, lr, steps, (start_a, 0.0))
    best = ca.closed_form(xr, yr)
    c = st.columns(3)
    c[0].metric("GD result (a, b)", f"({path[-1, 0]:.2f}, {path[-1, 1]:.2f})")
    c[1].metric("Closed-form OLS (a, b)", f"({best[0]:.2f}, {best[1]:.2f})")
    c[2].metric("Final loss", f"{losses[-1]:,.1f}" if np.isfinite(losses[-1]) else "diverged")
    a_, b_ = st.columns(2)
    ag_ = np.linspace(best[0] - 60, best[0] + 60, 80)
    bg_ = np.linspace(best[1] - 25, best[1] + 25, 80)
    Lg = np.array([[ca.mse_loss((aa, bb), xr, yr) for aa in ag_] for bb in bg_])
    f = go.Figure(go.Contour(x=ag_, y=bg_, z=Lg, colorscale="Viridis", contours_showlabels=False, showscale=False))
    ok = np.isfinite(path).all(axis=1) & (np.abs(path).max(axis=1) < 1e3)
    f.add_scatter(x=path[ok, 0], y=path[ok, 1], mode="lines+markers", line_color=COL["lime"], marker=dict(size=5), name="GD path")
    f.add_scatter(x=[best[0]], y=[best[1]], mode="markers", marker=dict(symbol="star", size=14, color=COL["orange"]), name="OLS optimum")
    f.update_xaxes(title="a (intercept)", range=[ag_.min(), ag_.max()])
    f.update_yaxes(title="b (slope)", range=[bg_.min(), bg_.max()])
    a_.plotly_chart(ui.style(f, height=380, title="Loss surface contours and descent path"), width="stretch")
    f = px.line(y=losses, labels={"x": "Step", "y": "Loss (MSE)"})
    f.update_traces(line_color=COL["orange"])
    f.update_xaxes(title="Step")
    f.update_yaxes(type="log", title="Loss (MSE, log scale)")
    b_.plotly_chart(ui.style(f, height=380, title="Loss versus step", legend=False), width="stretch")
    ui.interpret("With a sensible η the path slides down the valley to the least-squares optimum. Try η ≥ 1.0 to watch it diverge - the same issue appears when training any model.")
    st.divider()

    ui.topic("5. Optimisation: maximum likelihood",
             "Optimisation finds parameters that minimise (or maximise) an objective. For a team that won w of n matches, the log-likelihood of win probability p is "
             "maximised where its derivative is zero - giving p̂ = w/n. We confirm that numerically with scipy.",
             r"\ell(p)=w\ln p+(n-w)\ln(1-p),\quad \ell'(p)=\frac wp-\frac{n-w}{1-p}=0\Rightarrow \hat p=\frac wn", [ca.neg_loglik, ca.mle_win_prob])
    m = ui.decided_matches()
    teams = sorted(set(m.team1) | set(m.team2))
    tm = st.selectbox("Team", teams, index=teams.index("Chennai Super Kings") if "Chennai Super Kings" in teams else 0)
    tmm = m[(m.team1 == tm) | (m.team2 == tm)]
    w, n = int((tmm.winner == tm).sum()), len(tmm)
    ph = ca.mle_win_prob(w, n)
    pg = np.linspace(.02, .98, 200)
    f = go.Figure(go.Scatter(x=pg, y=-ca.neg_loglik(pg, w, n), line_color=COL["lime"]))
    f.add_vline(x=ph, line_dash="dash", line_color=COL["orange"], annotation_text=f"p̂ = {ph:.3f}")
    f.update_xaxes(title="Win probability p")
    f.update_yaxes(title="Log-likelihood ℓ(p)")
    st.plotly_chart(ui.style(f, height=320, title=f"{tm}: {w} wins in {n} matches", legend=False), width="stretch")
    st.write(f"Numerical optimum p̂ = {ph:.4f}; analytic w/n = {w / n:.4f}.")
    ui.interpret("The maximum of the curve sits exactly at the observed win rate - the same principle logistic regression uses to fit its coefficients.")
