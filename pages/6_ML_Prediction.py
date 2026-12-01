"""Module 6 - Genuine machine-learning match predictor (leakage-controlled)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from statsmodels.stats.proportion import proportion_confint

from src import live as lv
from src import live_ui
from src import model as mdl
from src import players as P
from src import ui
from src.config import COL, TEAM_ABBR

ui.setup("ML Match Predictor", "Logistic Regression and Random Forest trained on pre-match information only", ui.TAG_EDU)


@st.cache_resource(show_spinner="Loading model bundle (trains once if missing)...")
def bundle():
    return mdl.get_bundle()


B = bundle()
m = ui.get("matches")
st.info("Predictions are **probabilities from a statistical model, not guarantees**. IPL matches are very close to coin flips; "
        "see the Evaluation tab for how little (or much) the model beats chance on unseen seasons.")

@st.cache_resource(show_spinner="Loading live model...")
def live_bundle():
    return lv.get_live()


@st.cache_data(show_spinner=False)
def xi_tables():
    pm = P.build_player_match()
    prof = P.season_profiles(pm)
    return prof, P.classify_roles(pm, ui.get("deliveries"))


tab_p, tab_l, tab_e, tab_i, tab_m = st.tabs(["Predict a match (pre-match)", "Live win probability", "Evaluation", "Interpretation", "Method & leakage controls"])

# ------------------------------------------------------------------ PREDICT
with tab_p:
    last = int(m.season.max())
    active = sorted(set(m[m.season == last].team1) | set(m[m.season == last].team2))
    recent_v = list(m[m.season >= last - 2].venue.value_counts().index)
    other_v = [v for v in sorted(m.venue.dropna().unique()) if v not in recent_v]
    c1, c2, c3 = st.columns(3)
    t1 = c1.selectbox("Team 1", active, index=0)
    t2 = c2.selectbox("Team 2", active, index=1)
    venue = c3.selectbox("Venue", recent_v + other_v)
    toss_known = st.checkbox("The toss has already happened (use the post-toss model)")
    tw = td = None
    if toss_known:
        d1, d2 = st.columns(2)
        tw = d1.selectbox("Toss winner", [t1, t2])
        td = d2.radio("Toss decision", ["bat", "field"], horizontal=True)
    use_xi = st.checkbox("Also use playing-XI strength (projected XIs from the Players & Squads page)", disabled=not toss_known)
    go_btn = st.button("Predict winner", type="primary")
    st.caption(f"Model state: all {len(B['feature_table'])} decided matches up to {B['data_through']}. "
               f"Deployed model: logistic regression refit on all data (honest test metrics are on the Evaluation tab).")
    if go_btn:
        if t1 == t2:
            st.error("Choose two different teams.")
        else:
            xi1 = xi2 = None
            if toss_known and use_xi:
                prof_, roles_ = xi_tables()
                xi1, xi2 = (P.projected_xi(prof_, roles_, int(prof_.season.max()), t) for t in (t1, t2))
            r = mdl.predict_match(B, t1, t2, venue, tw, td, xi1, xi2)
            ctx = mdl.team_context(B, t1, t2, venue)
            st.subheader(f"Predicted winner: {r['winner']}")
            c = st.columns(3)
            c[0].metric(f"{TEAM_ABBR.get(t1, t1)} win probability", f"{r['p_team1']:.1%}")
            c[1].metric(f"{TEAM_ABBR.get(t2, t2)} win probability", f"{r['p_team2']:.1%}")
            c[2].metric("Model used", {"pre": "Pre-toss", "post": "Post-toss", "xi": "Post-toss + playing XI"}[r["variant"]])
            f = go.Figure(go.Bar(x=[r["p_team1"], r["p_team2"]], y=[t1, t2], orientation="h", marker_color=[COL["lime"], COL["blue"]],
                                 text=[f"{r['p_team1']:.1%}", f"{r['p_team2']:.1%}"], textposition="inside"))
            f.update_xaxes(range=[0, 1], title="Win probability")
            st.plotly_chart(ui.style(f, height=220, legend=False), width="stretch")
            st.caption("Why ~50/50? Across 2025-26 the pre-match model's accuracy was close to a coin flip (see Evaluation). "
                       "Use the **Live win probability** tab for accurate in-match probabilities.")
            if abs(r["p_team1"] - .5) < .05:
                st.warning("This is essentially a toss-up: the model sees no meaningful edge for either side.")
            st.markdown("#### Why? Contribution of each feature (log-odds toward Team 1)")
            lab = mdl.FEATURE_LABELS
            cb = pd.DataFrame({"Feature": [lab[k] for k in r["contributions"]], "Contribution": list(r["contributions"].values()),
                               "Value": [r["features"][k] for k in r["contributions"]]})
            f = px.bar(cb, x="Contribution", y="Feature", orientation="h", hover_data={"Value": ":.3f"})
            f.update_traces(marker_color=[COL["lime"] if v > 0 else COL["orange"] for v in cb.Contribution])
            f.update_xaxes(title=f"Pushes toward {t2}  <-  log-odds  ->  pushes toward {t1}")
            st.plotly_chart(ui.style(f, height=330, legend=False), width="stretch")
            top = cb.reindex(cb.Contribution.abs().sort_values(ascending=False).index).iloc[0]
            st.write(f"The largest single factor is **{top.Feature.lower()}**, pushing {'toward ' + t1 if top.Contribution > 0 else 'toward ' + t2}. "
                     "Individual contributions are small because the model is heavily regularised - the evidence in these features is weak.")
            st.markdown("#### Relevant historical statistics (up to the latest match in the data)")
            rec = lambda w_n: f"{w_n[0]}/{w_n[1]} ({w_n[0] / w_n[1]:.0%})" if w_n[1] else "no matches"
            hist = pd.DataFrame({
                "Statistic": ["Elo rating (pre-match)", "Overall record", "Last 5 matches", f"At {venue}", "Record batting first", "Record chasing"],
                t1: [f"{ctx['elo'][t1]:.0f}", rec(ctx["overall"][t1]), f"{ctx['last5'][t1][0]}/{ctx['last5'][t1][1]} wins", rec(ctx["venue"][t1]), rec(ctx["bat_first"][t1]), rec(ctx["chasing"][t1])],
                t2: [f"{ctx['elo'][t2]:.0f}", rec(ctx["overall"][t2]), f"{ctx['last5'][t2][0]}/{ctx['last5'][t2][1]} wins", rec(ctx["venue"][t2]), rec(ctx["bat_first"][t2]), rec(ctx["chasing"][t2])]})
            st.dataframe(hist, hide_index=True, width="stretch")
            h = ctx["h2h"]
            st.write(f"**Head-to-head:** {t1} {h[t1]} - {h[t2]} {t2} in decided IPL matches.")

# ------------------------------------------------------------------ LIVE
with tab_l:
    LB = live_bundle()
    live_ui.render_live_scoreboard("ml_live")

# ------------------------------------------------------------------ EVALUATION
with tab_e:
    variant = st.radio("Model variant", ["pre", "post", "xi"], format_func=lambda v: {"pre": "Pre-toss", "post": "Post-toss (+ toss)", "xi": "Post-toss + playing-XI strength"}[v], horizontal=True)
    res = B["results"][variant]
    st.write(f"**Chronological split:** trained on {B['trained_on']} ({B['n_train']} matches, doubled by mirroring), "
             f"tested on {B['tested_on']} ({B['n_test']} matches, never seen in training or tuning).")
    rows = []
    for k, r in res.items():
        rows.append({"Model": k, "Accuracy": r["accuracy"], "Precision": r["precision"], "Recall": r["recall"], "F1": r["f1"],
                     "ROC-AUC": r["roc_auc"], "Brier": r["brier"], "Log loss": r["log_loss"]})
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    lr = res["Logistic Regression"]
    lo, hi = proportion_confint(round(lr["accuracy"] * lr["n"]), lr["n"], method="wilson")
    st.caption(f"With only {lr['n']} test matches, accuracy is very noisy: the 95% CI for the logistic regression accuracy is [{lo:.0%}, {hi:.0%}]. "
               "Brier score 0.25 and log loss 0.693 are what a model that always says 50% would get - lower is better. "
               "Baseline rows: 'Elo only' uses only the Elo formula; 'coin flip' is the theoretical 50% reference (Precision/Recall/F1 not defined).")
    beats = lr["log_loss"] < np.log(2)
    ui.interpret("The logistic regression " + ("has a lower log loss than a coin flip on the test seasons, so it extracts a little signal." if beats else
                 "does **not** beat the 50% coin-flip reference on log loss on these test seasons. That is an honest result: pre-match team strength carries little information in a "
                 "league this balanced, and the models are tested on only a few seasons.") + " Compare models on log loss/Brier (probability quality), not only on accuracy.")
    model_sel = st.selectbox("Model for detailed plots", [k for k in res if not k.startswith("Baseline: coin")])
    a, b = st.columns(2)
    cm = np.array(res[model_sel]["confusion"])
    f = px.imshow(cm, text_auto=True, x=["Predicted: Team B", "Predicted: Team A"], y=["Actual: Team B", "Actual: Team A"], color_continuous_scale="Viridis")
    a.plotly_chart(ui.style(f, height=360, title=f"Confusion matrix - {model_sel}"), width="stretch")
    f = go.Figure()
    for k, r in res.items():
        if k.startswith("Baseline: coin"):
            continue
        f.add_scatter(x=r["fpr"], y=r["tpr"], name=f"{k} (AUC {r['roc_auc']:.2f})", mode="lines")
    f.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=COL["muted"]), name="Chance")
    f.update_xaxes(title="False positive rate")
    f.update_yaxes(title="True positive rate")
    b.plotly_chart(ui.style(f, height=360, title="ROC curves (test set)"), width="stretch")
    st.caption("Team A = alphabetically first team of the pair; 'positive' = Team A wins. Because team order is arbitrary, this is a symmetric problem.")
    st.markdown("#### Probability calibration (reliability diagram)")
    cal = B["calib"][variant]
    f = go.Figure()
    for k, c in cal.items():
        f.add_scatter(x=c["mean_pred"], y=c["frac_pos"], mode="lines+markers", name=k)
    f.add_scatter(x=[0.3, 0.7], y=[0.3, 0.7], mode="lines", line=dict(dash="dash", color=COL["muted"]), name="Perfect calibration")
    f.update_xaxes(title="Mean predicted probability (5 quantile bins)")
    f.update_yaxes(title="Observed fraction Team A won")
    st.plotly_chart(ui.style(f, height=380, title="Reliability diagram (test set)"), width="stretch")
    st.caption("With ~144 test matches each bin holds ~29 games, so points scatter widely by chance. The Platt-calibrated random forest is fitted on the newest "
               "training seasons (never the test seasons).")
    st.markdown("#### Test-set predictions")
    tp = B["test_preds"][variant].copy()
    tp["date"] = tp["date"].dt.date
    pc = f"p_{model_sel}"
    tp["P(Team A wins)"] = tp[pc].round(3)
    tp["Correct"] = ((tp[pc] >= .5).astype(int) == tp.y)
    st.dataframe(tp[["date", "team_a", "team_b", "venue", "winner", "P(Team A wins)", "Correct"]], hide_index=True, width="stretch")
    st.markdown("#### Retrain")
    if st.button("Retrain all models from the processed data"):
        with st.spinner("Training..."):
            mdl.train_all(save=True)
        st.cache_resource.clear()
        st.success("Models retrained and saved to models/saved/. Reloading.")
        st.rerun()

# ------------------------------------------------------------------ INTERPRETATION
with tab_i:
    variant = st.radio("Variant", ["pre", "post", "xi"], horizontal=True, key="iv", format_func=lambda v: {"pre": "Pre-toss", "post": "Post-toss", "xi": "Post-toss + XI"}[v])
    imp = B["importance"][variant]
    lab = mdl.FEATURE_LABELS
    a, b = st.columns(2)
    co = pd.Series(imp["lr_coef"])
    f = px.bar(x=co.values, y=[lab[k] for k in co.index], orientation="h", labels={"x": "Standardised coefficient (log-odds per 1 std)", "y": ""})
    f.update_traces(marker_color=[COL["lime"] if v > 0 else COL["orange"] for v in co.values])
    a.plotly_chart(ui.style(f, height=360, title="Logistic regression coefficients", legend=False), width="stretch")
    pm, ps = pd.Series(imp["perm_mean"]), pd.Series(imp["perm_std"])
    f = go.Figure(go.Bar(x=pm.values, y=[lab[k] for k in pm.index], orientation="h", error_x=dict(type="data", array=ps.values), marker_color=COL["blue"]))
    f.update_xaxes(title="Increase in test log loss when the feature is shuffled")
    b.plotly_chart(ui.style(f, height=360, title="Permutation importance (test set)", legend=False), width="stretch")
    rf = pd.Series(imp["rf_importance"]).sort_values()
    f = px.bar(x=rf.values, y=[lab[k] for k in rf.index], orientation="h", labels={"x": "Gini importance", "y": ""})
    f.update_traces(marker_color=COL["purple"])
    st.plotly_chart(ui.style(f, height=330, title="Random forest feature importance", legend=False), width="stretch")
    cvr = B["cv"][variant]
    st.write(f"**Regularisation chosen by expanding-window chronological CV** (mean log loss, lower is better): "
             + ", ".join(f"C={k}: {v:.4f}" for k, v in cvr["log_loss_by_C"].items()) + f"  -> best C = {cvr['best_C']}.")
    ui.interpret("Permutation importance near zero (with error bars crossing zero) means shuffling a feature does not hurt predictions: the feature adds little. "
                 "Coefficients of correlated features (Elo, win %, venue form) can offset each other, so do not read single signs as cause and effect.")

# ------------------------------------------------------------------ METHOD
with tab_m:
    st.markdown(f"""
**Target.** Team A (alphabetically first of the two teams) wins = 1. Matches without a winner (no result) are dropped. A tied match decided by Super Over/eliminator
counts for the Super Over winner. Rain-affected D/L matches are kept with their official winner.

**Leakage controls**
- Every feature is computed from matches played on *earlier dates only*; same-day matches are all featurised before any of them updates the history.
- The target match's score, margin, result and ball-by-ball data are never inputs.
- Toss winner/decision are used **only** in the post-toss model, which is reported separately from the pre-toss model.
- The split is chronological (train ≤ {mdl.TRAIN_END_SEASON}, test after); hyper-parameter C is chosen with expanding-window validation inside the training seasons.
- No-result matches do not update the history.

**Features** (all antisymmetric in Team A/B): Elo difference (K=24, 25% shrink to 1500 between seasons), overall win % difference (smoothed), last-5 form difference,
head-to-head rate, venue win-rate difference, and (post-toss) toss winner, who bats first, and each side's batting-first/chasing record in its assigned role.

**Symmetry.** Training data is mirrored (swap teams -> negate every feature, flip label) and the logistic regression has no intercept, so the prediction does not depend on which
team is listed first.

**Models.** Logistic Regression (standardised features, L2, no intercept) and Random Forest (300 trees, depth 4, min leaf 25), plus a Random Forest with Platt (sigmoid) calibration.

**Limitations.** Only ~{B['n_test']} test matches, so every metric has wide uncertainty. The model ignores squads, injuries, players, pitch conditions and weather;
franchises change a lot between seasons and auctions. Treat output as an educational probability estimate.
""")
