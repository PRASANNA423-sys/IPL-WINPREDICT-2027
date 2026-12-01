"""Module 9 - Classification: Win/Lose prediction from real IPL data feed."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import classification as C
from src import live_ui, ui
from src.config import COL
from src.live import FEATS, build_states
from src.model import PRE_FEATURES, get_bundle, predict_match
from src import live as lv

ui.setup("Classification", "Win/Lose prediction from real IPL data feed", ui.TAG_REAL)

# =====================================================================
# LIVE SCOREBOARD - Real-time match scores from ESPNcricinfo
# =====================================================================
live_ui.render_live_scoreboard("classification_live")

# =====================================================================
# SECTION 1: DATASET ANALYSER
# =====================================================================
with st.expander("📊 Dataset Analyser", expanded=True):
    st.markdown("### Dataset Overview & Analysis")
    st.markdown("Analysis of the training classification dataset from real Cricsheet IPL data.")

    with st.sidebar:
        st.header("Classification task")
        task_name = st.radio("Choose the problem", list(C.TASKS), help="Both are binary classification problems on real IPL data.", key="dataset_task_sid")

    # ---- Load data -------------------------------------------------------
    if task_name.startswith("Chase"):
        df = build_states().reset_index(drop=True)
        feats, y, grp, season = FEATS, "y", "match_id", "season"
        meta = ["match_id", "season", "overs_done"]
    else:
        bundle = get_bundle()
        df = bundle["feature_table"].reset_index(drop=True)
        feats, y, grp, season = PRE_FEATURES, "y", "match_id", "season"
        meta = ["match_id", "season", "team_a", "team_b"]

    tr, te = df[df[season] <= C.TRAIN_END], df[df[season] > C.TRAIN_END]
    ytr, yte = tr[y], te[y]

    st.markdown(f"- **Total rows:** {len(df):,}")
    st.markdown(f"- **Training set:** {len(ytr):,} rows (seasons ≤ {C.TRAIN_END})")
    st.markdown(f"- **Test set:** {len(yte):,} rows (seasons > {C.TRAIN_END})")

    # Class balance
    col1, col2 = st.columns(2)
    with col1:
        cb = df.y.value_counts().sort_index().rename({0: "Lose", 1: "Win"}).reset_index()
        cb.columns = ["Class", "Rows"]
        f = px.bar(cb, x="Class", y="Rows", title="Class Balance (Training)")
        st.plotly_chart(ui.style(f, height=300, title="Class Balance", legend=False), width="stretch")
    with col2:
        st.markdown(f"- **Features:** {len(feats)}")
        st.markdown(f"- **Label:** {C.TASKS[task_name]['target']}")

    # Feature details
    st.markdown("#### Feature Dictionary")
    feat_df = pd.DataFrame({"Feature": feats, "Meaning": [C.FEATURE_INFO.get(f, f) for f in feats]})
    st.dataframe(feat_df, hide_index=True, width="stretch")

    # Seasonal distribution
    st.markdown("#### Win/Lose Distribution by Season")
    seasonal_dist = df.groupby("season")["y"].value_counts().unstack().fillna(0)
    f = px.area(seasonal_dist, labels={"value": "Count", "index": "Season"}, title="Seasonal Win/Lose Distribution")
    f.update_layout(xaxis_title="Season", yaxis_title="Count")
    st.plotly_chart(ui.style(f, height=350, title="Seasonal Distribution"), width="stretch")

    # Feature correlation with label
    st.markdown("#### Feature Correlation with Win/Lose Outcome")
    corr = df[feats + ["y"]].corr()["y"].drop("y").sort_values()
    f = px.bar(x=corr.values, y=corr.index, orientation="h",
               labels={"x": "Correlation", "y": ""},
               title="Features Correlated with Outcome")
    f.update_traces(marker_color=[COL["lime"] if v > 0 else COL["orange"] for v in corr.values])
    st.plotly_chart(ui.style(f, height=350, title="Feature Correlation"), width="stretch")


# =====================================================================
# SECTION 2: REAL DATA ANALYZER (2026 MATCHES ONLY)
# =====================================================================
with st.expander("🏏 Real Data Analyzer (2026 Matches)", expanded=False):
    st.markdown("### Real 2026 IPL Match Data Analysis")
    st.markdown("Analysis of real 2026 IPL match data (2027 seasons excluded as requested).")

    from src.data_loader import load
    df_all = load("matches")
    df_2026 = df_all[df_all["season"].astype(str).str.strip() == "2026"].copy()

    if not df_2026.empty:
        st.markdown(f"**2026 Season Matches:** {len(df_2026):,}")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Teams & Results")
            teams = sorted(set(df_2026.team1.unique()) | set(df_2026.team2.unique()))
            st.markdown(f"- **Teams participated:** {len(teams)}")
            dec = df_2026[df_2026.winner.notna()]
            st.markdown(f"- **Matches with winner:** {len(dec):,}")

        with col2:
            st.markdown("#### Venue Analysis")
            venue_counts = df_2026.venue.value_counts().head(10)
            st.markdown("- **Top venues:**")
            for v, c in venue_counts.items():
                st.markdown(f"  • {v}: {c} matches")

        st.markdown("#### 2026 Match Outcomes")
        result_types = df_2026.result_type.value_counts()
        f = px.pie(values=result_types.values, names=result_types.index, hole=0.5,
                   title="2026 Match Result Distribution")
        st.plotly_chart(ui.style(f, height=350, title="2026 Results"), width="stretch")

        st.markdown("#### Sample 2026 Matches")
        sample = df_2026[['match_id', 'date', 'team1', 'team2', 'winner', 'venue']].head(10)
        st.dataframe(sample, hide_index=True, width="stretch")
    else:
        season_min = pd.to_numeric(df_all["season"], errors="coerce").min()
        season_max = pd.to_numeric(df_all["season"], errors="coerce").max()
        st.info(f"No 2026 match rows available in the Cricsheet processed data. Available range: {int(season_min)}–{int(season_max)}.")

    st.markdown("#### External Cricket Player Statistics CSV")
    from src.data_loader import load_external_player_stats_2026
    external_2026 = load_external_player_stats_2026()
    if external_2026.empty:
        st.info("The external CSV is copied into the project and loads from project-relative data. It contains no Year = 2026 rows; available coverage is 2008–2025, so no 2026 records are fabricated.")
    else:
        st.success(f"Loaded {len(external_2026):,} external rows for 2026.")
        st.dataframe(external_2026.head(50), hide_index=True, width="stretch")

    st.markdown("---")
    st.markdown("*Real Data Analyzer: Shows real IPL match data from 2026 season only. "
                "Excludes 2027 seasons as requested. All data sourced from Cricsheet under ODC-By license.*")


# =====================================================================
# SECTION 3: CORE MODEL - SELECT TEAMS & PREDICT WINNER
# =====================================================================
st.markdown("### 🎯 Core Model: Select Teams & Predict Winner")

# Load model data
@st.cache_resource(show_spinner="Training and cross-validating six classifiers...")
def load_models(task_name):
    if task_name.startswith("Chase"):
        from src.live import FEATS, build_states
        df_data = build_states().reset_index(drop=True)
        y = df_data["y"]
        task_features = FEATS
    else:
        bundle = get_bundle()
        df_data = bundle["feature_table"].reset_index(drop=True)
        y = df_data["y"]
        task_features = ["elo_diff", "winpct_diff", "form5_diff", "h2h_diff", "venue_diff"]

    tr, te = df_data[df_data["season"] <= C.TRAIN_END], df_data[df_data["season"] > C.TRAIN_END]
    ytr, yte = y[df_data["season"] <= C.TRAIN_END], y[df_data["season"] > C.TRAIN_END]

    t = C.load_task(task_name)
    out = C.run_all(task_name)
    return out, t, df_data, task_features

out, t, df_data, feats = load_models(task_name)
BASELINE, RES, MODELS = out["baseline"], out["results"], out["models"]
# Use 'roc_auc' if available, otherwise fall back to 'accuracy'
def get_roc_auc(k):
    try:
        return RES[k]["roc_auc"]
    except (KeyError, TypeError):
        return RES[k].get("accuracy", 0) if hasattr(RES[k], "get") else 0
best = max(RES, key=get_roc_auc)

# Get unique teams - use available team columns
team1_col = next((c for c in df_data.columns if c.lower() in ('team1', 'team_a', 'batting_team')), None)
team2_col = next((c for c in df_data.columns if c.lower() in ('team2', 'team_b', 'opponent_team')), None)

if team1_col and team2_col:
    all_teams = sorted(set(df_data[team1_col].unique()) | set(df_data[team2_col].unique()))
else:
    # Fallback: use unique values from any column containing 'team'
    team_cols = [c for c in df_data.columns if 'team' in c.lower()]
    if team_cols:
        all_teams = sorted(set(df_data[team_cols[0]].unique()))
    else:
        all_teams = sorted(df_data.select_dtypes(include=['object']).unique().flatten()[:20])

with st.sidebar:
    st.header("Prediction Settings")
    task_name = st.radio("Choose the problem", list(C.TASKS),
                         help="Chase outcome = in-match state prediction; Pre-match = before toss.",
                         key="pred_task")
    st.caption(f"Task: **{task_name}** - {C.TASKS[task_name]['target']}")

col1, col2, col3 = st.columns(3)
with col1:
    team_a = st.selectbox("Team A (alphabetical first)", all_teams, index=0, key="team_a_sel")
with col2:
    team_b = st.selectbox("Team B", [t for t in all_teams if t != team_a], index=1, key="team_b_sel")
with col3:
    venue = st.selectbox("Venue (Optional)", ["-- Select Venue --"] + 
                         sorted(df_data.venue.unique()) if 'venue' in df_data.columns else ["-- Select Venue --"])

st.divider()
if task_name.startswith("Pre-match"):
    st.markdown("#### Toss Settings")
    col4, col5 = st.columns(2)
    with col4:
        toss_winner = st.selectbox("Toss Winner", [team_a, team_b], key="toss_winner_sel")
    with col5:
        toss_decision = st.radio("Toss Decision", ["bat", "field"], horizontal=True, key="toss_decision_sel")

    st.divider()
    if st.button("Predict Winner", type="primary"):
        if team_a == team_b:
            st.error("Choose two different teams.")
        else:
            bundle = get_bundle()
            result = predict_match(
                bundle,
                team_a,
                team_b,
                venue if venue != "-- Select Venue --" else None,
                toss_winner,
                toss_decision,
            )
            winner = result["winner"]
            st.markdown("### 🏆 Prediction Result")
            c1, c2, c3 = st.columns(3)
            c1.metric(f"{team_a} Win Probability", f"{result['p_team1']:.1%}")
            c2.metric(f"{team_b} Win Probability", f"{result['p_team2']:.1%}")
            c3.metric("Predicted Winner", winner)
            st.caption(f"Variant: {result['variant']} | Trained on seasons ≤ 2024 | Test after 2024")

            contrib = result["contributions"]
            key_factors = pd.DataFrame(
                {"Feature": list(contrib), "Log-odds contribution": list(contrib.values())}
            ).sort_values("Log-odds contribution", key=abs, ascending=False)
            st.dataframe(key_factors, hide_index=True, width="stretch")
else:
    st.markdown("#### Live Chase State")
    c1, c2, c3, c4 = st.columns(4)
    target = c1.number_input("Target", min_value=1, max_value=300, value=181)
    runs = c2.number_input("Runs scored", min_value=0, max_value=299, value=100)
    wickets = c3.number_input("Wickets lost", min_value=0, max_value=9, value=3)
    balls_bowled = c4.number_input("Balls bowled", min_value=0, max_value=119, value=100)

    if st.button("Predict Chase Outcome", type="primary"):
        try:
            live_bundle = lv.get_live()
            p_live = lv.predict_live(live_bundle, int(target), int(runs), int(wickets), int(balls_bowled))
            st.markdown("### 🏆 Chase Prediction")
            st.metric("Chasing team wins", f"{p_live:.1%}")
            st.metric("Defending team wins", f"{1-p_live:.1%}")
        except Exception as exc:
            st.error(f"Invalid chase state: {exc}")

# =====================================================================
# PREDICTION HISTORY / COMPARISON
# =====================================================================
with st.expander("📈 Prediction History & Comparison", expanded=False):
    st.markdown("### Model Comparison & Results")
    rows = [dict(Model=k, **{"Test accuracy": r.get("accuracy", 0) if hasattr(r, "get") else (r["accuracy"] if isinstance(r, dict) else 0), "ROC-AUC": r.get("roc_auc", 0) if hasattr(r, "get") else (r["roc_auc"] if isinstance(r, dict) else 0)})
            for k, r in RES.items()]
    tbl = pd.DataFrame(rows)
    st.dataframe(tbl.round(3), hide_index=True, width="stretch")

    st.markdown("#### Best Model")
    rb = RES[best]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Model", best.split(" (")[0])
    c2.metric("Test Accuracy", f"{rb['accuracy']:.1%}")
    c3.metric("ROC-AUC", f"{rb['roc_auc']:.3f}")
    c4.metric("Baseline", f"{BASELINE['accuracy']:.1%}")

    st.caption(f"*Baseline always predicts the more frequent outcome from real IPL data*")

st.divider()

# Footer info
st.caption("""
**Classification Workflow:**
1. **Dataset Analyser** - Explores the training classification dataset from real Cricsheet IPL data
2. **Real Data Analyzer** - Shows real 2026 IPL match data (excludes 2027 as requested)
3. **Core Model** - Binary classification: Team A wins (1) vs Team B wins (0)
4. **Features** - Auto-calculated: Head-to-Head, Recent Form, Venue Win Rate, Chasing Bias
5. **Toggles** - Toggle toss winner/decision to see real-time prediction changes

**Important**: Pre-match IPL results are close to 50/50. Accuracies near 100% usually indicate data leakage.
This project uses chronological train/test split (train ≤ 2024, test > 2024) for honest evaluation.
""")