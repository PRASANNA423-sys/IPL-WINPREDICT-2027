"""Module 7 - Player role classification, next-season classifier and 2026 projected squads/XI."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import live_ui
from src import players as P
from src import ui
from src.config import COL, TEAM_ABBR

ui.setup("Players, Roles & 2026 Squads", "Player classification and data-derived squad / playing-XI projections", ui.TAG_EDU)

# Remove live feed banner - no live data dependency
# live_ui.render_stack_live_banner(7, "Live Match Win % & Day-by-Day Feed", "p7")


@st.cache_data(show_spinner="Building player tables...")
def tables():
    pm = P.build_player_match()
    prof = P.season_profiles(pm)
    roles = P.classify_roles(pm, ui.get("deliveries"))
    return pm, prof, roles


@st.cache_resource(show_spinner="Training next-season classifier...")
def nxt(_prof):
    return P.next_season_classifier(_prof)


pm, prof, roles = tables()
last = int(prof.season.max())
# Project for 2026 (one season after the last data season, which is 2025)
projection_year = last + 1  # 2026

tab_r, tab_c, tab_s = st.tabs(["Role classification", "Next-season classifier (ML)", f"{projection_year} squads & playing XI"])

# ------------------------------------------------------------ roles
with tab_r:
    st.markdown(f"""
Every player with at least 5 matches since 2023 is **classified into a role** from their own statistics (rule-based, so it can be explained):

| Role | Rule |
|---|---|
| All-rounder | bowls ≥ 9 balls/match **and** faces ≥ 8 balls/match, average batting position ≤ 7.5 |
| Powerplay / Death / Middle-overs bowler | bowls ≥ 9 balls/match; phase with ≥ 40% of their balls (else middle overs) |
| Opener / Middle-order batter / Finisher | average batting position ≤ 2.5 / ≤ 5.5 / otherwise |
""")
    c1, c2 = st.columns(2)
    rsel = c1.multiselect("Role", sorted(roles.role.unique()), default=[])
    q = c2.text_input("Search player")
    v = roles[roles.role.isin(rsel)] if rsel else roles
    if q:
        v = v[v.player.str.contains(q, case=False)]
    show = v[["player", "role", "matches", "avg_bat_pos", "bat_pm", "bowl_pm", "sr", "econ", "death_share"]].round(2).sort_values("matches", ascending=False)
    st.dataframe(show.rename(columns={"avg_bat_pos": "avg bat position", "bat_pm": "balls faced/match", "bowl_pm": "balls bowled/match", "sr": "strike rate", "econ": "economy", "death_share": "death-over share"}),
                 hide_index=True, width="stretch")
    f = px.scatter(roles, x="bat_pm", y="bowl_pm", color="role", hover_name="player", labels={"bat_pm": "Balls faced per match", "bowl_pm": "Balls bowled per match", "role": "Role"})
    st.plotly_chart(ui.style(f, height=440, title="Player roles: batting vs bowling workload"), width="stretch")
    cnt = roles.role.value_counts().reset_index()
    cnt.columns = ["Role", "Players"]
    f = px.bar(cnt, x="Role", y="Players")
    f.update_traces(marker_color=COL["lime"])
    st.plotly_chart(ui.style(f, height=300, title="Players per role", legend=False), width="stretch")

# ------------------------------------------------------------ ML classifier
with tab_c:
    st.markdown("**Task:** classify whether a player's *next-season* impact per match will be **above the league median** (impact = runs + 25 × wickets). "
                "Features come from the current season; split is chronological (train on targets ≤ 2024, test on 2025-26).")
    res, info, models, feats, data = nxt(prof)
    st.dataframe(pd.DataFrame(res).T.rename_axis("Model").reset_index().round(3), hide_index=True, width="stretch")
    st.caption(f"Train: {info['n_train']} player-seasons; test: {info['n_test']} (seasons {info['test_seasons']}). Baseline 'persistence' = assume a player stays above/below the median as this season.")
    ui.interpret("The classifier is clearly better than guessing (50%), but it does not beat the simple persistence baseline: form from one season to the next is the main signal, "
                  "and T20 performance is noisy. Treat the probabilities as indicative only.")
    c26 = prof[prof.season == last].groupby("player").agg(matches=("matches", "sum"), runs=("runs", "sum"), wkts=("wkts", "sum"), impact=("impact", "sum")).reset_index()
    c26 = c26[c26.matches >= 5].copy()
    c26["impact_pm"], c26["runs_pm"], c26["wkts_pm"] = c26.impact / c26.matches, c26.runs / c26.matches, c26.wkts / c26.matches
    pv = prof[prof.season == last - 1].groupby("player").impact_pm.mean().rename("prev_impact_pm")
    c26 = c26.merge(pv, on="player", how="left")
    c26["prev_impact_pm"] = c26.prev_impact_pm.fillna(c26.impact_pm)
    mdl = models["Logistic Regression"]
    c26["P(high performer next season)"] = mdl.predict_proba(c26[feats])[:, 1]
    tm = prof[prof.season == last].sort_values("matches", ascending=False).drop_duplicates("player").set_index("player").team
    c26["team"] = c26.player.map(tm)
    top = c26.sort_values("P(high performer next season)", ascending=False)
    st.markdown(f"#### Predicted high performers for {projection_year} (from {last} form, logistic regression)")
    st.dataframe(top[["player", "team", "matches", "impact_pm", "P(high performer next season)"]].round(3).head(25), hide_index=True, width="stretch")
    pick = st.selectbox("Classify a player", list(top.player))
    pp = float(top[top.player == pick]["P(high performer next season)"].iloc[0])
    st.metric(f"{pick}: probability of being a high performer in {projection_year}", f"{pp:.1%}", "classified: HIGH" if pp >= .5 else "classified: NOT HIGH")

# ------------------------------------------------------------ squads
with tab_s:
    st.warning(f"**Important:** the dataset ends with the {last} season, so official {projection_year} squads (auction, trades, releases) are **not** in the data. "
               f"Below, each team's squad is every player who appeared for it in {last}, ranked by performance. Upload an official squad CSV to replace it "
               f"(columns: `team,player`, names as in Cricsheet, e.g. `V Kohli`).")
    up = st.file_uploader("Optional: official squad CSV", type="csv")
    sq_override = None
    if up is not None:
        try:
            sq_override = pd.read_csv(up)
            assert {"team", "player"} <= set(sq_override.columns)
        except Exception:
            st.error("CSV must have columns: team,player")
            sq_override = None
    teams = sorted(prof[prof.season == last].team.unique())
    # --- all-team summary: squad strength change
    rows = []
    for t in teams:
        a, b = P.team_rating(prof, last, t), P.team_rating(prof, last - 1, t)
        rows.append(dict(team=t, **{f"XI rating {last - 1}": b, f"XI rating {projection_year}": a}, change_pct=(a - b) / b * 100 if b and b == b else np.nan))
    summ = pd.DataFrame(rows).sort_values("change_pct", ascending=False)
    f = px.bar(summ, x="change_pct", y="team", orientation="h", labels={"change_pct": f"% change in XI rating, {last - 1} -> {projection_year}", "team": ""})
    f.update_traces(marker_color=[COL["lime"] if v > 0 else COL["orange"] for v in summ.change_pct])
    st.plotly_chart(ui.style(f, height=360, title="Team XI strength: percentage increase / decrease", legend=False), width="stretch")
    st.caption("XI rating = sum of impact per match (runs + 25 × wickets) of a team's 11 best performers that season (≥ 3 matches).")
    st.divider()
    team = st.selectbox("Team", teams)
    if sq_override is not None and (sq_override.team == team).any():
        names = list(sq_override[sq_override.team == team].player)
        sq = P.squad_table(prof.assign(team=np.where(prof.player.isin(names), team, prof.team)), roles, last, team)
        sq = sq[sq.player.isin(names)]
        missing = [n for n in names if n not in set(sq.player)]
        if missing:
            st.info("No IPL data for: " + ", ".join(missing) + " (new / unmatched names - not rated).")
    else:
        sq = P.squad_table(prof, roles, last, team)
    sq = sq.copy()
    sq.loc[sq.prev_matches.fillna(0) < 5, "change_pct"] = np.nan        # too few matches for a meaningful % change
    xi = P.pick_xi(sq)
    st.markdown(f"#### Projected playing XI - {team}")
    show = xi[["player", "role", "matches", "runs", "wkts", "impact_pm", "change_pct"]].copy()
    show["trend"] = np.where(show.change_pct > 5, "▲ up", np.where(show.change_pct < -5, "▼ down", np.where(show.change_pct.isna(), "n/a", "● steady")))
    st.dataframe(show.round(1).rename(columns={"matches": f"{last} matches", "impact_pm": f"impact/match {last}", "change_pct": f"% change vs {last - 1}"}), hide_index=True, width="stretch")
    st.caption("% change compares impact per match with the previous season and is shown only when the player had ≥ 5 matches the season before. "
               "XI rule: 2 openers, 2 middle-order, 1 finisher, 2 all-rounders, 4 bowlers (best by blended rating), gaps filled by the next best.")
    cp = sq.dropna(subset=["change_pct"]).sort_values("change_pct")
    if len(cp):
        f = px.bar(cp, x="change_pct", y="player", orientation="h", labels={"change_pct": f"% change in impact per match vs {last - 1}", "player": ""})
        f.update_traces(marker_color=[COL["lime"] if v > 0 else COL["orange"] for v in cp.change_pct])
        st.plotly_chart(ui.style(f, height=max(300, 24 * len(cp)), title=f"{team}: player performance change", legend=False), width="stretch")
    st.markdown("#### Full squad")
    st.dataframe(sq[["player", "role", "matches", "impact_pm", "prev_impact_pm", "change_pct", "rating"]].round(1), hide_index=True, width="stretch")
    st.download_button("Download this squad (CSV)", sq.to_csv(index=False).encode(), file_name=f"squad_{TEAM_ABBR.get(team, team)}_{projection_year}_projection.csv")
    st.session_state["xi_" + team] = list(xi.player)