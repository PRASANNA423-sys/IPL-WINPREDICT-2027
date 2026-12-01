"""Module 8 - browse the real data inside the app."""
import pandas as pd
import streamlit as st

from src import live_ui, ui

ui.setup("Data Explorer", "Browse, filter and download the real IPL data used by every module", ui.TAG_EDU)
st.markdown("Source: [Cricsheet](https://cricsheet.org/) IPL ball-by-ball data (ODC-By licence). Tables below are the **cleaned** versions in `data/processed/`.")

m = ui.get("matches")
with st.sidebar:
    st.header("Filters")
    s0, s1 = st.slider("Seasons", int(m.season.min()), int(m.season.max()), (int(m.season.min()), int(m.season.max())))
    teams = st.multiselect("Team", sorted(set(m.team1) | set(m.team2)))
    q = st.text_input("Text search (venue / player)")

fm = m[m.season.between(s0, s1)]
if teams:
    fm = fm[fm.team1.isin(teams) | fm.team2.isin(teams)]
if q:
    fm = fm[fm.venue.fillna("").str.contains(q, case=False) | fm.player_of_match.fillna("").str.contains(q, case=False)]
ids = set(fm.match_id)

t1, t2, t3, t4, t5 = st.tabs(["Matches", "Team innings", "Player match stats", "Scorecard (ball-by-ball)", "Data dictionary"])


def show(df, name):
    st.caption(f"{len(df):,} rows")
    st.dataframe(df, hide_index=True, width="stretch", height=480)
    st.download_button(f"Download {name}.csv", df.to_csv(index=False).encode(), file_name=f"{name}.csv")


with t1:
    mm = fm.copy()
    mm["date"] = mm["date"].dt.date
    show(mm[["match_id", "date", "season", "team1", "team2", "venue", "toss_winner", "toss_decision", "winner", "result_type", "margin", "score1", "score2", "player_of_match"]], "matches")
with t2:
    inn = ui.get("innings")
    ii = inn[inn.match_id.isin(ids)]
    if teams:
        ii = ii[ii.batting_team.isin(teams)]
    show(ii[["match_id", "season", "innings", "batting_team", "bowling_team", "venue", "runs", "wickets", "overs", "run_rate", "fours", "sixes", "pp_runs", "dot_pct"]].round(2), "innings")
with t3:
    from src.players import build_player_match
    pm = st.cache_data(build_player_match)()
    pp = pm[pm.match_id.isin(ids)]
    if teams:
        pp = pp[pp.team.isin(teams)]
    if q:
        pp = pp[pp.player.str.contains(q, case=False)] if pp.player.str.contains(q, case=False).any() else pp
    show(pp[["match_id", "season", "team", "player", "runs", "balls_faced", "sixes", "wkts", "balls_bowled", "runs_conceded", "impact"]], "player_match_stats")
with t4:
    opts = fm.sort_values("date", ascending=False)
    lab = {r.match_id: f"{r.date.date()} - {r.team1} vs {r.team2} ({r.venue})" for r in opts.head(400).itertuples()}
    if lab:
        mid = st.selectbox("Match", list(lab), format_func=lab.get)
        d = ui.get("deliveries")
        dd = d[d.match_id == mid][["innings", "over", "ball", "batting_team", "striker", "non_striker", "bowler", "runs_off_bat", "extras", "wicket_type", "player_dismissed"]]
        r = fm[fm.match_id == mid].iloc[0]
        c = st.columns(3)
        c[0].metric("Result", str(r.winner) if pd.notna(r.winner) else "No result")
        c[1].metric("1st innings", f"{r.score1:.0f}" if pd.notna(r.score1) else "-")
        c[2].metric("2nd innings", f"{r.score2:.0f}" if pd.notna(r.score2) else "-")
        show(dd, f"match_{mid}_deliveries")
with t5:
    st.markdown("""
| Table | Key columns |
|---|---|
| matches | one row per match: teams, venue, toss, winner, `result_type` (runs / wickets / tie_superover / no_result), `dls`, scores |
| innings | one row per team innings (Super Overs excluded): runs, wickets, overs, fours, sixes, powerplay runs, dot-ball % |
| player match stats | one row per player per match (from the playing XI): runs, balls, wickets, `impact` = runs + 25 × wickets |
| deliveries | one row per ball with cleaned team/venue names, phase, flags for wickets/fours/sixes |
""")
