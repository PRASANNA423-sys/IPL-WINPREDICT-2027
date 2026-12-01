"""Module 1 - IPL data dashboard (all numbers computed from the dataset)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import live_ui, ui
from src.config import COL, PALETTE

ui.setup("IPL Data Dashboard", "Interactive analytics computed from Cricsheet ball-by-ball data", ui.TAG_EDU)

m, inn = ui.get("matches"), ui.get("innings")
bat, bowl = ui.get("batting"), ui.get("bowling")

# ---------------- filters ----------------
with st.sidebar:
    st.header("Filters")
    s0, s1 = st.slider("Seasons", int(m.season.min()), int(m.season.max()), (int(m.season.min()), int(m.season.max())))
    teams_all = sorted(set(m.team1) | set(m.team2))
    teams = st.multiselect("Teams (either side)", teams_all)
    venues = st.multiselect("Venues", sorted(m.venue.dropna().unique()))
    stage = st.radio("Stage", ["All matches", "League only", "Playoffs only"])
    st.caption("Team filter keeps matches the team played in. Innings tables keep the selected team's batting innings.")

fm = m[(m.season.between(s0, s1))]
if teams:
    fm = fm[fm.team1.isin(teams) | fm.team2.isin(teams)]
if venues:
    fm = fm[fm.venue.isin(venues)]
if stage != "All matches":
    fm = fm[fm.is_playoff == (stage == "Playoffs only")]
if fm.empty:
    st.warning("No matches for these filters.")
    st.stop()
ids = set(fm.match_id)
fi = inn[inn.match_id.isin(ids)]
if teams:
    fi = fi[fi.batting_team.isin(teams)]
fb, fw = bat[bat.match_id.isin(ids)], bowl[bowl.match_id.isin(ids)]
if teams:
    fb, fw = fb[fb.team.isin(teams)], fw[fw.team.isin(teams)]
dec = fm[fm.winner.notna()]

# ---------------- KPIs ----------------
k = st.columns(7)
k[0].metric("Matches", f"{len(fm):,}")
k[1].metric("Seasons", fm.season.nunique())
k[2].metric("Teams", len(set(fm.team1) | set(fm.team2)))
k[3].metric("Players", f"{len(set(fb.player) | set(fw.player)):,}")
k[4].metric("Total runs", f"{int(fi.runs.sum()):,}")
k[5].metric("Total wickets", f"{int(fi.wickets.sum()):,}")
k[6].metric("Avg innings score", f"{fi.runs.mean():.1f}")

t1, t2, t3, t4, t5 = st.tabs(["Scoring", "Teams & results", "Toss & innings", "Players", "Venues"])

with t1:
    a, b = st.columns(2)
    sc = fi.groupby("season").runs.agg(["mean", "count"]).reset_index()
    f = px.line(sc, x="season", y="mean", markers=True, labels={"mean": "Average innings score (runs)", "season": "Season"})
    a.plotly_chart(ui.style(f, title="Season-wise average innings score"), width="stretch")
    sx = fi.groupby("season").agg(sixes=("sixes", "mean"), fours=("fours", "mean")).reset_index().melt("season")
    f = px.bar(sx, x="season", y="value", color="variable", barmode="group",
               labels={"value": "Boundaries per innings", "season": "Season", "variable": ""})
    b.plotly_chart(ui.style(f, title="Fours and sixes per innings"), width="stretch")
    top = fi.sort_values("runs", ascending=False).head(10).merge(m[["match_id", "date"]], on="match_id", suffixes=("", "_m"))
    top = top[["date", "batting_team", "bowling_team", "runs", "wickets", "venue"]]
    top["date"] = top["date"].dt.date
    st.subheader("Highest team scores")
    st.dataframe(top.rename(columns={"batting_team": "Batting", "bowling_team": "Bowling", "runs": "Runs",
                                     "wickets": "Wkts", "venue": "Venue", "date": "Date"}), hide_index=True, width="stretch")

with t2:
    a, b = st.columns(2)
    g = pd.concat([dec[["team1", "winner"]].rename(columns={"team1": "team"}),
                   dec[["team2", "winner"]].rename(columns={"team2": "team"})])
    tw = g.assign(win=g.team == g.winner).groupby("team").win.agg(["mean", "count"]).reset_index()
    tw["Win %"] = tw["mean"] * 100
    tw = tw[tw["count"] >= 1].sort_values("Win %")
    f = px.bar(tw, x="Win %", y="team", orientation="h", hover_data={"count": True, "Win %": ":.1f"},
               labels={"team": "", "count": "Matches"})
    f.update_traces(marker_color=COL["lime"])
    a.plotly_chart(ui.style(f, height=460, title="Team win percentage (decided matches)", legend=False), width="stretch")
    rd = fm.result_type.map({"runs": "Won by runs", "wickets": "Won by wickets",
                             "tie_superover": "Tie (Super Over / eliminator)", "no_result": "No result"}).value_counts().reset_index()
    rd.columns = ["Result", "Matches"]
    f = px.pie(rd, names="Result", values="Matches", hole=.55)
    b.plotly_chart(ui.style(f, height=460, title="Match result distribution"), width="stretch")

with t3:
    a, b = st.columns(2)
    td = dec.groupby(["season", "toss_decision"]).size().reset_index(name="n")
    td["share"] = td.n / td.groupby("season").n.transform("sum") * 100
    f = px.bar(td, x="season", y="share", color="toss_decision", labels={"share": "% of tosses", "season": "Season", "toss_decision": "Decision"})
    a.plotly_chart(ui.style(f, title="Toss decision by season"), width="stretch")
    tv = pd.DataFrame({"Outcome": ["Toss winner won", "Toss winner lost"],
                       "Matches": [int((dec.toss_winner_won == 1).sum()), int((dec.toss_winner_won == 0).sum())]})
    f = px.bar(tv, x="Outcome", y="Matches", color="Outcome", color_discrete_sequence=[COL["lime"], COL["orange"]])
    b.plotly_chart(ui.style(f, title="Toss winner vs match winner", legend=False), width="stretch")
    bc = dec.groupby("season").bat_first_won.mean().mul(100).reset_index()
    f = px.line(bc, x="season", y="bat_first_won", markers=True, labels={"bat_first_won": "Batting-first win %", "season": "Season"})
    f.add_hline(y=50, line_dash="dash", line_color=COL["muted"], annotation_text="50%")
    st.plotly_chart(ui.style(f, title="Batting first vs chasing: batting-first win % by season", legend=False), width="stretch")
    c = st.columns(3)
    c[0].metric("Toss winner wins", ui.pct((dec.toss_winner_won == 1).mean()))
    c[1].metric("Batting-first wins", ui.pct((dec.bat_first_won == 1).mean()))
    c[2].metric("Chasing wins", ui.pct((dec.bat_first_won == 0).mean()))

with t4:
    minb = st.slider("Minimum balls faced / bowled for the leaderboards", 0, 600, 200, 50)
    a, b = st.columns(2)
    tb = fb.groupby("player").agg(runs=("runs", "sum"), balls=("balls", "sum"), out=("dismissed", "sum"),
                                  sixes=("sixes", "sum"), inns=("match_id", "nunique")).reset_index()
    tb = tb[tb.balls >= minb].assign(sr=lambda d: d.runs / d.balls * 100).sort_values("runs", ascending=False).head(10)
    f = px.bar(tb.sort_values("runs"), x="runs", y="player", orientation="h", hover_data={"sr": ":.1f", "inns": True},
               labels={"runs": "Runs", "player": "", "sr": "Strike rate", "inns": "Innings"})
    f.update_traces(marker_color=COL["blue"])
    a.plotly_chart(ui.style(f, height=420, title="Top run scorers", legend=False), width="stretch")
    tw_ = fw.groupby("player").agg(wkts=("wickets", "sum"), balls=("balls", "sum"), runs=("runs_conceded", "sum")).reset_index()
    tw_ = tw_[tw_.balls >= minb].assign(econ=lambda d: d.runs / (d.balls / 6)).sort_values("wkts", ascending=False).head(10)
    f = px.bar(tw_.sort_values("wkts"), x="wkts", y="player", orientation="h", hover_data={"econ": ":.2f"},
               labels={"wkts": "Wickets (bowler-credited)", "player": "", "econ": "Economy"})
    f.update_traces(marker_color=COL["purple"])
    b.plotly_chart(ui.style(f, height=420, title="Top wicket takers", legend=False), width="stretch")
    st.caption("Bowler wickets exclude run-outs, retirements and obstructing the field. Super Overs are excluded everywhere.")

with t5:
    v = fm.groupby("venue").agg(matches=("match_id", "size")).reset_index()
    vs = fi[fi.innings == 1].groupby("venue").runs.mean().rename("avg_1st").reset_index()
    vb = dec.groupby("venue").bat_first_won.mean().mul(100).rename("bf_win").reset_index()
    v = v.merge(vs, on="venue", how="left").merge(vb, on="venue", how="left")
    minm = st.slider("Minimum matches at venue", 1, 60, 15)
    v = v[v.matches >= minm].sort_values("avg_1st")
    a, b = st.columns(2)
    f = px.bar(v, x="avg_1st", y="venue", orientation="h", hover_data={"matches": True}, labels={"avg_1st": "Average first-innings score", "venue": ""})
    f.update_traces(marker_color=COL["orange"])
    a.plotly_chart(ui.style(f, height=480, title="Average first-innings score by venue", legend=False), width="stretch")
    f = px.scatter(v, x="avg_1st", y="bf_win", size="matches", hover_name="venue",
                   labels={"avg_1st": "Avg first-innings score", "bf_win": "Batting-first win %"})
    f.add_hline(y=50, line_dash="dash", line_color=COL["muted"])
    b.plotly_chart(ui.style(f, height=480, title="High-scoring grounds vs batting-first advantage", legend=False), width="stretch")

# live_ui.render_stack_live_banner(1, "Run-Rate Momentum", "p1")
