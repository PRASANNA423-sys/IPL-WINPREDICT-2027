"""Raw Cricsheet CSV -> clean analysis tables (run: python -m src.preprocessing).

Cleaning decisions (all documented in README):
* Team names: franchise renames unified (e.g. Delhi Daredevils -> Delhi Capitals).
* Venues: spelling variants merged.
* Season = calendar year of the match date ("2007/08" -> 2008, "2020/21" -> 2020).
* Innings 3+ are Super Overs: kept in deliveries (is_super_over=1) but excluded from
  innings totals, player stats and scoring analysis.
* Tie decided by Super Over/Eliminator: winner = eliminator winner (result_type 'tie_superover').
* No-result matches: winner is empty; they are excluded from win/ML analysis.
* D/L (rain-affected) matches are flagged `dls=1`; scoring analysis can exclude them.
"""
import numpy as np
import pandas as pd

from .config import PROC_DIR, canon_team, canon_venue
from .data_loader import PROCESSED_FILES, read_raw_deliveries, read_raw_info

BOWLER_WICKETS = {"caught", "bowled", "lbw", "stumped", "caught and bowled", "hit wicket"}
NOT_TEAM_WICKET = {"retired hurt"}  # 'retired out' IS a wicket for the team


def build_deliveries(raw):
    d = raw.copy()
    d["start_date"] = pd.to_datetime(d["start_date"])
    d["season"] = d["start_date"].dt.year
    for c in ("batting_team", "bowling_team"):
        d[c] = d[c].map(canon_team)
    d["venue"] = d["venue"].map(canon_venue)
    for c in ("wides", "noballs", "byes", "legbyes", "penalty"):
        d[c] = d[c].fillna(0).astype(int)
    d["non_boundary"] = d["non_boundary"].fillna(False).astype(bool)
    d["over"] = np.floor(d["ball"]).astype(int)  # 0-indexed over number
    d["is_super_over"] = (d["innings"] > 2).astype(int)
    d["legal"] = ((d["wides"] == 0) & (d["noballs"] == 0)).astype(int)
    d["total_runs"] = d["runs_off_bat"] + d["extras"]
    d["is_wicket"] = (d["wicket_type"].notna() & ~d["wicket_type"].isin(NOT_TEAM_WICKET)).astype(int)
    d["is_four"] = ((d["runs_off_bat"] == 4) & ~d["non_boundary"]).astype(int)
    d["is_six"] = (d["runs_off_bat"] == 6).astype(int)
    d["phase"] = pd.cut(d["over"], [-1, 5, 14, 99], labels=["Powerplay", "Middle", "Death"]).astype(str)
    keep = ["match_id", "season", "start_date", "venue", "innings", "is_super_over", "over", "ball",
            "batting_team", "bowling_team", "striker", "non_striker", "bowler", "runs_off_bat",
            "extras", "wides", "noballs", "byes", "legbyes", "penalty", "total_runs", "legal",
            "wicket_type", "player_dismissed", "is_wicket", "is_four", "is_six", "phase"]
    return d[keep]


def build_innings(d):
    m = d[d.is_super_over == 0]
    g = m.groupby(["match_id", "innings"])
    inn = g.agg(season=("season", "first"), venue=("venue", "first"),
                batting_team=("batting_team", "first"), bowling_team=("bowling_team", "first"),
                runs=("total_runs", "sum"), wickets=("is_wicket", "sum"), legal_balls=("legal", "sum"),
                extras=("extras", "sum"), fours=("is_four", "sum"), sixes=("is_six", "sum")).reset_index()
    pp = m[m.over <= 5].groupby(["match_id", "innings"]).agg(
        pp_runs=("total_runs", "sum"), pp_wkts=("is_wicket", "sum")).reset_index()
    dots = m[(m.total_runs == 0) & (m.legal == 1)].groupby(["match_id", "innings"]).size().rename("dot_balls").reset_index()
    inn = inn.merge(pp, on=["match_id", "innings"], how="left").merge(dots, on=["match_id", "innings"], how="left")
    inn["dot_balls"] = inn["dot_balls"].fillna(0)
    inn["overs"] = inn["legal_balls"] / 6
    inn["run_rate"] = inn["runs"] / inn["overs"].replace(0, np.nan)
    inn["boundary_runs"] = inn["fours"] * 4 + inn["sixes"] * 6
    inn["boundary_pct"] = inn["boundary_runs"] / inn["runs"].replace(0, np.nan) * 100
    inn["dot_pct"] = inn["dot_balls"] / inn["legal_balls"].replace(0, np.nan) * 100
    return inn


def build_matches(info, d, inn):
    rows = []
    for r in info:
        t = r.get("team", [None, None])
        winner = r.get("winner")
        outcome = r.get("outcome")
        if winner:
            rtype = "runs" if "winner_runs" in r else "wickets"
            margin = float(r.get("winner_runs", r.get("winner_wickets", np.nan)))
        elif r.get("eliminator"):
            winner, rtype, margin = r["eliminator"], "tie_superover", np.nan
        else:
            rtype, margin = ("no_result" if outcome == "no result" else "other"), np.nan
        rows.append(dict(match_id=r["match_id"], date=r["date"].replace("/", "-"),
                         match_number=pd.to_numeric(r.get("match_number"), errors="coerce"),
                         venue=r.get("venue"), city=r.get("city"),
                         team1=canon_team(t[0]), team2=canon_team(t[1]),
                         toss_winner=canon_team(r.get("toss_winner")), toss_decision=r.get("toss_decision"),
                         winner=canon_team(winner), result_type=rtype, margin=margin,
                         dls=int(r.get("method") == "D/L"), super_over=int("super_over" in r or "eliminator" in r),
                         player_of_match=r.get("player_of_match"),
                         target_runs=pd.to_numeric(r.get("target_runs"), errors="coerce"),
                         target_overs=pd.to_numeric(r.get("target_overs"), errors="coerce")))
    m = pd.DataFrame(rows)
    m["date"] = pd.to_datetime(m["date"])
    m["venue"] = m["venue"].map(canon_venue)
    m["season"] = m["date"].dt.year
    m["is_playoff"] = m["match_number"].isna().astype(int)  # playoffs carry no league match number
    first = inn[inn.innings == 1].set_index("match_id")
    second = inn[inn.innings == 2].set_index("match_id")
    m["bat_first"] = m["match_id"].map(first["batting_team"])
    m["chase_team"] = m["match_id"].map(second["batting_team"])
    m["score1"] = m["match_id"].map(first["runs"])
    m["score2"] = m["match_id"].map(second["runs"])
    m["bat_first_won"] = np.where(m.winner.isna(), np.nan, (m.winner == m.bat_first).astype(float))
    m["toss_winner_won"] = np.where(m.winner.isna(), np.nan, (m.winner == m.toss_winner).astype(float))
    m = m.sort_values(["date", "match_id"]).reset_index(drop=True)
    return m


def build_player_tables(d):
    m = d[d.is_super_over == 0]
    bat = m.groupby(["match_id", "innings", "season", "batting_team", "striker"]).agg(
        runs=("runs_off_bat", "sum"), balls=("wides", lambda s: int((s == 0).sum())),
        fours=("is_four", "sum"), sixes=("is_six", "sum")).reset_index()
    out = m[m.wicket_type.notna() & ~m.wicket_type.isin(NOT_TEAM_WICKET)]
    out = out.groupby(["match_id", "player_dismissed"]).size().rename("dismissed").reset_index()
    out["dismissed"] = 1
    bat = bat.merge(out, left_on=["match_id", "striker"], right_on=["match_id", "player_dismissed"], how="left")
    bat["dismissed"] = bat["dismissed"].fillna(0).astype(int)
    bat = bat.drop(columns="player_dismissed").rename(columns={"striker": "player", "batting_team": "team"})

    mm = m.assign(conceded=m.runs_off_bat + m.wides + m.noballs,
                  bw=m.wicket_type.isin(BOWLER_WICKETS).astype(int))
    bowl = mm.groupby(["match_id", "innings", "season", "bowling_team", "bowler"]).agg(
        balls=("legal", "sum"), runs_conceded=("conceded", "sum"), wickets=("bw", "sum")).reset_index()
    bowl = bowl.rename(columns={"bowling_team": "team", "bowler": "player"})
    return bat, bowl


def build_lineups(info):
    """Playing XI (plus impact subs if listed) of every team in every match, from the info files."""
    rows = [dict(match_id=r["match_id"], team=canon_team(t), player=pl)
            for r in info for t, pl in r.get("players", [])]
    return pd.DataFrame(rows)


def build_all(verbose=True):
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    raw = read_raw_deliveries()
    info = read_raw_info()
    d = build_deliveries(raw)
    inn = build_innings(d)
    matches = build_matches(info, d, inn)
    bat, bowl = build_player_tables(d)
    # Link innings to match-level flags
    inn = inn.merge(matches[["match_id", "date", "dls", "winner", "is_playoff"]], on="match_id", how="left")
    inn["won"] = np.where(inn.winner.isna(), np.nan, (inn.winner == inn.batting_team).astype(float))
    lineups = build_lineups(info)
    tabs = {"matches": matches, "lineups": lineups, "innings": inn, "batting": bat, "bowling": bowl, "deliveries": d}
    for k, df in tabs.items():
        df.to_csv(PROC_DIR / PROCESSED_FILES[k], index=False)
        if verbose:
            print(f"saved {PROCESSED_FILES[k]:28s} {df.shape}")
    return tabs


if __name__ == "__main__":
    build_all()
