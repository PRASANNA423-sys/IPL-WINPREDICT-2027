"""Player ratings, role classification, next-season classifier and squad/XI projection.

All ratings are measured in 'impact per match' = runs scored + 25 x bowler-credited wickets
(a simple, transparent fantasy-style weighting; it is a modelling choice, not an official metric).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data_loader import load

W_WKT = 25.0          # one wicket ~ 25 runs of impact
K_SHRINK = 8.0        # shrink small samples toward the league average (pseudo-matches)


# ---------------------------------------------------------------- player-match table
def build_player_match(lineups=None, bat=None, bowl=None, matches=None):
    lineups = load("lineups") if lineups is None else lineups
    bat = load("batting") if bat is None else bat
    bowl = load("bowling") if bowl is None else bowl
    matches = load("matches") if matches is None else matches
    b1 = bat.groupby(["match_id", "player"]).agg(runs=("runs", "sum"), balls_faced=("balls", "sum"),
                                                 sixes=("sixes", "sum"), out=("dismissed", "sum")).reset_index()
    b2 = bowl.groupby(["match_id", "player"]).agg(wkts=("wickets", "sum"), balls_bowled=("balls", "sum"),
                                                  runs_conceded=("runs_conceded", "sum")).reset_index()
    pm = lineups.merge(b1, on=["match_id", "player"], how="left").merge(b2, on=["match_id", "player"], how="left")
    pm = pm.merge(matches[["match_id", "date", "season"]], on="match_id", how="left")
    for c in ("runs", "balls_faced", "sixes", "out", "wkts", "balls_bowled", "runs_conceded"):
        pm[c] = pm[c].fillna(0)
    pm["bat_imp"] = pm.runs
    pm["bowl_imp"] = W_WKT * pm.wkts
    pm["impact"] = pm.bat_imp + pm.bowl_imp
    return pm.sort_values(["date", "match_id"]).reset_index(drop=True)


# ---------------------------------------------------------------- chronological XI strength
class PlayerState:
    """Running career totals per player, updated only AFTER each match date (no leakage).

    The shrinkage prior is the running league average of all PAST player-matches, so even the prior
    never sees the future."""

    def __init__(self):
        self.n, self.runs, self.wk = {}, {}, {}
        self.tot_n, self.tot_runs, self.tot_wk = 0, 0.0, 0.0

    @property
    def g_bat(self):                  # league-average runs per player-match so far
        return self.tot_runs / self.tot_n if self.tot_n else 15.0

    @property
    def g_bowl(self):
        return W_WKT * self.tot_wk / self.tot_n if self.tot_n else 5.0

    def bat_rating(self, p):          # shrunk mean runs per match
        n = self.n.get(p, 0)
        return (self.runs.get(p, 0.0) + K_SHRINK * self.g_bat) / (n + K_SHRINK)

    def bowl_rating(self, p):         # shrunk mean bowler-impact per match
        n = self.n.get(p, 0)
        return (W_WKT * self.wk.get(p, 0.0) + K_SHRINK * self.g_bowl) / (n + K_SHRINK)

    def xi_strength(self, players):
        return sum(self.bat_rating(p) for p in players), sum(self.bowl_rating(p) for p in players)

    def update(self, rows):
        for r in rows.itertuples():
            self.n[r.player] = self.n.get(r.player, 0) + 1
            self.runs[r.player] = self.runs.get(r.player, 0.0) + r.runs
            self.wk[r.player] = self.wk.get(r.player, 0.0) + r.wkts
            self.tot_n += 1
            self.tot_runs += r.runs
            self.tot_wk += r.wkts


def build_xi_table(pm):
    """Per (match, team): summed prior batting rating and bowling rating of the XI. Returns (table, final state)."""
    st = PlayerState()
    out = []
    for _, day in pm.groupby("date", sort=True):
        for (mid, team), g in day.groupby(["match_id", "team"]):
            b, w = st.xi_strength(list(g.player))
            out.append((mid, team, b, w))
        st.update(day)                   # update only after every match of the day was featurised
    return pd.DataFrame(out, columns=["match_id", "team", "xi_bat", "xi_bowl"]), st


# ---------------------------------------------------------------- season profiles
def season_profiles(pm):
    g = pm.groupby(["season", "team", "player"]).agg(
        matches=("match_id", "nunique"), runs=("runs", "sum"), balls_faced=("balls_faced", "sum"),
        sixes=("sixes", "sum"), wkts=("wkts", "sum"), balls_bowled=("balls_bowled", "sum"),
        runs_conceded=("runs_conceded", "sum"), impact=("impact", "sum")).reset_index()
    g["impact_pm"] = g.impact / g.matches
    g["sr"] = np.where(g.balls_faced > 0, g.runs / g.balls_faced.replace(0, np.nan) * 100, np.nan)
    g["econ"] = np.where(g.balls_bowled > 0, g.runs_conceded / (g.balls_bowled.replace(0, np.nan) / 6), np.nan)
    return g


def pct_change(new, old):
    return np.where(old > 0, (new - old) / old * 100, np.nan)


# ---------------------------------------------------------------- role classification (rule-based on data)
def batting_positions(deliveries):
    """Average batting position of every player (order of first appearance at the crease)."""
    d = deliveries[deliveries.is_super_over == 0][["match_id", "innings", "striker", "non_striker"]].reset_index(drop=True)
    d["seq"] = np.arange(len(d)) * 2
    a = d[["match_id", "innings", "striker", "seq"]].rename(columns={"striker": "player"})
    b = d[["match_id", "innings", "non_striker", "seq"]].rename(columns={"non_striker": "player"}).assign(seq=lambda x: x.seq + 1)
    x = pd.concat([a, b]).sort_values("seq").drop_duplicates(["match_id", "innings", "player"])
    x["pos"] = x.groupby(["match_id", "innings"]).cumcount() + 1
    return x.groupby("player").pos.mean().rename("avg_bat_pos")


def classify_roles(pm, deliveries, since=2023, min_matches=5):
    """Role of each player from the last seasons (>= since). Rules are explicit so they can be explained."""
    r = pm[pm.season >= since].groupby("player").agg(
        matches=("match_id", "nunique"), balls_faced=("balls_faced", "sum"), balls_bowled=("balls_bowled", "sum"),
        runs=("runs", "sum"), wkts=("wkts", "sum"), runs_conceded=("runs_conceded", "sum"))
    r = r[r.matches >= min_matches]
    d = deliveries[(deliveries.is_super_over == 0) & (deliveries.season >= since)]
    ph = d.groupby(["bowler", "phase"]).legal.sum().unstack(fill_value=0)
    ph = ph.div(ph.sum(axis=1), axis=0)
    r = r.join(batting_positions(deliveries[deliveries.season >= since]), how="left")
    r["bat_pm"] = r.balls_faced / r.matches
    r["bowl_pm"] = r.balls_bowled / r.matches
    r["death_share"] = ph.get("Death", pd.Series(dtype=float)).reindex(r.index).fillna(0)
    r["pp_share"] = ph.get("Powerplay", pd.Series(dtype=float)).reindex(r.index).fillna(0)
    r["sr"] = r.runs / r.balls_faced.replace(0, np.nan) * 100
    r["econ"] = r.runs_conceded / (r.balls_bowled.replace(0, np.nan) / 6)

    def role(x):
        bowls, bats = x.bowl_pm >= 9, x.bat_pm >= 8
        if bowls and bats and (x.avg_bat_pos <= 7.5 or np.isnan(x.avg_bat_pos)):
            return "All-rounder"
        if bowls:
            return ("Death bowler" if x.death_share >= .4 else "Powerplay bowler" if x.pp_share >= .4 else "Middle-overs bowler")
        if x.avg_bat_pos <= 2.5:
            return "Opener"
        if x.avg_bat_pos <= 5.5:
            return "Middle-order batter"
        return "Finisher / lower order"
    r["role"] = r.apply(role, axis=1)
    return r.reset_index()


# ---------------------------------------------------------------- genuine ML: next-season high performer
def next_season_classifier(profiles, min_matches=5, train_end=2024):
    """Classify whether a player's NEXT-season impact/match will be above that season's median.

    Features (season t): impact_pm, runs/match, wickets/match, matches, previous-season impact_pm.
    Chronological split: train on targets <= train_end, test on later targets.
    """
    p = profiles.groupby(["season", "player"]).agg(matches=("matches", "sum"), runs=("runs", "sum"), wkts=("wkts", "sum"),
                                                   impact=("impact", "sum")).reset_index()
    p = p[p.matches >= 1].copy()
    p["impact_pm"], p["runs_pm"], p["wkts_pm"] = p.impact / p.matches, p.runs / p.matches, p.wkts / p.matches
    prev = p[["season", "player", "impact_pm"]].assign(season=lambda x: x.season + 1).rename(columns={"impact_pm": "prev_impact_pm"})
    nxt = p[["season", "player", "impact_pm", "matches"]].assign(season=lambda x: x.season - 1).rename(
        columns={"impact_pm": "next_impact_pm", "matches": "next_matches"})
    d = p.merge(prev, on=["season", "player"], how="left").merge(nxt, on=["season", "player"], how="inner")
    d = d[(d.matches >= min_matches) & (d.next_matches >= min_matches)].copy()
    d["prev_impact_pm"] = d.prev_impact_pm.fillna(d.impact_pm)
    med = d.groupby("season").next_impact_pm.transform("median")
    d["y"] = (d.next_impact_pm > med).astype(int)
    feats = ["impact_pm", "runs_pm", "wkts_pm", "matches", "prev_impact_pm"]
    tr, te = d[d.season + 1 <= train_end], d[d.season + 1 > train_end]
    models = {"Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
              "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=5, random_state=42)}
    res = {}
    for k, m in models.items():
        m.fit(tr[feats], tr.y)
        pr = m.predict_proba(te[feats])[:, 1]
        res[k] = dict(accuracy=accuracy_score(te.y, pr >= .5), roc_auc=roc_auc_score(te.y, pr), brier=brier_score_loss(te.y, pr))
    base = (te.impact_pm > te.groupby("season").impact_pm.transform("median")).astype(int)   # "same as this season"
    res["Baseline: persistence"] = dict(accuracy=accuracy_score(te.y, base), roc_auc=roc_auc_score(te.y, te.impact_pm), brier=np.nan)
    return res, dict(n_train=len(tr), n_test=len(te), test_seasons=sorted((te.season + 1).unique().tolist())), models, feats, d


# ---------------------------------------------------------------- squads and XI
def team_rating(profiles, season, team, min_matches=3):
    g = profiles[(profiles.season == season) & (profiles.team == team) & (profiles.matches >= min_matches)]
    return float(g.impact_pm.nlargest(11).sum()) if len(g) else np.nan


def squad_table(profiles, roles, season, team, min_matches=1):
    """All players who appeared for `team` in `season`, with rating and % change vs previous season."""
    cur = profiles[(profiles.season == season) & (profiles.team == team) & (profiles.matches >= min_matches)]
    prev = profiles[profiles.season == season - 1].groupby("player").agg(prev_impact_pm=("impact_pm", "mean"), prev_matches=("matches", "sum"))
    t = cur.merge(prev, on="player", how="left").merge(roles[["player", "role"]], on="player", how="left")
    t["role"] = t.role.fillna("Limited data")
    t["change_pct"] = pct_change(t.impact_pm, t.prev_impact_pm)
    # blended, shrunk rating used to rank players for the XI
    prior = float(profiles[profiles.season == season].impact_pm.mean())
    p_ = t.prev_impact_pm.fillna(prior)
    pm_, pn = t.matches, t.prev_matches.fillna(0)
    t["rating"] = (t.impact * 1.0 + p_ * pn * 0.5 + prior * K_SHRINK) / (pm_ + pn * 0.5 + K_SHRINK)
    return t.sort_values("rating", ascending=False).reset_index(drop=True)


def pick_xi(sq):
    """Balanced XI: 2 openers, 2 middle order, 1 finisher/utility batter, 2 all-rounders, 4 bowlers (fallback: best remaining)."""
    plan = [("Opener", 2), ("Middle-order batter", 2), ("Finisher / lower order", 1), ("All-rounder", 2)]
    chosen = []
    for role, k in plan:
        chosen += list(sq[sq.role == role].head(k).index)
    bowl_roles = ["Death bowler", "Powerplay bowler", "Middle-overs bowler"]
    chosen += [i for i in sq[sq.role.isin(bowl_roles)].index if i not in chosen][:4]
    for i in sq.index:                                   # fill any gaps with best remaining players
        if len(chosen) >= 11:
            break
        if i not in chosen:
            chosen.append(i)
    return sq.loc[chosen[:11]].sort_values("rating", ascending=False)


def projected_xi(profiles, roles, season, team):
    """Names of the projected XI for `team` (best-rated balanced XI of its latest-season players)."""
    return list(pick_xi(squad_table(profiles, roles, season, team)).player)
