"""In-match (live) win probability for the CHASING team.

Unlike the pre-match model this uses the CURRENT match state (score, wickets, balls left, target),
which is legitimate information while the match is being played. Accuracy therefore rises as the
chase progresses - that is where genuinely high accuracy (90%+) comes from, not before the match.

State is sampled at the end of every over of the second innings. Chronological split:
train seasons <= 2024, test seasons >= 2025. D/L matches and Super Overs are excluded.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import MODEL_DIR
from .data_loader import load

LIVE_PATH = MODEL_DIR / "live_win_model.joblib"
FEATS = ["runs_needed", "balls_left", "wickets", "rrr", "crr", "rrr_minus_crr", "wk_left", "target", "resources"]


def state_features(target, runs, wickets, balls_bowled):
    """Feature dict for one match state. Works for a scalar or arrays."""
    balls_left = np.maximum(120 - balls_bowled, 1)
    needed = target - runs
    rrr = needed / balls_left * 6
    crr = runs / np.maximum(balls_bowled, 1) * 6
    return dict(runs_needed=needed, balls_left=120 - balls_bowled, wickets=wickets, rrr=rrr, crr=crr,
                rrr_minus_crr=rrr - crr, wk_left=10 - wickets, target=target, resources=(120 - balls_bowled) * (10 - wickets) / 100)


def build_states(deliveries=None, matches=None):
    d = load("deliveries") if deliveries is None else deliveries
    m = load("matches") if matches is None else matches
    m = m[(m.winner.notna()) & (m.dls == 0) & m.score1.notna() & m.chase_team.notna()]
    d = d[(d.innings == 2) & (d.is_super_over == 0) & d.match_id.isin(m.match_id)]
    per = d.groupby(["match_id", "over"]).agg(runs=("total_runs", "sum"), wkts=("is_wicket", "sum"), legal=("legal", "sum"))
    per = per.groupby(level=0).cumsum().reset_index()
    per["overs_done"] = per.over + 1
    start = pd.DataFrame({"match_id": m.match_id, "over": -1, "runs": 0, "wkts": 0, "legal": 0, "overs_done": 0})
    s = pd.concat([start, per], ignore_index=True).merge(
        m[["match_id", "season", "score1", "winner", "chase_team"]], on="match_id")
    s["target"] = s.score1 + 1
    s["y"] = (s.winner == s.chase_team).astype(int)
    f = pd.DataFrame(state_features(s.target.values, s.runs.values, s.wkts.values, s.legal.values)).drop(columns=["target"])
    s = pd.concat([s.reset_index(drop=True), f], axis=1)
    return s[(s.runs_needed > 0) & (s.balls_left > 0) & (s.wickets < 10)]     # undecided states only


def train_live(save=True):
    s = build_states()
    tr, te = s[s.season <= 2024], s[s.season > 2024]
    models = {"Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
              "Gradient Boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.06, max_iter=250, random_state=42)}
    res, per_over = {}, {}
    for k, mdl in models.items():
        mdl.fit(tr[FEATS], tr.y)
        p = mdl.predict_proba(te[FEATS])[:, 1]
        res[k] = dict(accuracy=accuracy_score(te.y, p >= .5), roc_auc=roc_auc_score(te.y, p), brier=brier_score_loss(te.y, p), log_loss=log_loss(te.y, p))
        t = te.assign(p=p)
        per_over[k] = t.groupby("overs_done").apply(
            lambda g: pd.Series(dict(accuracy=((g.p >= .5) == g.y).mean(), n=len(g),
                                     auc=roc_auc_score(g.y, g.p) if g.y.nunique() > 1 else np.nan)), include_groups=False).reset_index()
    res["Baseline: chasing team always wins"] = dict(accuracy=float(te.y.mean()), roc_auc=0.5, brier=np.nan, log_loss=np.nan)
    bundle = dict(models=models, results=res, per_over=per_over, n_train=len(tr), n_test=len(te),
                  n_matches_test=int(te.match_id.nunique()))
    if save:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, LIVE_PATH, compress=3)
    return bundle


def get_live():
    try:
        if LIVE_PATH.exists():
            return joblib.load(LIVE_PATH)
    except Exception:
        pass
    return train_live()


def predict_live(bundle, target, runs, wickets, balls_bowled, model="Logistic Regression"):
    """P(chasing team wins) for a state. Validates inputs."""
    if not (0 <= wickets <= 9 and 0 <= balls_bowled < 120 and 0 <= runs < target):
        raise ValueError("State must be undecided: wickets 0-9, balls bowled 0-119, runs < target.")
    x = pd.DataFrame(state_features(float(target), float(runs), float(wickets), float(balls_bowled)), index=[0])[FEATS]
    return float(bundle["models"][model].predict_proba(x)[0, 1])


if __name__ == "__main__":
    b = train_live()
    print(b["n_train"], b["n_test"], b["n_matches_test"])
    for k, r in b["results"].items():
        print(k, {a: round(v, 3) for a, v in r.items()})
    print(b["per_over"]["Gradient Boosting"].round(3).to_string(index=False))
