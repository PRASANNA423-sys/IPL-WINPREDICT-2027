"""IPL match-winner prediction pipeline (Module 6).

LEAKAGE CONTROL
---------------
Every feature of a match is computed by `FormState`, which is updated ONLY with
matches played on EARLIER DATES. The target match's score, result and ball-by-ball
data are never used as inputs. Matches are processed in date order and same-day
matches are all featurised before any of them updates the state.

SYMMETRY
--------
Team A = alphabetically first team, target = "A wins". Every feature is an
(A - B) difference or a +/-1 indicator, so swapping the teams flips the sign of
every feature. We exploit this: training data is augmented with the mirrored rows
(-X, 1-y) and the logistic regression has no intercept, which makes the model
exactly team-order independent (no hidden "team listed first" bias).

SCOPE
-----
* No-result matches carry no winner -> excluded (they also do not update the state).
* Ties decided by Super Over/eliminator: the Super Over winner is the match winner.
* 'pre'  model: information available BEFORE the toss.
* 'post' model: adds toss winner/decision (information available AFTER the toss).
"""
from collections import defaultdict, deque

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import MODEL_DIR
from .data_loader import load

PRE_FEATURES = ["elo_diff", "winpct_diff", "form5_diff", "h2h_diff", "venue_diff"]
POST_FEATURES = PRE_FEATURES + ["toss_win", "bat_first_A", "role_diff"]
XI_FEATURES = POST_FEATURES + ["xi_bat_diff", "xi_bowl_diff"]   # + strength of the announced playing XIs
VARIANTS = {"pre": PRE_FEATURES, "post": POST_FEATURES, "xi": XI_FEATURES}
FEATURE_LABELS = {
    "elo_diff": "Elo rating difference (/100)", "winpct_diff": "Overall win% difference",
    "form5_diff": "Last-5-match form difference", "h2h_diff": "Head-to-head record (A vs B)",
    "venue_diff": "Venue win% difference", "toss_win": "Team A won the toss",
    "xi_bat_diff": "Playing-XI batting strength difference", "xi_bowl_diff": "Playing-XI bowling strength difference",
    "bat_first_A": "Team A bats first", "role_diff": "Batting-first/chasing record in assigned role",
}
TRAIN_END_SEASON = 2024       # train: seasons <= 2024, test: seasons >= 2025 (chronological)
BUNDLE_PATH = MODEL_DIR / "ipl_winpredict_bundle.joblib"


# Module-level factories (lambdas cannot be pickled by joblib)
def _start():
    return FormState.START


def _deque5():
    return deque(maxlen=5)


def _dd_int():
    return defaultdict(int)


def _pair():
    return [0, 0]


class FormState:
    """Running pre-match knowledge about every team. Pure history, no future."""
    K, START, SHRINK = 24.0, 1500.0, 0.25

    def __init__(self):
        self.elo = defaultdict(_start)
        self.w = defaultdict(int)
        self.n = defaultdict(int)
        self.last5 = defaultdict(_deque5)
        self.h2h = defaultdict(_dd_int)     # key (a,b) sorted -> wins by team
        self.venue = defaultdict(_pair)             # (team, venue) -> [wins, games]
        self.bat1 = defaultdict(_pair)              # wins/games when batting first
        self.chase = defaultdict(_pair)             # wins/games when chasing
        self.season = None
        self.last_date = None

    # ---- small smoothed rates (shrunk to 0.5 so tiny samples do not explode) ----
    @staticmethod
    def _rate(w, n, k):
        return (w + k / 2) / (n + k)

    def winpct(self, t):
        return self._rate(self.w[t], self.n[t], 10)

    def form5(self, t):
        d = self.last5[t]
        return self._rate(sum(d), len(d), 4)

    def venue_rate(self, t, v):
        w, n = self.venue[(t, v)]
        return self._rate(w, n, 4)

    def h2h_rate(self, a, b):
        key = tuple(sorted((a, b)))
        wa, wb = self.h2h[key][a], self.h2h[key][b]
        return self._rate(wa, wa + wb, 2)

    def role_rate(self, t, bats_first):
        w, n = (self.bat1 if bats_first else self.chase)[t]
        return self._rate(w, n, 6)

    # ---- features for a (possibly hypothetical) match ----
    def features(self, a, b, venue, toss_winner=None, toss_decision=None):
        f = dict(elo_diff=(self.elo[a] - self.elo[b]) / 100.0,
                 winpct_diff=self.winpct(a) - self.winpct(b),
                 form5_diff=self.form5(a) - self.form5(b),
                 h2h_diff=self.h2h_rate(a, b) - 0.5,
                 venue_diff=self.venue_rate(a, venue) - self.venue_rate(b, venue))
        if toss_winner is not None and toss_decision is not None:
            a_first = (toss_winner == a) == (toss_decision == "bat")
            f["toss_win"] = 1.0 if toss_winner == a else -1.0
            f["bat_first_A"] = 1.0 if a_first else -1.0
            f["role_diff"] = self.role_rate(a, a_first) - self.role_rate(b, not a_first)
        return f

    # ---- learn from a finished match ----
    def new_season_check(self, season):
        if self.season is not None and season != self.season:   # squads change between seasons
            for t in list(self.elo):
                self.elo[t] = self.START + (1 - self.SHRINK) * (self.elo[t] - self.START)
        self.season = season

    def update(self, a, b, winner, venue, bat_first):
        ea = 1 / (1 + 10 ** ((self.elo[b] - self.elo[a]) / 400))
        sa = 1.0 if winner == a else 0.0
        self.elo[a] += self.K * (sa - ea)
        self.elo[b] -= self.K * (sa - ea)
        for t, o in ((a, b), (b, a)):
            won = int(winner == t)
            self.w[t] += won
            self.n[t] += 1
            self.last5[t].append(won)
            self.h2h[tuple(sorted((a, b)))][t] += won
            self.venue[(t, venue)][0] += won
            self.venue[(t, venue)][1] += 1
            role = self.bat1 if bat_first == t else self.chase
            role[t][0] += won
            role[t][1] += 1


def build_feature_table(matches=None):
    """One row per decided match with leakage-free features. Returns (table, final_state)."""
    m = load("matches") if matches is None else matches
    m = m[m.winner.notna()].sort_values(["date", "match_id"])
    st, rows = FormState(), []
    for _, day in m.groupby("date", sort=True):
        pending = []
        for r in day.itertuples():
            st.new_season_check(r.season) if not pending else None
            a, b = sorted((r.team1, r.team2))
            f = st.features(a, b, r.venue, r.toss_winner, r.toss_decision)
            f.update(match_id=r.match_id, date=r.date, season=r.season, team_a=a, team_b=b,
                     venue=r.venue, y=int(r.winner == a), toss_winner=r.toss_winner,
                     toss_decision=r.toss_decision, winner=r.winner)
            rows.append(f)
            pending.append((a, b, r.winner, r.venue, r.bat_first))
        for p in pending:           # update only AFTER every match of the day is featurised
            st.update(*p)
    return pd.DataFrame(rows), st


def augment(X, y):
    """Mirror every row: swapping teams negates all features and flips the label."""
    return np.vstack([X, -X]), np.concatenate([y, 1 - y])


def make_lr(C=1.0):
    return make_pipeline(StandardScaler(with_mean=False),
                         LogisticRegression(C=C, fit_intercept=False, max_iter=1000))


def make_rf():
    return RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=25,
                                  random_state=42, n_jobs=1)


def predict_sym(model, X):
    """P(A wins) averaged over both team orderings (enforces symmetry for any model)."""
    return (model.predict_proba(X)[:, 1] + 1 - model.predict_proba(-X)[:, 1]) / 2


def metrics(y, p):
    yhat = (p >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y, p)
    return dict(accuracy=accuracy_score(y, yhat), precision=precision_score(y, yhat, zero_division=0),
                recall=recall_score(y, yhat, zero_division=0), f1=f1_score(y, yhat, zero_division=0),
                roc_auc=roc_auc_score(y, p), brier=brier_score_loss(y, p), log_loss=log_loss(y, p),
                confusion=confusion_matrix(y, yhat, labels=[0, 1]).tolist(),
                fpr=fpr.tolist(), tpr=tpr.tolist(), n=int(len(y)))


def calibration_points(y, p, bins=5):
    q = pd.qcut(p, bins, duplicates="drop")
    df = pd.DataFrame({"y": y, "p": p, "bin": q})
    g = df.groupby("bin", observed=True).agg(mean_pred=("p", "mean"), frac_pos=("y", "mean"), n=("y", "size"))
    return g.reset_index(drop=True)


def choose_C(tab, feats, grid=(0.01, 0.1, 1.0, 10.0)):
    """Expanding-window chronological CV over the last 3 training seasons (log-loss)."""
    res = {}
    for C in grid:
        losses = []
        for val_season in (TRAIN_END_SEASON - 2, TRAIN_END_SEASON - 1, TRAIN_END_SEASON):
            tr, va = tab[tab.season < val_season], tab[tab.season == val_season]
            Xt, yt = augment(tr[feats].values, tr.y.values)
            mdl = make_lr(C).fit(Xt, yt)
            losses.append(log_loss(va.y, predict_sym(mdl, va[feats].values)))
        res[C] = float(np.mean(losses))
    return min(res, key=res.get), res


def add_xi_features(tab):
    """Merge leakage-free playing-XI strength (prior ratings of the XI) into the feature table."""
    from .players import build_player_match, build_xi_table
    xi, pstate = build_xi_table(build_player_match())
    for side in ("a", "b"):
        x = xi.rename(columns={"team": f"team_{side}", "xi_bat": f"xb_{side}", "xi_bowl": f"xw_{side}"})
        tab = tab.merge(x, on=["match_id", f"team_{side}"], how="left")
    tab["xi_bat_diff"] = (tab.xb_a - tab.xb_b) / 10.0
    tab["xi_bowl_diff"] = (tab.xw_a - tab.xw_b) / 10.0
    return tab.drop(columns=["xb_a", "xb_b", "xw_a", "xw_b"]), pstate


def train_all(save=True):
    tab, state = build_feature_table()
    tab, pstate = add_xi_features(tab)
    train, test = tab[tab.season <= TRAIN_END_SEASON], tab[tab.season > TRAIN_END_SEASON]
    bundle = dict(trained_on=f"seasons <= {TRAIN_END_SEASON}", tested_on=f"seasons > {TRAIN_END_SEASON}",
                  n_train=len(train), n_test=len(test), results={}, models={}, final={}, importance={},
                  calib={}, cv={}, test_preds={}, feature_labels=FEATURE_LABELS)
    # inner validation block for Platt calibration of the random forest
    fit_part = train[train.season <= TRAIN_END_SEASON - 2]
    cal_part = train[train.season > TRAIN_END_SEASON - 2]
    for variant, feats in VARIANTS.items():
        Xtr, ytr = augment(train[feats].values, train.y.values)
        Xte, yte = test[feats].values, test.y.values
        C, cvres = choose_C(tab[tab.season <= TRAIN_END_SEASON], feats)
        lr = make_lr(C).fit(Xtr, ytr)
        rf = make_rf().fit(Xtr, ytr)
        # calibrated RF: fit on older seasons, Platt-calibrate on the newest training seasons
        rf_c = make_rf().fit(*augment(fit_part[feats].values, fit_part.y.values))
        cal = CalibratedClassifierCV(FrozenEstimator(rf_c), method="sigmoid").fit(
            *augment(cal_part[feats].values, cal_part.y.values))
        mods = {"Logistic Regression": lr, "Random Forest": rf, "Random Forest + Platt calibration": cal}
        preds = {k: predict_sym(m_, Xte) for k, m_ in mods.items()}
        # baselines (no learning): coin flip and "higher Elo wins"
        elo_p = 1 / (1 + 10 ** (-test["elo_diff"].values / 4))       # Elo formula: diff(points)/400, diff stored in units of 100
        preds["Baseline: Elo only"] = elo_p
        # Theoretical coin-flip reference (p=0.5 for every match): no learning at all
        base = {"Baseline: coin flip (p=0.5)": dict(accuracy=0.5, precision=np.nan, recall=np.nan, f1=np.nan,
                roc_auc=0.5, brier=0.25, log_loss=float(np.log(2)), confusion=None, fpr=[0, 1], tpr=[0, 1],
                n=int(len(yte)))}
        res = {k: metrics(yte, p) for k, p in preds.items()}
        res.update(base)
        # permutation importance of the LR on the test block (log-loss increase)
        pi = permutation_importance(lr, Xte, yte, scoring="neg_log_loss", n_repeats=30, random_state=0)
        bundle["results"][variant] = res
        bundle["models"][variant] = mods
        bundle["cv"][variant] = dict(best_C=C, log_loss_by_C=cvres)
        bundle["calib"][variant] = {k: calibration_points(yte, p).to_dict("list") for k, p in preds.items()
                                    if not k.startswith("Baseline")}
        bundle["importance"][variant] = dict(
            lr_coef=dict(zip(feats, lr[-1].coef_[0])),
            rf_importance=dict(zip(feats, rf.feature_importances_)),
            perm_mean=dict(zip(feats, pi.importances_mean)), perm_std=dict(zip(feats, pi.importances_std)))
        bundle["test_preds"][variant] = test[["match_id", "date", "season", "team_a", "team_b", "venue", "winner"]].assign(
            y=yte, **{f"p_{k}": p for k, p in preds.items()})
        # deployed model = best-C LR refit on ALL decided matches (more data for the live app)
        Xall, yall = augment(tab[feats].values, tab.y.values)
        bundle["final"][variant] = make_lr(C).fit(Xall, yall)
    bundle["state"] = state
    bundle["player_state"] = pstate
    bundle["feature_table"] = tab
    bundle["data_through"] = str(tab.date.max().date())
    if save:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, BUNDLE_PATH, compress=3)
    return bundle


def get_bundle():
    """Load the saved bundle; (re)train if it is missing or unreadable."""
    try:
        if BUNDLE_PATH.exists():
            return joblib.load(BUNDLE_PATH)
    except Exception:
        pass
    return train_all()


def predict_match(bundle, team1, team2, venue, toss_winner=None, toss_decision=None, xi1=None, xi2=None):
    """Predict P(team1 wins). 'post' model if toss info is given; 'xi' model if toss info AND both XIs are given."""
    if team1 == team2:
        raise ValueError("Choose two different teams.")
    state = bundle["state"]
    variant = "post" if toss_winner and toss_decision else "pre"
    if variant == "post" and xi1 and xi2:
        variant = "xi"
    feats = VARIANTS[variant]
    f = state.features(team1, team2, venue, toss_winner, toss_decision)  # team1 plays the role of 'A'
    if variant == "xi":
        ps = bundle["player_state"]
        (b1, w1), (b2, w2) = ps.xi_strength(xi1), ps.xi_strength(xi2)
        f["xi_bat_diff"], f["xi_bowl_diff"] = (b1 - b2) / 10.0, (w1 - w2) / 10.0
    x = np.array([[f[k] for k in feats]])
    mdl = bundle["final"][variant]
    p1 = float(predict_sym(mdl, x)[0])
    xs = mdl[0].transform(x)[0]
    contrib = dict(zip(feats, xs * mdl[-1].coef_[0]))     # log-odds contribution of each feature
    return dict(variant=variant, p_team1=p1, p_team2=1 - p1, features=f, contributions=contrib,
                winner=team1 if p1 >= 0.5 else team2)


def team_context(bundle, team1, team2, venue):
    """Plain historical facts shown next to a prediction."""
    s = bundle["state"]
    key = tuple(sorted((team1, team2)))
    h = s.h2h[key]
    out = dict(h2h={team1: h[team1], team2: h[team2]},
               elo={team1: s.elo[team1], team2: s.elo[team2]},
               overall={t: (s.w[t], s.n[t]) for t in (team1, team2)},
               last5={t: (sum(s.last5[t]), len(s.last5[t])) for t in (team1, team2)},
               venue={t: tuple(s.venue[(t, venue)]) for t in (team1, team2)},
               bat_first={t: tuple(s.bat1[t]) for t in (team1, team2)},
               chasing={t: tuple(s.chase[t]) for t in (team1, team2)})
    return out


if __name__ == "__main__":
    b = train_all()
    for v in VARIANTS:
        print(v, b["cv"][v]["best_C"])
        for k, r in b["results"][v].items():
            print(f"  {k:36s} acc={r['accuracy']:.3f} auc={r['roc_auc']:.3f} brier={r['brier']:.3f} ll={r['log_loss']:.3f}")
