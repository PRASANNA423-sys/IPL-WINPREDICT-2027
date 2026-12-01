"""Supervised classification workflow on IPL data (teaching module). Pure functions, no Streamlit.

Two classification tasks (both BINARY):
  1. 'Chase outcome'  - given the state of the second innings (target, score, wickets, balls left),
                        will the CHASING team win?   (strong signal -> models separate clearly)
  2. 'Pre-match winner' - given only pre-match history, will Team A (alphabetical first) win?
                        (weak signal -> an honest example of a hard classification problem)
Both use a CHRONOLOGICAL split (train: seasons <= 2024, test: 2025-26) so the models are always
tested on matches played after everything they learned from.
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

TRAIN_END = 2024
TASKS = {
    "Chase outcome (in-match state)": dict(
        target="Chasing team wins (1) / loses (0)",
        desc="Each row is one moment of a second innings (sampled at the end of every over). The label is the final result of that match."),
    "Pre-match winner (before the toss)": dict(
        target="Team A wins (1) / Team B wins (0)",
        desc="Each row is one match; features use only information from earlier matches (Elo, win %, form, head-to-head, venue record)."),
}
FEATURE_INFO = {
    "runs_needed": "Runs still needed to win", "balls_left": "Legal balls remaining", "wickets": "Wickets lost by chasing team",
    "rrr": "Required run rate (runs per over)", "crr": "Current run rate", "rrr_minus_crr": "Required minus current run rate",
    "wk_left": "Wickets in hand", "target": "Target set by the first innings", "resources": "(balls left x wickets in hand)/100",
    "elo_diff": "Elo rating difference A-B (/100)", "winpct_diff": "Overall win% difference A-B", "form5_diff": "Last-5-match form A-B",
    "h2h_diff": "Head-to-head rate A vs B minus 0.5", "venue_diff": "Venue win-rate difference A-B"}


def load_task(name):
    """Return dict(df, features, X_train, y_train, X_test, y_test, groups_train, label_col)."""
    if name.startswith("Chase"):
        from .live import FEATS, build_states
        df = build_states().reset_index(drop=True)
        feats, y, grp, season = FEATS, "y", "match_id", "season"
        meta = ["match_id", "season", "overs_done"]
    else:
        from .model import PRE_FEATURES, get_bundle
        df = get_bundle()["feature_table"].reset_index(drop=True)
        feats, y, grp, season = PRE_FEATURES, "y", "match_id", "season"
        meta = ["match_id", "season", "team_a", "team_b"]
    tr, te = df[df[season] <= TRAIN_END], df[df[season] > TRAIN_END]
    return dict(df=df, features=feats, meta=meta, X_train=tr[feats], y_train=tr[y], X_test=te[feats], y_test=te[y],
                groups_train=tr[grp], test_df=te)


def make_models():
    """Five different classifier families (all wrapped so scaling is learned on training data only)."""
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
        "K-Nearest Neighbours (k=25)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25)),
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree (depth 4)": DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=42),
        "Random Forest (200 trees)": RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=10, random_state=42, n_jobs=1),
        "Gradient Boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.06, max_iter=200, random_state=42),
    }


def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    fpr, tpr, _ = roc_curve(y, p)
    return dict(accuracy=accuracy_score(y, yhat), precision=precision_score(y, yhat, zero_division=0),
                recall=recall_score(y, yhat, zero_division=0), f1=f1_score(y, yhat, zero_division=0),
                roc_auc=roc_auc_score(y, p), log_loss=log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), brier=brier_score_loss(y, p),
                confusion=confusion_matrix(y, yhat, labels=[0, 1]), fpr=fpr, tpr=tpr)


def run_all(task_name):
    """Fit every model, cross-validate on TRAIN (grouped by match), evaluate on the chronological TEST set."""
    t = load_task(task_name)
    out = {"task": t, "models": {}, "results": {}}
    cv = GroupKFold(n_splits=5)
    for name, mdl in make_models().items():
        t0 = time.time()
        cvs = cross_val_score(mdl, t["X_train"], t["y_train"], cv=cv, groups=t["groups_train"], scoring="accuracy")
        mdl.fit(t["X_train"], t["y_train"])
        p = mdl.predict_proba(t["X_test"])[:, 1]
        r = metrics(t["y_test"], p)
        r.update(cv_mean=cvs.mean(), cv_std=cvs.std(), train_acc=accuracy_score(t["y_train"], mdl.predict(t["X_train"])),
                 seconds=time.time() - t0, proba=p)
        out["models"][name], out["results"][name] = mdl, r
    base = float(max(t["y_train"].mean(), 1 - t["y_train"].mean()))
    maj = int(t["y_train"].mean() >= .5)
    out["baseline"] = dict(label=maj, accuracy=float((t["y_test"] == maj).mean()), train_share=base)
    return out


def tree_depth_curve(task, depths=range(1, 16)):
    """Overfitting demo: train vs test accuracy as the decision tree gets deeper."""
    rows = []
    for d in depths:
        m = DecisionTreeClassifier(max_depth=d, min_samples_leaf=5, random_state=42).fit(task["X_train"], task["y_train"])
        rows.append(dict(depth=d, train=m.score(task["X_train"], task["y_train"]), test=m.score(task["X_test"], task["y_test"])))
    return pd.DataFrame(rows)


def knn_curve(task, ks=(1, 3, 5, 9, 15, 25, 51, 101)):
    rows = []
    for k in ks:
        m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)).fit(task["X_train"], task["y_train"])
        rows.append(dict(k=k, train=m.score(task["X_train"], task["y_train"]), test=m.score(task["X_test"], task["y_test"])))
    return pd.DataFrame(rows)


def threshold_table(y, p, thresholds=np.arange(0.2, 0.81, 0.1)):
    rows = []
    for th in thresholds:
        m = metrics(y, p, th)
        rows.append(dict(threshold=round(th, 2), accuracy=m["accuracy"], precision=m["precision"], recall=m["recall"], f1=m["f1"]))
    return pd.DataFrame(rows)


def tree_rules(model, features, max_depth=3):
    return export_text(model, feature_names=list(features), max_depth=max_depth)


def importances(model, features, X, y):
    """Model-agnostic permutation importance (drop in accuracy when a column is shuffled)."""
    from sklearn.inspection import permutation_importance
    r = permutation_importance(model, X, y, scoring="accuracy", n_repeats=10, random_state=0)
    return pd.DataFrame({"feature": features, "importance": r.importances_mean, "std": r.importances_std}).sort_values("importance")
