"""Linear algebra on small IPL feature matrices. Pure functions, no Streamlit."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

FEATURES = ["avg_score", "avg_conceded", "run_rate", "sixes_pm", "boundary_pct", "dot_pct", "win_pct"]


def team_season_matrix(innings, min_matches=10):
    """One row per team-season: attack/defence/style/win% features (real data)."""
    i = innings[innings.dls == 0].copy()
    opp = i[["match_id", "innings", "runs"]].assign(innings=3 - i.innings).rename(columns={"runs": "conceded"})
    i = i.merge(opp, on=["match_id", "innings"], how="left")
    g = i.groupby(["season", "batting_team"]).agg(
        matches=("runs", "size"), avg_score=("runs", "mean"), avg_conceded=("conceded", "mean"),
        run_rate=("run_rate", "mean"), sixes_pm=("sixes", "mean"), boundary_pct=("boundary_pct", "mean"),
        dot_pct=("dot_pct", "mean"), win_pct=("won", "mean")).reset_index()
    g["win_pct"] *= 100
    g = g[g.matches >= min_matches]
    g["label"] = g.batting_team.str.split().str[0] + " " + g.season.astype(str)
    return g.reset_index(drop=True)


def standardize(X):
    return StandardScaler().fit_transform(X)       # z = (x - mean) / std for every column


def manual_pca(Z):
    """PCA by eigen-decomposition of the covariance matrix of STANDARDISED data."""
    C = np.cov(Z, rowvar=False)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    return C, vals, vecs, Z @ vecs


def sklearn_pca(Z, k=2):
    p = PCA(n_components=k).fit(Z)
    return p, p.transform(Z)


def svd(Z):
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    return U, S, Vt


def low_rank(U, S, Vt, k):
    return U[:, :k] @ np.diag(S[:k]) @ Vt[:k]


def cosine_matrix(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / n
    return Xn @ Xn.T                              # cos(theta) = a.b / (|a||b|)


def norms(v):
    return dict(L1=np.linalg.norm(v, 1), L2=np.linalg.norm(v, 2), Linf=np.linalg.norm(v, np.inf))
