"""Correlation and regression on IPL data. Pure functions, no Streamlit."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def covariance(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(((x - x.mean()) * (y - y.mean())).sum() / (len(x) - 1))   # sample covariance


def pearson_manual(x, y):
    return covariance(x, y) / (np.std(x, ddof=1) * np.std(y, ddof=1))      # r = cov / (sx sy)


def corr_summary(x, y):
    r, p = stats.pearsonr(x, y)
    rho, p2 = stats.spearmanr(x, y)
    return dict(covariance=covariance(x, y), pearson_manual=pearson_manual(x, y), pearson=r, pearson_p=p,
                spearman=rho, spearman_p=p2, r_squared=r ** 2)


def add_opponent_conceded(inn):
    opp = inn[["match_id", "innings", "runs", "wickets"]].assign(innings=3 - inn.innings).rename(
        columns={"runs": "opp_runs", "wickets": "opp_wickets"})
    out = inn.merge(opp, on=["match_id", "innings"], how="left")
    out["wickets_taken"] = out["opp_wickets"]
    out["runs_conceded"] = out["opp_runs"]
    return out


def simple_ols(x, y):
    x = pd.Series(np.asarray(x, float), name="x")
    y = pd.Series(np.asarray(y, float), name="y")
    return sm.OLS(y, sm.add_constant(x)).fit()      # pandas in -> pandas params/residuals out


def multiple_ols(df, y, xs):
    X = sm.add_constant(df[xs].astype(float))
    return sm.OLS(df[y].astype(float), X).fit()


def residual_diagnostics(res):
    resid = res.resid
    return dict(mean=float(np.mean(resid)), std=float(np.std(resid, ddof=1)),
                shapiro_p=float(stats.shapiro(resid[:5000]).pvalue),
                durbin_watson=float(sm.stats.durbin_watson(resid)),
                breusch_pagan_p=float(sm.stats.diagnostic.het_breuschpagan(resid, res.model.exog)[1]))


def prematch_regression_table(inn):
    """Expanding (past-only) averages used to predict a first-innings score BEFORE the match."""
    t = inn[(inn.innings == 1) & (inn.dls == 0)].sort_values(["date", "match_id"]).copy()
    allinn = inn[inn.dls == 0].sort_values(["date", "match_id"])
    g = allinn.assign(c=1)

    def prior_mean(df, key, col="runs"):
        s = df.groupby(key)[col].transform(lambda z: z.shift(1).expanding().mean())
        return s

    # computed over ALL innings of that key in date order, then shifted => only earlier matches
    g["venue_prior"] = prior_mean(g, "venue")
    g["bat_prior"] = prior_mean(g, "batting_team")
    opp_prior = g.groupby("bowling_team")["runs"].transform(lambda z: z.shift(1).expanding().mean())
    g["bowl_prior"] = opp_prior
    t = t.merge(g[["match_id", "innings", "venue_prior", "bat_prior", "bowl_prior"]], on=["match_id", "innings"])
    t["year_trend"] = t.season - 2008
    return t.dropna(subset=["venue_prior", "bat_prior", "bowl_prior"])


def chronological_regression(t, feats, split_season=2024):
    tr, te = t[t.season <= split_season], t[t.season > split_season]
    mdl = LinearRegression().fit(tr[feats], tr.runs)
    pred = mdl.predict(te[feats])
    base = np.full(len(te), tr.runs.mean())
    m = lambda y, p: dict(R2=r2_score(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))), MAE=mean_absolute_error(y, p))
    return mdl, te.assign(pred=pred, resid=te.runs - pred), m(te.runs, pred), m(te.runs, base)
