"""Descriptive statistics on IPL innings totals. Pure functions, no Streamlit."""
import numpy as np
import pandas as pd
from scipy import stats


def population_sample(x, n=50, seed=42):
    """Population = every innings; sample = n innings drawn at random without replacement."""
    x = pd.Series(x).dropna()
    s = x.sample(n, random_state=seed)
    return dict(pop_n=len(x), pop_mean=x.mean(), pop_std=x.std(ddof=0),
                sample_n=n, sample_mean=s.mean(), sample_std=s.std(ddof=1), sample=s)


def central_tendency(x):
    x = pd.Series(x).dropna()
    vals, counts = np.unique(x.astype(int), return_counts=True)
    return dict(mean=x.mean(), median=x.median(), mode=int(vals[counts.argmax()]),
                mode_count=int(counts.max()))


def dispersion(x):
    x = pd.Series(x).dropna()
    q1, q3 = x.quantile(.25), x.quantile(.75)
    return dict(min=x.min(), max=x.max(), range=x.max() - x.min(),
                var_pop=x.var(ddof=0), var_sample=x.var(ddof=1),
                std_pop=x.std(ddof=0), std_sample=x.std(ddof=1),
                q1=q1, q3=q3, iqr=q3 - q1, cv=x.std(ddof=1) / x.mean())


def shape(x):
    x = pd.Series(x).dropna()
    return dict(skewness=stats.skew(x), excess_kurtosis=stats.kurtosis(x),
                normaltest_p=stats.normaltest(x).pvalue)


def zscores(x):
    x = pd.Series(x).dropna()
    return (x - x.mean()) / x.std(ddof=0)       # z = (x - mu) / sigma


def empirical_rule(x):
    z = zscores(x).abs()
    return {k: float((z <= k).mean()) for k in (1, 2, 3)}   # normal theory: .683, .954, .997


def outliers_iqr(df, col="runs", k=1.5):
    q1, q3 = df[col].quantile([.25, .75])
    lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    return lo, hi, df[(df[col] < lo) | (df[col] > hi)]


def outliers_z(df, col="runs", thr=3):
    z = zscores(df[col])
    return df.loc[z.abs() > thr]
