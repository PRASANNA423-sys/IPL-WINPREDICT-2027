"""Probability for ML, computed from IPL data. Pure functions, no Streamlit."""
import math

import numpy as np
import pandas as pd
from scipy import stats


# ---------------- Events on decided matches ----------------
def event_masks(m):
    """Boolean events defined on decided matches (one row per match)."""
    return {"A: toss winner wins": m.toss_winner_won == 1,
            "B: chasing team wins": m.bat_first_won == 0,
            "C: bat-first team wins": m.bat_first_won == 1,
            "D: 1st innings >= 180": m.score1 >= 180}


def prob(mask):
    return float(mask.mean())          # P(E) = favourable matches / all matches


def addition_rule(a, b):
    """P(A u B) = P(A) + P(B) - P(A n B), checked against direct counting."""
    return dict(pA=prob(a), pB=prob(b), pAB=prob(a & b), by_rule=prob(a) + prob(b) - prob(a & b),
                direct=prob(a | b))


def independence_check(a, b):
    """Independent iff P(A n B) = P(A) P(B). Chi-square test of independence."""
    tab = pd.crosstab(a, b)
    chi2, p, _, _ = stats.chi2_contingency(tab)
    return dict(pAB=prob(a & b), pA_pB=prob(a) * prob(b), chi2_p=p)


def conditional(a, given):
    """P(A | G) = P(A n G) / P(G)."""
    return float((a & given).sum() / given.sum())


def team_win_prob(m):
    games = pd.concat([m[["team1", "winner"]].rename(columns={"team1": "team"}),
                       m[["team2", "winner"]].rename(columns={"team2": "team"})])
    g = games.assign(win=games.team == games.winner).groupby("team").win.agg(["mean", "sum", "count"])
    return g.rename(columns={"mean": "P(win)", "sum": "wins", "count": "matches"}).sort_values("P(win)", ascending=False)


def bayes(prior, like_given_h, like_given_not_h):
    """P(H|E) = P(E|H) P(H) / [P(E|H) P(H) + P(E|~H) P(~H)]  (denominator = total probability)."""
    evidence = like_given_h * prior + like_given_not_h * (1 - prior)
    return dict(prior=prior, likelihood=like_given_h, evidence=evidence,
                posterior=like_given_h * prior / evidence)


def bayes_score_example(innings, threshold=180):
    """H = 'team wins'; E = 'team scored >= threshold' (all innings, decided matches)."""
    i = innings.dropna(subset=["won"])
    h = i.won == 1
    e = i.runs >= threshold
    r = bayes(h.mean(), float(e[h].mean()), float(e[~h].mean()))
    r["direct_check"] = float(h[e].mean())
    r["n_evidence"] = int(e.sum())
    return r


def beta_update(wins_by_season, a0=1, b0=1):
    """Prior Beta(1,1) -> posterior after each season's (wins, losses) (conjugate Beta-Binomial)."""
    a, b, rows = a0, b0, []
    for season, (w, l) in wins_by_season.items():
        a, b = a + w, b + l
        lo, hi = stats.beta.ppf([.05, .95], a, b)
        rows.append(dict(season=season, posterior_mean=a / (a + b), low90=lo, high90=hi))
    return pd.DataFrame(rows)


# ---------------- Random variables / distributions ----------------
def pmf_table(x):
    """Empirical PMF of a discrete random variable, with E[X] and Var(X)."""
    p = x.value_counts(normalize=True).sort_index()
    xs = np.asarray(p.index, dtype=float)
    ex = float((xs * p.values).sum())                            # E[X] = sum x P(x)
    var = float((((xs - ex) ** 2) * p.values).sum())             # Var = E[(X-E[X])^2]
    return p, ex, var


def normal_fit(x):
    mu, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    return mu, sd


def prob_above(x, threshold):
    mu, sd = normal_fit(x)
    return dict(empirical=float((np.asarray(x) >= threshold).mean()),
                normal_model=float(1 - stats.norm.cdf(threshold, mu, sd)))


def binomial_season(p, n=14, qualify=8):
    k = np.arange(n + 1)
    return dict(k=k, pmf=stats.binom.pmf(k, n, p), cdf=stats.binom.cdf(k, n, p),
                mean=n * p, var=n * p * (1 - p), p_qualify=float(1 - stats.binom.cdf(qualify - 1, n, p)))


def poisson_fit(counts):
    lam = float(np.mean(counts))
    k = np.arange(0, int(max(counts)) + 2)
    obs = pd.Series(counts).value_counts(normalize=True).reindex(k, fill_value=0).values
    return dict(lam=lam, variance=float(np.var(counts, ddof=1)), k=k, observed=obs, poisson=stats.poisson.pmf(k, lam))


def lln_running(values, seed=0):
    """Running mean of a randomly ordered sequence converges to the population mean."""
    v = np.random.default_rng(seed).permutation(np.asarray(values, float))
    return np.cumsum(v) / np.arange(1, len(v) + 1), float(np.mean(values))


# ---------------- Counting ----------------
def counting_examples():
    return {"Ways to choose 11 players from a 15-man squad: C(15,11)": math.comb(15, 11),
            "Batting orders of 11 players: 11!": math.factorial(11),
            "Ordered top-3 batters from 11: P(11,3)": math.perm(11, 3),
            "Distinct pairings of 10 teams: C(10,2)": math.comb(10, 2),
            "Home-and-away fixtures (ordered pairs): P(10,2)": math.perm(10, 2),
            "Choose 4 playoff teams from 10: C(10,4)": math.comb(10, 4)}
