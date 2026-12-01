"""Inferential statistics on IPL data. Pure functions, no Streamlit."""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.proportion import proportion_confint


# ---------------- Sampling methods ----------------
def sample_simple(df, n, rng):
    return df.sample(n, random_state=int(rng.integers(1e9)))


def sample_systematic(df, n, rng):
    k = len(df) // n
    start = int(rng.integers(0, k))
    return df.iloc[start::k].head(n)


def sample_stratified(df, n, rng, by="season"):
    """Proportional allocation: each season contributes in proportion to its size."""
    frac = n / len(df)
    return df.groupby(by, group_keys=False).apply(
        lambda g: g.sample(max(1, round(len(g) * frac)), random_state=int(rng.integers(1e9))))


def sample_cluster(df, n, rng, by="venue"):
    """Randomly choose whole venues until we have ~n innings."""
    venues = rng.permutation(df[by].unique())
    parts, total = [], 0
    for v in venues:
        g = df[df[by] == v]
        parts.append(g)
        total += len(g)
        if total >= n:
            break
    return pd.concat(parts)


def compare_sampling_methods(df, col="runs", n=60, reps=300, seed=1):
    rng = np.random.default_rng(seed)
    fns = {"Simple random": sample_simple, "Systematic": sample_systematic,
           "Stratified (by season)": sample_stratified, "Cluster (by venue)": sample_cluster}
    mu = df[col].mean()
    out = []
    for name, fn in fns.items():
        means = np.array([fn(df, n, rng)[col].mean() for _ in range(reps)])
        out.append(dict(method=name, mean_of_estimates=means.mean(), bias=means.mean() - mu,
                        std_error=means.std(ddof=1), rmse=np.sqrt(np.mean((means - mu) ** 2))))
    return pd.DataFrame(out), mu


# ---------------- Sampling distribution, SE, CLT ----------------
def sampling_distribution(values, n, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    means = rng.choice(v, size=(reps, n), replace=True).mean(axis=1)
    return means


def standard_error_table(values, ns=(5, 10, 30, 100), reps=2000):
    v = np.asarray(values, dtype=float)
    sigma = v.std(ddof=0)
    rows = []
    for n in ns:
        m = sampling_distribution(v, n, reps)
        rows.append(dict(n=n, theoretical_SE=sigma / np.sqrt(n), simulated_SE=m.std(ddof=1)))   # SE = sigma/sqrt(n)
    return pd.DataFrame(rows)


def clt_demo(values, ns=(1, 5, 30, 100), reps=3000):
    """Sampling distributions of the mean for several n from a skewed population."""
    return {n: sampling_distribution(values, n, reps) for n in ns}


# ---------------- Confidence intervals ----------------
def mean_ci(x, conf=0.95):
    x = np.asarray(x, float)
    n, m, s = len(x), x.mean(), x.std(ddof=1)
    se = s / np.sqrt(n)
    tcrit = stats.t.ppf((1 + conf) / 2, n - 1)
    moe = tcrit * se                            # margin of error = t* x SE
    return dict(n=n, mean=m, sd=s, se=se, t_crit=tcrit, moe=moe, low=m - moe, high=m + moe)


def prop_ci(successes, n, conf=0.95):
    lo, hi = proportion_confint(successes, n, alpha=1 - conf, method="wilson")
    p = successes / n
    return dict(p=p, low=lo, high=hi, moe=(hi - lo) / 2)


def ci_coverage(values, n=30, conf=0.95, reps=500, seed=3):
    """Draw many samples; fraction of CIs that contain the true mean (should be ~conf)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    mu = v.mean()
    rows = []
    for _ in range(reps):
        c = mean_ci(rng.choice(v, n, replace=False), conf)
        rows.append((c["low"], c["high"], c["low"] <= mu <= c["high"]))
    return pd.DataFrame(rows, columns=["low", "high", "covers"]), mu


# ---------------- Hypothesis tests ----------------
def one_sample_t(x, mu0, alt="two-sided"):
    r = stats.ttest_1samp(x, mu0, alternative=alt)
    return dict(t=r.statistic, p=r.pvalue, df=len(x) - 1, mean=float(np.mean(x)))


def welch_t(a, b, alt="two-sided"):
    r = stats.ttest_ind(a, b, equal_var=False, alternative=alt)
    pooled = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return dict(t=r.statistic, p=r.pvalue, mean_a=float(np.mean(a)), mean_b=float(np.mean(b)),
                cohen_d=(np.mean(a) - np.mean(b)) / pooled)


def paired_t(a, b):
    r = stats.ttest_rel(a, b)
    return dict(t=r.statistic, p=r.pvalue, mean_diff=float(np.mean(np.asarray(a) - np.asarray(b))))


def binomial_toss(m):
    """H0: the toss winner wins the match with probability 0.5."""
    k, n = int(m.toss_winner_won.sum()), len(m)
    return dict(k=k, n=n, p_hat=k / n, p=stats.binomtest(k, n, 0.5).pvalue)


def chi2_toss_decision(m):
    tab = pd.crosstab(m.toss_decision, m.toss_winner_won)
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    return tab, dict(chi2=chi2, p=p, dof=dof)


# ---------------- Type I / Type II errors and power ----------------
def type1_simulation(values, n=30, alpha=0.05, reps=2000, seed=5):
    """Both samples come from the SAME population => H0 true. Rejection rate estimates alpha."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    rej = sum(stats.ttest_ind(rng.choice(v, n), rng.choice(v, n), equal_var=False).pvalue < alpha
              for _ in range(reps))
    return rej / reps


def type2_simulation(values, shift, n=30, alpha=0.05, reps=2000, seed=6):
    """Second population = first + shift (H0 false). Failing to reject = Type II error."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    rej = sum(stats.ttest_ind(rng.choice(v, n), rng.choice(v, n) + shift, equal_var=False).pvalue < alpha
              for _ in range(reps))
    power = rej / reps
    return dict(power=power, beta=1 - power)


def power_curve(sd, effect_runs, ns, alpha=0.05):
    d = effect_runs / sd
    pw = TTestIndPower()
    return pd.DataFrame({"n_per_group": ns, "power": [pw.power(d, n, alpha) for n in ns]}), d


def required_n(sd, effect_runs, power=0.8, alpha=0.05):
    return TTestIndPower().solve_power(effect_runs / sd, power=power, alpha=alpha)


# ---------------- Sampling bias ----------------
def sampling_bias_demo(df, col="runs"):
    """Compare a convenience sample (one ground / one era / high-scoring only) with the population."""
    pop = df[col]
    vc = df.venue.value_counts()
    big = vc.index[0]
    samples = {"Population (all innings)": pop,
               f"Only {big}": df[df.venue == big][col],
               "Only 2008-2010 (early era)": df[df.season <= 2010][col],
               "Only 2022+ (recent era)": df[df.season >= 2022][col],
               "Only first-innings (selection)": df[df.innings == 1][col]}
    rows = []
    for k, s in samples.items():
        c = mean_ci(s)
        rows.append(dict(sample=k, n=c["n"], mean=c["mean"], ci_low=c["low"], ci_high=c["high"],
                         contains_pop_mean=bool(c["low"] <= pop.mean() <= c["high"])))
    return pd.DataFrame(rows)


def phase_rate_pairs(deliveries):
    """Runs per over in the Powerplay (overs 1-6) vs Death (overs 16-20) of the SAME innings (paired data)."""
    d = deliveries[deliveries.is_super_over == 0]
    full = d.groupby(["match_id", "innings"]).over.max()
    full = full[full >= 19].index
    d = d.set_index(["match_id", "innings"]).loc[full].reset_index()
    pp = d[d.over <= 5].groupby(["match_id", "innings"]).total_runs.sum() / 6
    dth = d[d.over >= 15].groupby(["match_id", "innings"]).total_runs.sum() / 5
    return pd.DataFrame({"powerplay_rpo": pp, "death_rpo": dth}).dropna().reset_index()
