"""Calculus and optimisation with IPL data. Pure functions, no Streamlit."""
import numpy as np
import pandas as pd
from scipy import optimize


def over_by_over_cumulative(deliveries, innings=1):
    """Average cumulative runs after each over (first innings, full 20-over matches, no Super Overs)."""
    d = deliveries[(deliveries.innings == innings) & (deliveries.is_super_over == 0)]
    per = d.groupby(["match_id", "over"]).total_runs.sum().unstack(fill_value=0)
    per = per.reindex(columns=range(20), fill_value=0)     # overs 0..19
    return per.cumsum(axis=1).mean().values


def fit_poly(overs, cum, deg=3):
    return np.poly1d(np.polyfit(overs, cum, deg))


def numeric_derivative(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)          # central difference


def difference_quotient_table(f, x0, hs=(1, .1, .01, .001, 1e-4, 1e-5)):
    """Limit definition: f'(x0) = lim_{h->0} (f(x0+h) - f(x0)) / h."""
    return pd.DataFrame({"h": hs, "(f(x0+h)-f(x0))/h": [(f(x0 + h) - f(x0)) / h for h in hs]})


# ----- two-parameter loss: predict final score y from powerplay runs x (standardised) -----
def mse_loss(params, x, y):
    a, b = params
    return float(np.mean((y - (a + b * x)) ** 2))


def mse_grad(params, x, y):
    """Partial derivatives: dL/da = -2 mean(r), dL/db = -2 mean(r x), r = y - (a + b x)."""
    a, b = params
    r = y - (a + b * x)
    return np.array([-2 * r.mean(), -2 * (r * x).mean()])


def numeric_grad(f, p, h=1e-5):
    p = np.asarray(p, float)
    g = np.zeros_like(p)
    for k in range(len(p)):
        e = np.zeros_like(p)
        e[k] = h
        g[k] = (f(p + e) - f(p - e)) / (2 * h)
    return g


def gradient_descent(x, y, lr=0.1, steps=60, start=(0.0, 0.0)):
    p = np.array(start, float)
    path = [p.copy()]
    for _ in range(steps):
        p = p - lr * mse_grad(p, x, y)        # theta <- theta - lr * grad L
        path.append(p.copy())
        if not np.all(np.isfinite(p)) or np.abs(p).max() > 1e8:
            break
    path = np.array(path)
    losses = [mse_loss(q, x, y) if np.all(np.isfinite(q)) and np.abs(q).max() < 1e8 else np.nan for q in path]
    return path, np.array(losses)


def closed_form(x, y):
    X = np.column_stack([np.ones_like(x), x])
    return np.linalg.lstsq(X, y, rcond=None)[0]


# ----- 1-D optimisation: maximum-likelihood win probability -----
def neg_loglik(p, wins, n):
    return -(wins * np.log(p) + (n - wins) * np.log(1 - p))


def mle_win_prob(wins, n):
    r = optimize.minimize_scalar(neg_loglik, bounds=(1e-6, 1 - 1e-6), args=(wins, n), method="bounded")
    return r.x     # analytic answer: wins / n
