"""Empirical laws of sequence frequencies: Zipf (rank-frequency), Clauset tail, Zipf-Mandelbrot, Heaps.

Notation: counts = frequency of each distinct type (order irrelevant).
  alpha (Zipf)  : f(r) ~ r^-alpha on the rank-frequency curve (OLS on the top r_fit ranks, descriptive)
  tau (Clauset) : P(f) ~ f^-tau, tail of the frequency distribution (MLE with xmin); tau ~ 1 + 1/alpha
  beta (Heaps)  : V(n) ~ K n^beta, number of distinct types among n tokens
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln


def _sorted_counts(counts) -> np.ndarray:
    c = np.asarray(counts, dtype=np.float64)
    c = c[c > 0]
    return np.sort(c)[::-1]


def zipf_ols(counts, r_fit: int = 100) -> dict:
    """OLS slope of log f on log r over the top r_fit ranks (alpha = -slope)."""
    f = _sorted_counts(counts)[:r_fit]
    r = np.arange(1, f.size + 1, dtype=np.float64)
    x, y = np.log(r), np.log(f)
    X = np.c_[np.ones_like(x), x]
    beta, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(f.size - 2, 1)
    s2 = (resid @ resid) / dof
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.sqrt(s2 / ((x - x.mean()) ** 2).sum())
        r2 = 1 - (resid @ resid) / ((y - y.mean()) ** 2).sum()
    return {"alpha": float(-beta[1]), "se": float(se), "r2": float(r2), "n_ranks": int(f.size)}


def clauset(counts, min_tail: int = 50) -> dict:
    """Clauset-Shalizi-Newman discrete power-law tail fit with xmin, plus LR test vs lognormal.

    The xmin search is bounded so that at least `min_tail` observations remain in the tail.
    """
    import powerlaw

    x = np.asarray(counts, dtype=np.float64)
    x = x[x > 0]
    out = {"tau": np.nan, "sigma": np.nan, "xmin": np.nan, "n_tail": 0, "R_ln": np.nan, "p_ln": np.nan}
    if x.size < min_tail:
        return out
    hi = np.sort(x)[::-1][min_tail - 1]
    lo = x.min()
    xmin = (lo, hi) if hi > lo else lo
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        fit = powerlaw.Fit(x, discrete=True, xmin=xmin, verbose=0)
        R, p = fit.distribution_compare("power_law", "lognormal", normalized_ratio=True)
    pl = fit.power_law
    se = getattr(pl, "standard_err", None)
    out.update(tau=float(pl.alpha), sigma=float(se if se is not None else pl.sigma), xmin=float(pl.xmin),
               n_tail=int((x >= fit.power_law.xmin).sum()), R_ln=float(R), p_ln=float(p))
    return out


def _zm_negll(params, f, r, fit_b):
    a = params[0]
    b = params[1] if fit_b else 0.0
    logw = -a * np.log(r + b)
    m = logw.max()
    logZ = m + np.log(np.exp(logw - m).sum())
    return -(f * (logw - logZ)).sum()


def zipf_mandelbrot(counts, fit_b: bool = True, with_se: bool = True) -> dict:
    """Multinomial MLE of f(r) ~ (r + b)^-alpha over the observed types ranked by frequency.
    With fit_b=False this is the pure Zipf model (b = 0). SEs from a numerical Hessian (optional)."""
    f = _sorted_counts(counts)
    r = np.arange(1, f.size + 1, dtype=np.float64)
    x0 = [1.0, 1.0] if fit_b else [1.0]
    bounds = [(0.01, 6.0), (0.0, 1e4)] if fit_b else [(0.01, 6.0)]
    res = minimize(_zm_negll, x0, args=(f, r, fit_b), method="L-BFGS-B", bounds=bounds)
    p = res.x
    se = np.full(p.size, np.nan)
    if with_se:
        H = _num_hessian(lambda q: _zm_negll(q, f, r, fit_b), p)
        try:
            se = np.sqrt(np.clip(np.diag(np.linalg.inv(H)), 0, None))
        except np.linalg.LinAlgError:
            pass
    ll = -res.fun
    k = p.size
    return {"alpha": float(p[0]), "b": float(p[1]) if fit_b else 0.0,
            "se_alpha": float(se[0]), "se_b": float(se[1]) if fit_b else 0.0,
            "loglik": float(ll), "aic": float(2 * k - 2 * ll), "n_types": int(f.size), "n_tokens": int(f.sum())}


def _num_hessian(fun, x, eps: float = 1e-4) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    H = np.empty((n, n))
    h = eps * np.maximum(1.0, np.abs(x))
    for i in range(n):
        for j in range(n):
            ei, ej = np.zeros(n), np.zeros(n)
            ei[i], ej[j] = h[i], h[j]
            H[i, j] = (fun(x + ei + ej) - fun(x + ei - ej) - fun(x - ei + ej) + fun(x - ei - ej)) / (4 * h[i] * h[j])
    return H


def rarefaction(counts, n_grid) -> np.ndarray:
    """Exact expected number of distinct types in a random subsample of n tokens (no replacement):
    E[V(n)] = sum_s [1 - C(N - f_s, n) / C(N, n)]. Equals the mean of V(n) over random orderings."""
    f = np.asarray(counts, dtype=np.float64)
    f = f[f > 0]
    N = f.sum()
    out = []
    for n in np.asarray(n_grid, dtype=np.float64):
        if n >= N:
            out.append(float(f.size))
            continue
        a = N - f  # remaining tokens when type s is excluded
        ok = a >= n
        logratio = np.full(f.size, -np.inf)
        logratio[ok] = (gammaln(a[ok] + 1) - gammaln(a[ok] - n + 1)) - (gammaln(N + 1) - gammaln(N - n + 1))
        out.append(float((1.0 - np.exp(logratio)).sum()))
    return np.asarray(out)


def heaps_perm(ids, n_grid, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    """V(n) for n_perm random orderings of the token sequence. Returns (n_perm, len(n_grid))."""
    ids = np.asarray(ids)
    n_grid = np.asarray(n_grid)
    out = np.empty((n_perm, n_grid.size))
    for i in range(n_perm):
        perm = ids[rng.permutation(ids.size)]
        _, first = np.unique(perm, return_index=True)
        first.sort()
        out[i] = np.searchsorted(first, n_grid, side="left")
    return out


def heaps_fit(n, V, n_min: float = 1000) -> dict:
    """OLS of log V on log n over n >= n_min: V = K n^beta."""
    n, V = np.asarray(n, float), np.asarray(V, float)
    sel = (n >= n_min) & (V > 0)
    if sel.sum() < 2:
        return {"beta": np.nan, "K": np.nan, "se": np.nan, "n_points": int(sel.sum())}
    x, y = np.log(n[sel]), np.log(V[sel])
    X = np.c_[np.ones_like(x), x]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    dof = max(sel.sum() - 2, 1)
    se = np.sqrt((resid @ resid) / dof / ((x - x.mean()) ** 2).sum()) if sel.sum() > 2 else np.nan
    return {"beta": float(coef[1]), "K": float(np.exp(coef[0])), "se": float(se), "n_points": int(sel.sum())}
