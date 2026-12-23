"""Resampling inference helpers shared by P1-P3.

Year-level inference (P1/P2): the unit of resampling is the year. Per-year estimates are averages
over subsamples of a fixed size N drawn without replacement, so duplicating a *year* in a bootstrap
replicate cannot bias a within-year diversity statistic.
"""
from __future__ import annotations

import itertools
from typing import Callable

import numpy as np


def year_boot_diff(X_pre: np.ndarray, X_post: np.ndarray, n_boot: int,
                   rng: np.random.Generator, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified bootstrap over years of mean(post) - mean(pre).

    X_pre: (n_pre, ...) per-year estimates; X_post: (n_post, ...). Returns (delta, lo, hi).
    """
    X_pre, X_post = np.asarray(X_pre, float), np.asarray(X_post, float)
    delta = X_post.mean(0) - X_pre.mean(0)
    ip = rng.integers(0, len(X_pre), size=(n_boot, len(X_pre)))
    iq = rng.integers(0, len(X_post), size=(n_boot, len(X_post)))
    boots = X_post[iq].mean(1) - X_pre[ip].mean(1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return delta, lo, hi


def year_perm_p(X_pre: np.ndarray, X_post: np.ndarray) -> np.ndarray:
    """Exact two-sided permutation p-value of mean(post) - mean(pre) over all year relabelings."""
    X_pre, X_post = np.asarray(X_pre, float), np.asarray(X_post, float)
    pooled = np.concatenate([X_pre, X_post])
    n, n_pre, n_post = len(pooled), len(X_pre), len(X_post)
    total = pooled.sum(0)
    obs = X_post.mean(0) - X_pre.mean(0)
    combos = np.array(list(itertools.combinations(range(n), n_pre)))
    pre_sum = pooled[combos].sum(1)  # (C, ...)
    D = (total - pre_sum) / n_post - pre_sum / n_pre
    return (np.abs(D) >= np.abs(obs) - 1e-12).mean(0)


def n_relabelings(n_pre: int, n_post: int) -> int:
    from math import comb

    return comb(n_pre + n_post, n_pre)


def perm_test(x: np.ndarray, labels: np.ndarray, n_perm: int, rng: np.random.Generator,
              stat: Callable[[np.ndarray, np.ndarray], float] | None = None) -> tuple[float, float]:
    """Monte-Carlo two-sided permutation test. Default stat: mean(label 1) - mean(label 0).
    Returns (observed, p) with p = (b + 1) / (n_perm + 1)."""
    x, labels = np.asarray(x), np.asarray(labels).astype(bool)
    stat = stat or (lambda v, l: v[l].mean() - v[~l].mean())
    obs = stat(x, labels)
    b = 0
    for _ in range(n_perm):
        if abs(stat(x, rng.permutation(labels))) >= abs(obs) - 1e-12:
            b += 1
    return float(obs), (b + 1) / (n_perm + 1)


def wilson(k, n, z: float = 1.959964) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for a binomial proportion (vectorised)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return centre - half, centre + half


def holm(p) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(p, float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
