"""Entropy and Jensen-Shannon divergence of canonical move prefixes (bits).

H_MM(S_k) = plug-in entropy + (m_k - 1) / (2 N ln 2)       (Miller-Madow)
H_t(k)    = H_MM(S_k) - H_MM(S_{k-1}),  H(S_0) = 0
c(k)      = #distinct S_{k-1} / N;  c > 0.5 -> 'unreliable'
"""
from __future__ import annotations

import numpy as np

LN2 = np.log(2.0)


def _pos(counts) -> np.ndarray:
    c = np.asarray(counts, dtype=np.float64).ravel()
    return c[c > 0]


def plugin_entropy(counts) -> float:
    c = _pos(counts)
    if c.size == 0:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def miller_madow(counts) -> float:
    c = _pos(counts)
    if c.size == 0:
        return 0.0
    return plugin_entropy(c) + (c.size - 1) / (2.0 * c.sum() * LN2)


def counts_of(ids) -> np.ndarray:
    return np.unique(np.asarray(ids), return_counts=True)[1]


def js_divergence(c1, c2) -> float:
    """JS divergence (bits, in [0, 1]) between two aligned count vectors."""
    p = np.asarray(c1, dtype=np.float64)
    q = np.asarray(c2, dtype=np.float64)
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        nz = a > 0
        return float((a[nz] * np.log2(a[nz] / b[nz])).sum())

    return max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m))


def js_ids(a, b) -> float:
    """JS divergence between the empirical distributions of two ID arrays."""
    a, b = np.asarray(a), np.asarray(b)
    _, inv = np.unique(np.concatenate([a, b]), return_inverse=True)
    inv = inv.ravel()
    m = inv.max() + 1
    return js_divergence(np.bincount(inv[: a.size], minlength=m), np.bincount(inv[a.size:], minlength=m))


def yearly_profiles(P: np.ndarray, years: np.ndarray, year_list, N: int, B: int, seed: int,
                    tag: str = "p1") -> dict[str, np.ndarray]:
    """Depth profiles on B subsamples of size N (without replacement) for each year.

    P: (G, K) prefix IDs; years: (G,) year of each game.
    Returns arrays of shape (Y, B, K+1) for H_mm, H_cond, m, c_prev, c_self (index 0 = depth 0).
    """
    from .config import rng_for

    year_list = list(year_list)
    G, K = P.shape
    out = {key: np.full((len(year_list), B, K + 1), np.nan) for key in ("H_mm", "H_cond", "m", "c_prev", "c_self")}
    for i, y in enumerate(year_list):
        idx = np.flatnonzero(years == y)
        rng = rng_for(seed, tag, "H", N, y)
        for b in range(B):
            prof = depth_profile(P[rng.choice(idx, size=N, replace=False)])
            for key in out:
                out[key][i, b] = prof[key]
    out["years"] = np.asarray(year_list)
    return out


def js_profiles(P: np.ndarray, years: np.ndarray, year_list, pre_years, N: int, B: int, seed: int,
                tag: str = "p1") -> dict[str, np.ndarray]:
    """JS(P_t(S_k) || P_base(S_k)) for each year, plus a noise floor.

    Year sample: N games of year t, without replacement.
    Base: N games from the pre years, year-balanced, without replacement; for a pre year t the base
    excludes t (leave-one-year-out), so the two samples never share games.
    Floor: JS between two disjoint year-balanced base draws of size N from all pre years.
    Returns js, c_self of shape (Y, B, K+1) and floor of shape (B, K+1).
    """
    from .config import rng_for
    from .sample import allocate, draw, year_index

    year_list, pre_years = list(year_list), list(pre_years)
    G, K = P.shape
    idx_by_year = year_index(years)
    js = np.full((len(year_list), B, K + 1), np.nan)
    c_self = np.full((len(year_list), B, K + 1), np.nan)
    for i, y in enumerate(year_list):
        base_years = [p for p in pre_years if p != y]
        alloc = allocate(N, base_years)
        rng = rng_for(seed, tag, "JS", N, y)
        for b in range(B):
            s = draw(idx_by_year[y], N, rng)
            base = np.concatenate([draw(idx_by_year[p], alloc[p], rng) for p in base_years])
            for k in range(1, K + 1):
                js[i, b, k] = js_ids(P[s, k - 1], P[base, k - 1])
                c_self[i, b, k] = np.unique(P[s, k - 1]).size / N
    floor = np.full((B, K + 1), np.nan)
    alloc = allocate(N, pre_years)
    rng = rng_for(seed, tag, "floor", N)
    for b in range(B):
        a_parts, b_parts = [], []
        for p in pre_years:
            d = draw(idx_by_year[p], 2 * alloc[p], rng)
            a_parts.append(d[: alloc[p]])
            b_parts.append(d[alloc[p]:])
        a, bb = np.concatenate(a_parts), np.concatenate(b_parts)
        for k in range(1, K + 1):
            floor[b, k] = js_ids(P[a, k - 1], P[bb, k - 1])
    return {"js": js, "c_self": c_self, "floor": floor, "years": np.asarray(year_list)}


def depth_profile(P_sub: np.ndarray) -> dict[str, np.ndarray]:
    """P_sub: (N, K) prefix IDs of one sample (column k-1 = depth k).

    Returns arrays indexed by k = 1..K (position 0 unused = depth 0):
      H_mm[k], H_cond[k] = H_mm[k] - H_mm[k-1], m[k] distinct S_k, c_prev[k] = m[k-1]/N, c_self[k] = m[k]/N
    """
    P_sub = np.asarray(P_sub)
    N, K = P_sub.shape
    H = np.zeros(K + 1)
    m = np.ones(K + 1, dtype=np.int64)
    for k in range(1, K + 1):
        cnt = counts_of(P_sub[:, k - 1])
        H[k] = miller_madow(cnt)
        m[k] = cnt.size
    H_cond = np.full(K + 1, np.nan)
    H_cond[1:] = H[1:] - H[:-1]
    c_prev = np.full(K + 1, np.nan)
    c_prev[1:] = m[:-1] / N
    return {"H_mm": H, "H_cond": H_cond, "m": m, "c_prev": c_prev, "c_self": m / N}
