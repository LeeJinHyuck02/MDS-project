"""P2a helpers: era-pooled samples of canonical prefixes, Zipf/Heaps statistics, and the exact
year-label permutation test (parallel workers live here so Windows spawn can import them)."""
from __future__ import annotations

import itertools
from .parallel import make_pool

import numpy as np

from .entropy import miller_madow
from .powerlaw_fit import heaps_fit, rarefaction, zipf_mandelbrot, zipf_ols
from .sample import allocate

_G: dict = {}


def group_sample(perms: dict, years: list[int], total: int, r: int) -> np.ndarray:
    """Year-balanced sample of `total` games: the first quota games of the r-th fixed permutation of each year."""
    alloc = allocate(total, list(years))
    return np.concatenate([perms[y][r][: alloc[y]] for y in years])


def sample_stats(cols: np.ndarray, idx: np.ndarray, r_fit: int, n_grid: np.ndarray, n_min: float) -> np.ndarray:
    """cols: (G, len(ks)) prefix IDs for the analysed depths. Returns (len(ks), 3): alpha, beta, c."""
    out = np.empty((cols.shape[1], 3))
    for j in range(cols.shape[1]):
        _, cnt = np.unique(cols[idx, j], return_counts=True)
        out[j, 0] = zipf_ols(cnt, r_fit)["alpha"]
        V = rarefaction(cnt, n_grid)
        out[j, 1] = heaps_fit(n_grid, V, n_min)["beta"]
        out[j, 2] = cnt.size / idx.size
    return out


def _init(cols, perms, M, r_fit, n_grid, n_min, R):
    _G.update(cols=cols, perms=perms, M=M, r_fit=r_fit, n_grid=n_grid, n_min=n_min, R=R)


def _delta_for(groupA: tuple, groupB: tuple) -> np.ndarray:
    """Mean over R fixed draws of stats(B) - stats(A). Shape (len(ks), 2) for alpha, beta."""
    g = _G
    acc = np.zeros((g["cols"].shape[1], 2))
    for r in range(g["R"]):
        a = sample_stats(g["cols"], group_sample(g["perms"], groupA, g["M"], r), g["r_fit"], g["n_grid"], g["n_min"])
        b = sample_stats(g["cols"], group_sample(g["perms"], groupB, g["M"], r), g["r_fit"], g["n_grid"], g["n_min"])
        acc += b[:, :2] - a[:, :2]
    return acc / g["R"]


def _perm_chunk(combos: list[tuple]) -> list[np.ndarray]:
    years = _G["years_all"]
    out = []
    for combo in combos:
        A = tuple(years[i] for i in combo)
        B = tuple(y for y in years if y not in A)
        out.append(_delta_for(A, B))
    return out


def _init_perm(cols, perms, M, r_fit, n_grid, n_min, R, years_all):
    _init(cols, perms, M, r_fit, n_grid, n_min, R)
    _G["years_all"] = years_all


def year_permutation_test(cols, perms, pre: list[int], post: list[int], M: int, r_fit: int, n_grid, n_min: float,
                          R: int, n_workers: int, chunk: int = 40) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact two-sided p for Delta = stat(post) - stat(pre) over all relabelings of the years.

    Returns (observed delta (K,2), p (K,2), number of relabelings)."""
    years_all = list(pre) + list(post)
    combos = list(itertools.combinations(range(len(years_all)), len(pre)))
    args = (cols, perms, M, r_fit, np.asarray(n_grid), n_min, R, years_all)
    chunks = [combos[i: i + chunk] for i in range(0, len(combos), chunk)]
    if n_workers <= 1:
        _init_perm(*args)
        res = [d for ch in chunks for d in _perm_chunk(ch)]
    else:
        with make_pool(n_workers, initializer=_init_perm, initargs=args) as pool:
            res = [d for part in pool.map(_perm_chunk, chunks) for d in part]
    D = np.stack(res)  # (C, K, 2); combos[0] = the observed labeling
    obs = D[0]
    p = (np.abs(D) >= np.abs(obs) - 1e-12).mean(0)
    return obs, p, len(combos)


# ================================================================ P2b: 3x3 local patterns by move window
PAT_STATS = ["alpha_zm", "b_zm", "alpha_zipf", "daic_per_token", "beta_heaps", "n_types", "H_mm"]
# permutation-tested statistics and their positions in PAT_STATS (verdict uses the first two only)
PERM_STATS = [("alpha_zm", 0), ("beta_heaps", 4), ("H_mm", 6), ("alpha_zipf", 2)]


def n_valid_patterns() -> int:
    from .patterns import CANON3, geometrically_valid

    return int(np.unique(CANON3[[c for c in range(4 ** 8) if geometrically_valid(c)]]).size)


def tok_rng(seed: int, r: int, years, w: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(r), int(w), *[int(y) for y in sorted(years)]])


def window_tokens(pats: list, game_idx, w: tuple[int, int], T: int | None, rng) -> np.ndarray:
    """3x3 pattern IDs of moves w[0]..w[1] (1-based, inclusive) of the given games, passes removed,
    subsampled without replacement to exactly T tokens when T is given."""
    a, b = w
    toks = np.concatenate([pats[i][a - 1: b] for i in game_idx])
    toks = toks[toks >= 0]
    if T is not None:
        if toks.size < T:  # only possible in tiny --sample runs; full runs size T conservatively
            _G["short_draws"] = _G.get("short_draws", 0) + 1
            return toks
        toks = rng.choice(toks, size=T, replace=False)
    return toks


def tokens_per_game(pats: list, years: np.ndarray, w: tuple[int, int], year_list) -> dict[int, float]:
    a, b = w
    n = np.array([int((p[a - 1: b] >= 0).sum()) for p in pats])
    return {int(y): float(n[years == y].mean()) for y in year_list}


def pattern_stats(toks: np.ndarray, n_grid, n_min: float, full: bool = True) -> np.ndarray:
    _, cnt = np.unique(toks, return_counts=True)
    zm = zipf_mandelbrot(cnt, fit_b=True, with_se=False)
    V = rarefaction(cnt, n_grid)
    beta = heaps_fit(n_grid, V, n_min)["beta"]
    z = zipf_mandelbrot(cnt, fit_b=False, with_se=False)
    if not full:  # statistics carried through the permutation test (order = PERM_STATS)
        return np.array([zm["alpha"], beta, miller_madow(cnt), z["alpha"]])
    return np.array([zm["alpha"], zm["b"], z["alpha"], (z["aic"] - zm["aic"]) / toks.size, beta, cnt.size,
                     miller_madow(cnt)])


def _init_pat(pats, perms, M, windows, Tw, grids, n_min, R, seed, years_all):
    _G.update(pats=pats, perms=perms, M=M, windows=windows, Tw=Tw, grids=grids, n_min=n_min, R=R, seed=seed,
              years_all=years_all)


def _pat_delta(groupA: tuple, groupB: tuple) -> np.ndarray:
    g = _G
    acc = np.zeros((len(g["windows"]), len(PERM_STATS)))
    for r in range(g["R"]):
        ia = group_sample(g["perms"], groupA, g["M"], r)
        ib = group_sample(g["perms"], groupB, g["M"], r)
        for wi, w in enumerate(g["windows"]):
            ta = window_tokens(g["pats"], ia, w, g["Tw"][wi], tok_rng(g["seed"], r, groupA, wi))
            tb = window_tokens(g["pats"], ib, w, g["Tw"][wi], tok_rng(g["seed"], r, groupB, wi))
            acc[wi] += (pattern_stats(tb, g["grids"][wi], g["n_min"], full=False)
                        - pattern_stats(ta, g["grids"][wi], g["n_min"], full=False))
    return acc / g["R"]


def _pat_chunk(combos: list[tuple]) -> list[np.ndarray]:
    years = _G["years_all"]
    out = []
    for combo in combos:
        A = tuple(years[i] for i in combo)
        B = tuple(y for y in years if y not in A)
        out.append(_pat_delta(A, B))
    return out


def pattern_permutation_test(pats, perms, pre, post, M, windows, Tw, grids, n_min, R, seed, n_workers,
                             chunk: int = 20):
    """Exact year-label permutation test for (alpha_zm, beta) by window. Returns (obs, p, n_relabelings)."""
    years_all = list(pre) + list(post)
    combos = list(itertools.combinations(range(len(years_all)), len(pre)))
    args = (pats, perms, M, windows, Tw, grids, n_min, R, seed, years_all)
    chunks = [combos[i: i + chunk] for i in range(0, len(combos), chunk)]
    if n_workers <= 1:
        _init_pat(*args)
        res = [d for ch in chunks for d in _pat_chunk(ch)]
    else:
        with make_pool(n_workers, initializer=_init_pat, initargs=args) as pool:
            res = [d for part in pool.map(_pat_chunk, chunks) for d in part]
    D = np.stack(res)
    obs = D[0]
    p = (np.abs(D) >= np.abs(obs) - 1e-12).mean(0)
    return obs, p, len(combos)
