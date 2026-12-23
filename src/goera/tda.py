"""Cubical persistent homology of board influence maps, summaries, Betti curves, W1 and energy tests.

Filtrations: sublevel sets of f = phi ('phi': White-dominated regions appear first) and f = -phi
('neg': Black-dominated regions). top_dimensional_cells = T-construction, so sublevel sets are
8-connected. Infinite bars are clipped at max(f) and flagged as essential.
Diagram types are keyed 'phi_H0', 'phi_H1', 'neg_H0', 'neg_H1'.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .parallel import make_pool

TYPES = [("phi", 0), ("phi", 1), ("neg", 0), ("neg", 1)]
KEYS = [f"{f}_H{d}" for f, d in TYPES]
MIN_PERSISTENCE = 1e-9
_G: dict = {}


def diagrams(phi2d: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Persistence diagrams of one influence map. Returns {key: (bars (k,2), essential mask (k,))}."""
    import gudhi

    out = {}
    for ftype, sign in (("phi", 1.0), ("neg", -1.0)):
        f = sign * np.asarray(phi2d, dtype=np.float64)
        cc = gudhi.CubicalComplex(top_dimensional_cells=f)
        cc.compute_persistence()
        fmax = float(f.max())
        for dim in (0, 1):
            iv = np.array(cc.persistence_intervals_in_dimension(dim), dtype=np.float64).reshape(-1, 2)
            ess = ~np.isfinite(iv[:, 1])
            iv[ess, 1] = fmax
            keep = (iv[:, 1] - iv[:, 0]) > MIN_PERSISTENCE
            out[f"{ftype}_H{dim}"] = (iv[keep], ess[keep])
    return out


def _diag_chunk(phis: np.ndarray) -> list[dict]:
    return [diagrams(p) for p in phis]


def diagrams_many(phis: np.ndarray, n_workers: int, chunk: int = 300) -> list[dict]:
    parts = [phis[i: i + chunk] for i in range(0, len(phis), chunk)]
    if n_workers <= 1 or len(parts) == 1:
        return [d for p in parts for d in _diag_chunk(p)]
    with make_pool(n_workers) as pool:
        return [d for res in pool.map(_diag_chunk, parts) for d in res]


def summaries(diag: dict, taus=(0.5, 1.0)) -> dict[str, float]:
    """Per diagram type: total persistence L, persistence entropy E (bits), #bars longer than tau;
    plus the same L and E without essential bars (sensitivity)."""
    out = {}
    for key in KEYS:
        bars, ess = diag[key]
        ell = bars[:, 1] - bars[:, 0] if len(bars) else np.zeros(0)
        for suffix, lv in (("", ell), ("_ne", ell[~ess] if len(ell) else ell)):
            L = float(lv.sum())
            out[f"{key}_total{suffix}"] = L
            p = lv / L if L > 0 else np.zeros(0)
            out[f"{key}_entropy{suffix}"] = float(-(p[p > 0] * np.log2(p[p > 0])).sum()) if L > 0 else 0.0
        for t in taus:
            out[f"{key}_count_tau{t:g}"] = int((ell > t).sum())
    return out


def betti_grid(diags: list[dict], ftype: str, q=(0.005, 0.995), m: int = 100) -> np.ndarray:
    """Common threshold grid for one filtration: quantiles of pooled finite births and deaths (H0 and H1)."""
    vals = []
    for d in diags:
        for dim in (0, 1):
            bars, ess = d[f"{ftype}_H{dim}"]
            if len(bars):
                vals.append(bars[:, 0])
                vals.append(bars[~ess, 1])
    v = np.concatenate(vals) if vals else np.zeros(1)
    lo, hi = np.quantile(v, q)
    return np.linspace(lo, hi, m)


def betti_curves(diags: list[dict], key: str, grid: np.ndarray) -> np.ndarray:
    """(G, len(grid)): number of bars alive at t (birth <= t < death)."""
    out = np.zeros((len(diags), grid.size))
    for i, d in enumerate(diags):
        bars, _ = d[key]
        if len(bars):
            out[i] = ((bars[:, :1] <= grid[None, :]) & (grid[None, :] < bars[:, 1:2])).sum(0)
    return out


# ---------------------------------------------------------------- W1 distances (parallel, POT)
def _w1_init(diag_list):
    _G["diags"] = diag_list


def _w1_rows(rows: list[int]) -> list[tuple[int, np.ndarray]]:
    from gudhi.wasserstein import wasserstein_distance

    D = _G["diags"]
    n = len(D)
    out = []
    for i in rows:
        row = np.zeros(n)
        for j in range(i + 1, n):
            row[j] = wasserstein_distance(D[i], D[j], order=1.0, internal_p=2.0)
        out.append((i, row))
    return out


def w1_matrix(diag_list: list[np.ndarray], n_workers: int) -> np.ndarray:
    """Symmetric matrix of W1 distances (order 1, internal_p 2) between finite diagrams."""
    n = len(diag_list)
    order = list(range(n))
    k = max(1, n_workers * 4)
    chunks = [order[s::k] for s in range(k)]  # round-robin rows balance the triangular workload
    M = np.zeros((n, n))
    if n_workers <= 1:
        _w1_init(diag_list)
        res = [r for ch in chunks for r in _w1_rows(ch)]
    else:
        with make_pool(n_workers, initializer=_w1_init, initargs=(diag_list,)) as pool:
            res = [r for part in pool.map(_w1_rows, chunks) for r in part]
    for i, row in res:
        M[i] = row
    return M + M.T


# ---------------------------------------------------------------- energy statistic and tests
def energy_stat(D: np.ndarray, lab: np.ndarray) -> float:
    """U-statistic energy distance: 2 mean_between - mean_within(a) - mean_within(b), diagonals excluded."""
    lab = np.asarray(lab, dtype=bool)
    a, b = ~lab, lab
    na, nb = a.sum(), b.sum()
    between = D[np.ix_(a, b)].mean()
    wa = D[np.ix_(a, a)].sum() / (na * (na - 1))
    wb = D[np.ix_(b, b)].sum() / (nb * (nb - 1))
    return float(2 * between - wa - wb)


def energy_year_block_test(D: np.ndarray, years: np.ndarray, pre: list[int], post: list[int]) -> tuple[float, float, int]:
    """Exact permutation of year labels (years move as blocks). Uses year-block sums of D, so each
    relabeling costs O(Y^2). Returns (observed E, p = share of relabelings with E >= observed, n relabelings).
    Large E means the two groups differ, so the test is one-sided in E."""
    yrs = list(pre) + list(post)
    idx = [np.flatnonzero(years == y) for y in yrs]
    Y = len(yrs)
    S = np.array([[D[np.ix_(idx[i], idx[j])].sum() for j in range(Y)] for i in range(Y)])
    n = np.array([len(ix) for ix in idx], dtype=float)

    def stat(groupB: np.ndarray) -> float:
        a, b = ~groupB, groupB
        na, nb = n[a].sum(), n[b].sum()
        between = S[np.ix_(a, b)].sum() / (na * nb)
        wa = S[np.ix_(a, a)].sum() / (na * (na - 1))
        wb = S[np.ix_(b, b)].sum() / (nb * (nb - 1))
        return 2 * between - wa - wb

    obs_mask = np.array([y in post for y in yrs])
    obs = stat(obs_mask)
    vals = []
    for combo in itertools.combinations(range(Y), len(pre)):
        m = np.ones(Y, dtype=bool)
        m[list(combo)] = False
        vals.append(stat(m))
    vals = np.asarray(vals)
    return float(obs), float((vals >= obs - 1e-12).mean()), len(vals)


def energy_game_perm_test(D: np.ndarray, lab: np.ndarray, n_perm: int, rng: np.random.Generator) -> tuple[float, float]:
    obs = energy_stat(D, lab)
    b = sum(energy_stat(D, rng.permutation(lab)) >= obs - 1e-12 for _ in range(n_perm))
    return obs, (b + 1) / (n_perm + 1)


def finite_points(diag: dict, key: str) -> np.ndarray:
    return diag[key][0]


def summary_frame(game_ids, diags: list[dict], phis: np.ndarray, taus) -> pd.DataFrame:
    rows = [summaries(d, taus) for d in diags]
    df = pd.DataFrame(rows)
    df.insert(0, "game_id", list(game_ids))
    df["phi_range"] = phis.reshape(len(phis), -1).max(1) - phis.reshape(len(phis), -1).min(1)
    return df


def load_boards(processed, n: int) -> pd.DataFrame:
    """Board snapshots after n moves, joined with the game year. Columns: game_id, year, board (bytes)."""
    b = pd.read_parquet(processed / "boards.parquet", filters=[("n", "==", n)], columns=["game_id", "board"])
    g = pd.read_parquet(processed / "games.parquet", columns=["game_id", "year"])
    return b.merge(g, on="game_id", how="left").sort_values("game_id").reset_index(drop=True)


def diagrams_cached(paths, n: int, sigma: float, taus, n_workers: int, force: bool = False):
    """(frame of games with summaries, list of diagrams aligned with the frame), cached per (n, sigma)."""
    import pickle

    from .influence import boards_from_blobs, phi

    cache = paths.interim / f"tda_n{n}_s{sigma:g}.pkl"
    if cache.exists() and not force:
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    bd = load_boards(paths.processed, n)
    phis = phi(boards_from_blobs(bd["board"]), sigma)
    diags = diagrams_many(phis, n_workers)
    summ = summary_frame(bd["game_id"], diags, phis, taus)
    summ.insert(1, "year", bd["year"].to_numpy())
    with open(cache, "wb") as fh:
        pickle.dump((summ, diags), fh)
    return summ, diags


def _w1m_init(dl):
    _G["dl"] = dl


def _w1m_rows(tasks: list[tuple[str, int]]) -> list[tuple[str, int, np.ndarray]]:
    from gudhi.wasserstein import wasserstein_distance

    out = []
    for key, i in tasks:
        D = _G["dl"][key]
        row = np.zeros(len(D))
        for j in range(i + 1, len(D)):
            row[j] = wasserstein_distance(D[i], D[j], order=1.0, internal_p=2.0)
        out.append((key, i, row))
    return out


def w1_matrices(diag_lists: dict[str, list[np.ndarray]], n_workers: int) -> dict[str, np.ndarray]:
    """W1 matrices for several diagram types in a single process pool (one pool start-up on Windows)."""
    tasks = [(k, i) for k, dl in diag_lists.items() for i in range(len(dl))]
    k = max(1, n_workers * 6)
    chunks = [tasks[s::k] for s in range(k)]
    if n_workers <= 1:
        _w1m_init(diag_lists)
        res = [r for ch in chunks for r in _w1m_rows(ch)]
    else:
        with make_pool(n_workers, initializer=_w1m_init, initargs=(diag_lists,)) as pool:
            res = [r for part in pool.map(_w1m_rows, chunks) for r in part]
    out = {key: np.zeros((len(dl), len(dl))) for key, dl in diag_lists.items()}
    for key, i, row in res:
        out[key][i] = row
    return {key: M + M.T for key, M in out.items()}
