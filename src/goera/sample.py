"""Year-balanced sampling helpers. All draws are WITHOUT replacement."""
from __future__ import annotations

import numpy as np
import pandas as pd


def year_index(years: np.ndarray) -> dict[int, np.ndarray]:
    years = np.asarray(years)
    return {int(y): np.flatnonzero(years == y) for y in np.unique(years)}


def last_complete_year(counts: pd.Series, post_start: int, frac: float, post_end: int | str = "auto") -> int:
    """Last year T such that every year y in (post_start, T] has count >= frac * median of the
    post years before it. Excludes a trailing partial year. T never exceeds post_end unless it is "auto"."""
    cap = np.inf if post_end == "auto" else int(post_end)
    years = sorted(int(y) for y in counts.index if post_start <= y <= cap)
    T = post_start
    for y in years[1:]:
        ref = float(np.median([counts.get(z, 0) for z in range(post_start, y)]))
        if counts.get(y, 0) < frac * ref:
            break
        T = y
    return T


def choose_n_per_year(counts: pd.Series, years, cap: int, frac: float) -> tuple[int, int]:
    """N_year = min(floor(frac * min_t n_t), cap) over `years`. Returns (N_year, argmin year)."""
    sub = counts.reindex(list(years)).fillna(0)
    y_min = int(sub.idxmin())
    return int(min(np.floor(frac * sub.min()), cap)), y_min


def draw(idx: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.asarray(idx)
    if n > len(idx):
        raise ValueError(f"cannot draw {n} without replacement from {len(idx)}")
    return rng.choice(idx, size=n, replace=False)


def allocate(total: int, years: list[int]) -> dict[int, int]:
    """Largest-remainder split of `total` games evenly over `years`."""
    k = len(years)
    base, rem = divmod(total, k)
    return {y: base + (1 if i < rem else 0) for i, y in enumerate(years)}


def era_sample(idx_by_year: dict[int, np.ndarray], years: list[int], total: int,
               rng: np.random.Generator) -> np.ndarray:
    alloc = allocate(total, years)
    return np.concatenate([draw(idx_by_year[y], alloc[y], rng) for y in years])
