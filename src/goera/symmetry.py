"""D4 symmetry of the 19x19 board and canonical forms of move prefixes.

Coordinates: idx = 19*r + c (r = SGF row letter, top = 0); pass = 361; pad = 362 (matrix filler).
canon(S_k) = lexicographic minimum over g in D4 of (g(m_1), ..., g(m_k)).

Key property used everywhere: the argmin set for length k is a subset of the argmin set for
length k-1, hence canon(S_k)[:k-1] == canon(S_{k-1}). Canonical prefixes are therefore computed
incrementally with a (G, 8) candidate mask, and prefix IDs nest: id_k determines id_{k-1}.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

SIZE = 19
NMAX = SIZE - 1
PASS = 361
PAD = 362
NAMES = ["e", "rot90", "rot180", "rot270", "flip_h", "flip_v", "transpose", "anti_transpose"]


def map_rc(r: int, c: int, g: int, n: int = NMAX) -> tuple[int, int]:
    """Image of (r, c) under transform g of an n x n board."""
    return [
        (r, c),
        (c, n - r),
        (n - r, n - c),
        (n - c, r),
        (r, n - c),
        (n - r, c),
        (c, r),
        (n - c, n - r),
    ][g]


def _build_transforms() -> np.ndarray:
    T = np.empty((8, PAD + 1), dtype=np.int16)
    for g in range(8):
        for idx in range(SIZE * SIZE):
            r, c = divmod(idx, SIZE)
            rr, cc = map_rc(r, c, g)
            T[g, idx] = rr * SIZE + cc
        T[g, PASS] = PASS
        T[g, PAD] = PAD
    return T


TRANSFORMS: np.ndarray = _build_transforms()  # (8, 363)


def compose_table() -> np.ndarray:
    """C[a, b] = g such that applying b then a equals g, i.e. T[g] == T[a][T[b]]."""
    C = np.empty((8, 8), dtype=np.int8)
    for a in range(8):
        for b in range(8):
            comp = TRANSFORMS[a][TRANSFORMS[b]]
            matches = [g for g in range(8) if np.array_equal(TRANSFORMS[g], comp)]
            if len(matches) != 1:
                raise AssertionError(f"composition {a}o{b} not closed")
            C[a, b] = matches[0]
    return C


def inverse(g: int) -> int:
    C = compose_table()
    return int(np.flatnonzero(C[g] == 0)[0])


def apply(g: int, seq: Sequence[int] | np.ndarray) -> np.ndarray:
    return TRANSFORMS[g][np.asarray(seq, dtype=np.int64)]


def canon_bruteforce(seq: Sequence[int]) -> tuple[int, ...]:
    """Reference implementation: lexicographic min over the 8 images."""
    s = np.asarray(seq, dtype=np.int64)
    return min(tuple(int(x) for x in TRANSFORMS[g][s]) for g in range(8))


def canonical_prefixes(M: np.ndarray) -> np.ndarray:
    """Canonical move sequence for every prefix length.

    M: (G, K) integer matrix of move indices (pad = 362 past the end of a game).
    Returns C: (G, K) int16 with C[i, :k] == canon(M[i, :k]) for every k.
    """
    M = np.asarray(M)
    G, K = M.shape
    out = np.empty((G, K), dtype=np.int16)
    cand = np.ones((G, 8), dtype=bool)
    big = np.int16(32767)
    for k in range(K):
        v = TRANSFORMS[:, M[:, k]].T  # (G, 8): image of move k under each g
        mn = np.where(cand, v, big).min(axis=1)
        out[:, k] = mn
        cand &= v == mn[:, None]
    return out


def prefix_ids(C: np.ndarray) -> np.ndarray:
    """Dense integer ID of each canonical prefix S_k (column k-1 = depth k).

    IDs nest: equal id at depth k implies equal id at depth k-1. They are dense ranks over the
    rows of C, so a subsample's distribution of S_k is np.unique(ids[sub, k-1], return_counts=True).
    """
    C = np.asarray(C)
    G, K = C.shape
    ids = np.empty((G, K), dtype=np.int32)
    prev = np.zeros(G, dtype=np.int64)
    for k in range(K):
        key = prev * (PAD + 1) + C[:, k].astype(np.int64)
        _, inv = np.unique(key, return_inverse=True)
        ids[:, k] = inv.ravel()
        prev = inv.ravel().astype(np.int64)
    return ids


def transform_board(b: np.ndarray, g: int) -> np.ndarray:
    """Apply g to board(s) of shape (..., 361): out[..., T[g, i]] = b[..., i]."""
    b = np.asarray(b)
    out = np.empty_like(b)
    out[..., TRANSFORMS[g, : SIZE * SIZE]] = b
    return out
