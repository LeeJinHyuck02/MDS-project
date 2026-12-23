"""Interpretable opening signatures (descriptive companions to the P1 entropy results).

  white_diagonal - White's first move is in the corner diagonal to Black's first-move corner
  early_33       - within the first 20 moves, a move on a 3-3 point whose 4-4 point holds an
                   earlier opponent stone (a direct 3-3 invasion under a hoshi)
  first_33       - Black's first move is on a 3-3 point
Coordinates: idx = 19*r + c (r = 0 at the top); colours alternate starting with Black.
"""
from __future__ import annotations

import numpy as np

# 3-3 point -> 4-4 point of the same corner
INV33 = {2 * 19 + 2: 3 * 19 + 3, 2 * 19 + 16: 3 * 19 + 15, 16 * 19 + 2: 15 * 19 + 3, 16 * 19 + 16: 15 * 19 + 15}
POINTS33 = frozenset(INV33)


def quadrant(idx: int) -> str | None:
    """'TL', 'TR', 'BL', 'BR', or None for a point on a centre line (or a pass)."""
    if idx >= 361:
        return None
    r, c = divmod(int(idx), 19)
    if r == 9 or c == 9:
        return None
    return ("T" if r < 9 else "B") + ("L" if c < 9 else "R")


def white_first_relation(m1: int, m2: int) -> str:
    a, b = quadrant(m1), quadrant(m2)
    if a is None or b is None:
        return "other"
    if a == b:
        return "same corner"
    if a[0] != b[0] and a[1] != b[1]:
        return "diagonal corner"
    return "adjacent corner"


def early_33_invasion(moves, upto: int = 20) -> int:
    """1-based move number of the first direct 3-3 invasion within `upto` moves, else 0."""
    mv = np.asarray(moves)[:upto]
    for i in range(1, len(mv)):
        m = int(mv[i])
        if m in INV33 and INV33[m] in mv[i - 1::-2]:
            return i + 1
    return 0


def first_move_33(moves) -> bool:
    return len(moves) > 0 and int(moves[0]) in POINTS33


def signatures(moves_series) -> dict[str, np.ndarray]:
    """Vectorised over a sequence of move lists. Returns boolean arrays plus the invasion move number."""
    rel = np.array([white_first_relation(m[0], m[1]) if len(m) > 1 else "other" for m in moves_series])
    inv = np.array([early_33_invasion(m) for m in moves_series])
    return {
        "white_diagonal": rel == "diagonal corner",
        "early_33": inv > 0,
        "early_33_move": inv,
        "first_33": np.array([first_move_33(m) for m in moves_series]),
    }
