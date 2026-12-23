"""3x3 local patterns around a move point, canonicalised under D4.

The 8 neighbour slots are taken in row-major order around the centre:
    (-1,-1) (-1,0) (-1,1)
    ( 0,-1)  [  ]  ( 0,1)
    ( 1,-1) ( 1,0) ( 1,1)
Slot states (from the perspective of the player to move): 0 empty, 1 own, 2 opponent, 3 off-board.
code = sum(digit_i * 4**i). CANON3[code] is a dense ID of the D4 orbit of that code.
"""
from __future__ import annotations

import numpy as np

OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
EMPTY, OWN, OPP, OFF = 0, 1, 2, 3


def _centered_map(dr: int, dc: int, g: int) -> tuple[int, int]:
    return [
        (dr, dc), (dc, -dr), (-dr, -dc), (-dc, dr),
        (dr, -dc), (-dr, dc), (dc, dr), (-dc, -dr),
    ][g]


def _slot_perms() -> np.ndarray:
    P = np.empty((8, 8), dtype=np.int64)
    for g in range(8):
        for i, (dr, dc) in enumerate(OFFSETS):
            P[g, i] = OFFSETS.index(_centered_map(dr, dc, g))
    return P


SLOT_PERMS: np.ndarray = _slot_perms()  # SLOT_PERMS[g, i] = slot that slot i is sent to by g
POW4 = 4 ** np.arange(8, dtype=np.int64)


def transform_code(codes: np.ndarray, g: int) -> np.ndarray:
    codes = np.asarray(codes, dtype=np.int64)
    digits = (codes[..., None] >> (2 * np.arange(8))) & 3
    new = np.zeros_like(digits)
    new[..., SLOT_PERMS[g]] = digits
    return (new * POW4).sum(-1)


def _build_canon() -> tuple[np.ndarray, np.ndarray]:
    codes = np.arange(4**8, dtype=np.int64)
    orbit_min = np.min(np.stack([transform_code(codes, g) for g in range(8)]), axis=0)
    reps, dense = np.unique(orbit_min, return_inverse=True)
    return dense.astype(np.int16), reps


CANON3, CANON3_REPS = _build_canon()  # (65536,) dense orbit IDs, and the representative raw codes


def code3(board_rc: np.ndarray, r: int, c: int, mover: int) -> int:
    """Raw 3x3 code around (r, c). board_rc: (19, 19) int8 with +1 black / -1 white; mover = +1/-1."""
    code = 0
    for i, (dr, dc) in enumerate(OFFSETS):
        rr, cc = r + dr, c + dc
        if 0 <= rr < 19 and 0 <= cc < 19:
            v = board_rc[rr, cc]
            d = EMPTY if v == 0 else (OWN if v == mover else OPP)
        else:
            d = OFF
        code += d << (2 * i)
    return code


def geometrically_valid(code: int) -> bool:
    """True if the off-board slots form a possible board-edge configuration."""
    digits = [(code >> (2 * i)) & 3 for i in range(8)]
    off = {OFFSETS[i] for i in range(8) if digits[i] == OFF}
    for top in (False, True):
        for bottom in (False, True):
            if top and bottom:
                continue
            for left in (False, True):
                for right in (False, True):
                    if left and right:
                        continue
                    exp = {(dr, dc) for dr, dc in OFFSETS
                           if (top and dr == -1) or (bottom and dr == 1) or (left and dc == -1) or (right and dc == 1)}
                    if exp == off:
                        return True
    return False
