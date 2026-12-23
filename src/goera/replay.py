"""Board replay with sgfmill (captures included), legality checks, snapshots and 3x3 patterns.

sgfmill's Board.play raises ValueError on an occupied point, allows self-capture and does not
enforce ko but returns the simple-ko point. We therefore flag:
  occupied - play raised ValueError
  ko       - the move is on the ko point returned by the immediately preceding move
  suicide  - the played point is empty right after play (the stone captured itself)
Colours are assumed to alternate starting with Black (games violating this are removed earlier).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from .parallel import make_pool

import numpy as np

from .patterns import CANON3, OFFSETS
from .symmetry import PASS, SIZE

N1 = SIZE - 1


@dataclass
class ReplayResult:
    snaps: dict[int, np.ndarray] = field(default_factory=dict)  # n -> int8[361] after n moves
    caps: dict[int, tuple[int, int]] = field(default_factory=dict)  # n -> (captured by B, captured by W)
    pats: np.ndarray | None = None  # int16 pattern ID before each move (-1 for a pass)
    illegal: str | None = None
    illegal_at: int | None = None  # 1-based move number


def grid_to_array(grid) -> np.ndarray:
    """sgfmill board (row 0 = bottom) -> int8[361] with r = 0 at the top; +1 black, -1 white."""
    out = np.zeros(SIZE * SIZE, dtype=np.int8)
    for row in range(SIZE):
        r = N1 - row
        line = grid[row]
        for c in range(SIZE):
            v = line[c]
            if v == "b":
                out[r * SIZE + c] = 1
            elif v == "w":
                out[r * SIZE + c] = -1
    return out


def _code(grid, r: int, c: int, mover: str) -> int:
    code = 0
    for i, (dr, dc) in enumerate(OFFSETS):
        rr, cc = r + dr, c + dc
        if 0 <= rr < SIZE and 0 <= cc < SIZE:
            v = grid[N1 - rr][cc]
            d = 0 if v is None else (1 if v == mover else 2)
        else:
            d = 3
        code |= d << (2 * i)
    return code


def replay_game(moves, snap_at=(), pat_upto: int = 0) -> ReplayResult:
    from sgfmill import boards

    board = boards.Board(SIZE)
    grid = board.board
    res = ReplayResult()
    snap_set = set(snap_at)
    n_pat = min(len(moves), pat_upto)
    pats = np.full(n_pat, -1, dtype=np.int16) if n_pat else None
    colour = "b"
    ko = None
    played = {"b": 0, "w": 0}
    for i, mv in enumerate(moves):
        mv = int(mv)
        if mv == PASS:
            ko = None
        else:
            r, c = divmod(mv, SIZE)
            row = N1 - r
            if pats is not None and i < n_pat:
                pats[i] = CANON3[_code(grid, r, c, colour)]
            if ko is not None and ko == (row, c):
                res.illegal, res.illegal_at = "ko", i + 1
                break
            try:
                ko = board.play(row, c, colour)
            except ValueError:
                res.illegal, res.illegal_at = "occupied", i + 1
                break
            if grid[row][c] is None:
                res.illegal, res.illegal_at = "suicide", i + 1
                break
            played[colour] += 1
        colour = "w" if colour == "b" else "b"
        n = i + 1
        if n in snap_set:
            a = grid_to_array(grid)
            res.snaps[n] = a
            res.caps[n] = (played["w"] - int((a == -1).sum()), played["b"] - int((a == 1).sum()))
    res.pats = pats
    return res


def _replay_chunk(args) -> list[tuple]:
    chunk, snap_at, pat_upto = args
    out = []
    for gid, moves, store in chunk:
        r = replay_game(moves, snap_at if store else (), pat_upto if store else 0)
        snaps = {n: (a.tobytes(), r.caps[n]) for n, a in r.snaps.items()} if r.illegal is None else {}
        pats = r.pats.tobytes() if (store and r.pats is not None and r.illegal is None) else None
        out.append((gid, r.illegal, r.illegal_at, snaps, pats))
    return out


def replay_all(items: list[tuple[str, list[int], bool]], snap_at, pat_upto: int, n_workers: int,
               chunk: int = 400) -> list[tuple]:
    """items: (game_id, moves, store_snapshots). Returns (game_id, illegal, illegal_at, snaps, pats)."""
    chunks = [(items[i: i + chunk], tuple(snap_at), pat_upto) for i in range(0, len(items), chunk)]
    out: list[tuple] = []
    if n_workers <= 1:
        for ch in chunks:
            out.extend(_replay_chunk(ch))
        return out
    with make_pool(n_workers) as pool:
        for res in pool.imap_unordered(_replay_chunk, chunks):
            out.extend(res)
            print(f"\r  replayed {len(out):,} / {len(items):,}", end="", flush=True)
    print()
    return out
