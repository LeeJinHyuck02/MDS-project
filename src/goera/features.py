"""P4 features of a board after n moves.

F2 (D4-invariant board summaries, 24 columns)
  stones_{b,w}_line{1..5}, stones_{b,w}_center   stones per line (distance to the nearest edge + 1; >= 6 = center)
  groups_{b,w}                                   4-connected groups
  libs_mean_{b,w}, libs_min_{b,w}                liberties per group (0 when the colour has no group)
  atari_{b,w}                                    groups with exactly one liberty
  area_{b,w}                                     points with phi > eps (Black) / phi < -eps (White)
  caps_{b,w}                                     stones captured so far by Black / by White
F3 (P3 persistence summaries, 13 columns): F_A of P3 (total persistence, persistence entropy, #bars > 0.5
  for phi / -phi and H0 / H1) and range(phi).

Every F2 quantity is invariant under the 8 board symmetries (lines, connectivity, liberties and the
isotropic kernel are all D4-invariant), and so is F3 (the cubical complex of a rotated or reflected
image is isomorphic).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

from .influence import SIZE, boards_from_blobs, phi
from .parallel import make_pool

_r, _c = np.divmod(np.arange(SIZE * SIZE), SIZE)
LINE = np.minimum(np.minimum(_r, _c), np.minimum(SIZE - 1 - _r, SIZE - 1 - _c)) + 1  # 1 = edge line
LINE_BIN = np.minimum(LINE, 6)  # 6 = center (line >= 6)
TDA_KEYS = ["phi_H0", "phi_H1", "neg_H0", "neg_H1"]

F2_COLS = ([f"stones_{s}_line{l}" for s in "bw" for l in range(1, 6)] + [f"stones_{s}_center" for s in "bw"]
           + [f"groups_{s}" for s in "bw"] + [f"libs_mean_{s}" for s in "bw"] + [f"libs_min_{s}" for s in "bw"]
           + [f"atari_{s}" for s in "bw"] + [f"area_{s}" for s in "bw"] + [f"caps_{s}" for s in "bw"])
F3_COLS = [f"{k}_{s}" for k in TDA_KEYS for s in ("total", "entropy", "count_tau0.5")] + ["phi_range"]
FEATURE_COLS = F2_COLS + F3_COLS
GROUPS = {
    "Stones by line": [c for c in F2_COLS if c.startswith("stones_")],
    "Groups & liberties": [c for c in F2_COLS if c.split("_")[0] in ("groups", "libs", "atari")],
    "Influence area": ["area_b", "area_w"],
    "Captures": ["caps_b", "caps_w"],
    "Persistence (TDA)": F3_COLS,
}
_CROSS = ndimage.generate_binary_structure(2, 1)  # 4-connectivity


def group_stats(board2d: np.ndarray, color: int) -> tuple[int, float, int, int]:
    """(number of groups, mean liberties, min liberties, groups in atari) of one colour on a (19, 19) board."""
    lab, ng = ndimage.label(board2d == color, structure=_CROSS)
    if ng == 0:
        return 0, 0.0, 0, 0
    empty = board2d == 0
    codes = []
    # a liberty is an (adjacent group, empty point) pair; count distinct pairs per group
    for sl_from, sl_to in (((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
                           ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                           ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                           ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
        nb = lab[sl_from]  # label of the neighbour
        e = empty[sl_to]
        pts = np.arange(SIZE * SIZE).reshape(SIZE, SIZE)[sl_to]
        m = e & (nb > 0)
        codes.append(nb[m].astype(np.int64) * (SIZE * SIZE) + pts[m])
    u = np.unique(np.concatenate(codes))
    libs = np.bincount(u // (SIZE * SIZE), minlength=ng + 1)[1:]
    return ng, float(libs.mean()), int(libs.min()), int((libs == 1).sum())


def board_features(boards: np.ndarray, caps: np.ndarray, sigma: float, eps: float) -> pd.DataFrame:
    """F2 for boards (G, 361) int8 and caps (G, 2) = (captured by Black, captured by White)."""
    B = np.asarray(boards).reshape(-1, SIZE * SIZE)
    G = len(B)
    out = np.zeros((G, len(F2_COLS)))
    col = {c: j for j, c in enumerate(F2_COLS)}
    f = phi(B, sigma).reshape(G, -1)
    for s, v in (("b", 1), ("w", -1)):
        onehot = (B == v)
        for l in range(1, 7):
            name = f"stones_{s}_line{l}" if l < 6 else f"stones_{s}_center"
            out[:, col[name]] = (onehot & (LINE_BIN == l)).sum(1)
        out[:, col[f"area_{s}"]] = (f > eps).sum(1) if v == 1 else (f < -eps).sum(1)
        for i in range(G):
            ng, lm, lmin, at = group_stats(B[i].reshape(SIZE, SIZE), v)
            out[i, col[f"groups_{s}"]] = ng
            out[i, col[f"libs_mean_{s}"]] = lm
            out[i, col[f"libs_min_{s}"]] = lmin
            out[i, col[f"atari_{s}"]] = at
    caps = np.asarray(caps).reshape(G, 2)
    out[:, col["caps_b"]] = caps[:, 0]
    out[:, col["caps_w"]] = caps[:, 1]
    return pd.DataFrame(out, columns=F2_COLS)


def tda_features(boards: np.ndarray, sigma: float, taus=(0.5, 1.0)) -> pd.DataFrame:
    """F3: P3 persistence summaries (F_A) and range(phi)."""
    from .tda import diagrams, summaries

    phis = phi(np.asarray(boards).reshape(-1, SIZE * SIZE), sigma)
    rows = [summaries(diagrams(p), taus) for p in phis]
    df = pd.DataFrame(rows)
    flat = phis.reshape(len(phis), -1)
    df["phi_range"] = flat.max(1) - flat.min(1)
    return df[F3_COLS]


def _feat_chunk(args) -> pd.DataFrame:
    blobs, caps, sigma, taus, eps = args
    B = boards_from_blobs(blobs)
    return pd.concat([board_features(B, caps, sigma, eps), tda_features(B, sigma, taus)], axis=1)


def features_for_boards(blobs, caps, sigma: float, taus, eps: float, n_workers: int, chunk: int = 400) -> pd.DataFrame:
    blobs, caps = list(blobs), np.asarray(caps)
    parts = [(blobs[i: i + chunk], caps[i: i + chunk], sigma, tuple(taus), eps) for i in range(0, len(blobs), chunk)]
    if n_workers <= 1 or len(parts) == 1:
        res = [_feat_chunk(p) for p in parts]
    else:
        with make_pool(n_workers) as pool:
            res = pool.map(_feat_chunk, parts)
    return pd.concat(res, ignore_index=True)


def features_cached(paths, n: int, sigma: float, taus, eps: float, n_workers: int, years: tuple[int, int],
                    min_moves: int, force: bool = False) -> pd.DataFrame:
    """F2 + F3 after n moves for every game of `years` (inclusive) with >= min_moves moves.
    Cached per (n, sigma, eps, min_moves) so that robustness runs can draw other cohorts from it."""
    cache = paths.interim / f"p4_feat_n{n}_s{sigma:g}_e{eps:g}_m{min_moves}.parquet"
    if cache.exists() and not force:
        return pd.read_parquet(cache)
    g = pd.read_parquet(paths.processed / "games.parquet", columns=["game_id", "year", "n_moves"])
    g = g[(g.year >= years[0]) & (g.year <= years[1]) & (g.n_moves >= min_moves)]
    b = pd.read_parquet(paths.processed / "boards.parquet", filters=[("n", "==", n)],
                        columns=["game_id", "board", "caps_b", "caps_w"])
    b = b.merge(g[["game_id", "year"]], on="game_id", how="inner").sort_values("game_id").reset_index(drop=True)
    if len(b) != len(g):
        raise RuntimeError(f"n = {n}: {len(g) - len(b)} eligible games have no stored board")
    F = features_for_boards(b["board"], b[["caps_b", "caps_w"]].to_numpy(), sigma, taus, eps, n_workers)
    F.insert(0, "year", b["year"].to_numpy())
    F.insert(0, "game_id", b["game_id"].to_numpy())
    F.to_parquet(cache, index=False)
    return F
