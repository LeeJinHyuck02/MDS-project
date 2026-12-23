"""Board influence function phi(x) = sum_black exp(-|x-s|^2 / sigma^2) - sum_white exp(-|x-s|^2 / sigma^2)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

SIZE = 19


@lru_cache(maxsize=8)
def kernel(sigma: float) -> np.ndarray:
    """(361, 361) Gaussian kernel exp(-d^2 / sigma^2) between grid points (note: sigma^2, not 2 sigma^2)."""
    r, c = np.divmod(np.arange(SIZE * SIZE), SIZE)
    d2 = (r[:, None] - r[None, :]) ** 2 + (c[:, None] - c[None, :]) ** 2
    return np.exp(-d2 / float(sigma) ** 2).astype(np.float64)


def phi(boards: np.ndarray, sigma: float) -> np.ndarray:
    """boards: (G, 361) int8 (+1 black, -1 white, 0 empty) -> (G, 19, 19) float64."""
    B = np.asarray(boards, dtype=np.float64).reshape(-1, SIZE * SIZE)
    return (B @ kernel(sigma)).reshape(-1, SIZE, SIZE)


def boards_from_blobs(blobs) -> np.ndarray:
    """Decode the 361-byte int8 board blobs stored in boards.parquet."""
    return np.frombuffer(b"".join(blobs), dtype=np.int8).reshape(-1, SIZE * SIZE)
