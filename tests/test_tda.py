import numpy as np
import pytest

from goera.influence import kernel, phi
from goera.symmetry import transform_board
from goera.tda import betti_curves, diagrams, energy_stat, energy_year_block_test, summaries, w1_matrix


def board_with(black=(), white=()):
    b = np.zeros(361, dtype=np.int8)
    for r, c in black:
        b[r * 19 + c] = 1
    for r, c in white:
        b[r * 19 + c] = -1
    return b


def test_kernel_and_phi():
    K = kernel(1.5)
    assert K.shape == (361, 361) and np.allclose(K, K.T) and np.allclose(np.diag(K), 1.0)
    f = phi(board_with(black=[(9, 9)], white=[(3, 3)])[None], 1.5)[0]
    assert f[9, 9] == pytest.approx(1.0, abs=1e-6) and f[3, 3] == pytest.approx(-1.0, abs=1e-6)
    assert f[9, 10] == pytest.approx(np.exp(-1 / 2.25), abs=1e-9)


def test_two_black_stones_neg_h0():
    """Two separated black stones: the -phi sublevel filtration has two H0 bars longer than 0.5:
    one finite bar born at about -1 that dies at the saddle (about -0.0016), and the clipped essential bar."""
    f = phi(board_with(black=[(9, 5), (9, 13)])[None], 1.5)[0]
    d = diagrams(f)
    bars, ess = d["neg_H0"]
    long = (bars[:, 1] - bars[:, 0]) > 0.5
    assert long.sum() == 2 and ess[long].sum() == 1
    fin = bars[long & ~ess][0]
    assert fin[0] == pytest.approx(-1.0, abs=0.01)
    assert fin[1] == pytest.approx(-0.0016, abs=0.0015)


def test_diagrams_d4_invariant():
    rng = np.random.default_rng(0)
    b = np.zeros(361, dtype=np.int8)
    pts = rng.choice(361, 60, replace=False)
    b[pts[:30]], b[pts[30:]] = 1, -1
    base = summaries(diagrams(phi(b[None], 1.5)[0]))
    for g in range(8):
        s = summaries(diagrams(phi(transform_board(b, g)[None], 1.5)[0]))
        for k in base:
            assert s[k] == pytest.approx(base[k], abs=1e-8)


def test_betti_curve_counts():
    d = {"phi_H0": (np.array([[0.0, 1.0], [0.5, 2.0]]), np.array([False, False]))}
    grid = np.array([-0.1, 0.25, 0.75, 1.5, 2.5])
    assert betti_curves([d], "phi_H0", grid)[0].tolist() == [0, 1, 2, 1, 0]


def test_w1_matrix_matches_hera():
    import gudhi.hera

    rng = np.random.default_rng(1)
    dg = []
    for _ in range(6):
        x = rng.random((rng.integers(3, 12), 2))
        x[:, 1] += x[:, 0]
        dg.append(x)
    M = w1_matrix(dg, n_workers=1)
    assert np.allclose(M, M.T) and np.allclose(np.diag(M), 0)
    for i in range(6):
        for j in range(i + 1, 6):
            h = gudhi.hera.wasserstein_distance(dg[i], dg[j], order=1.0, internal_p=2.0)
            assert M[i, j] == pytest.approx(h, rel=0.01, abs=1e-6)


def test_energy_stat_and_year_block():
    rng = np.random.default_rng(2)
    x = np.r_[rng.normal(0, 1, 60), rng.normal(1.5, 1, 60)]
    D = np.abs(x[:, None] - x[None, :])
    lab = np.r_[np.zeros(60, bool), np.ones(60, bool)]
    assert energy_stat(D, lab) > 0.5
    years = np.r_[np.repeat([1, 2, 3], 20), np.repeat([4, 5, 6], 20)]
    obs, p, n = energy_year_block_test(D, years, [1, 2, 3], [4, 5, 6])
    assert obs == pytest.approx(energy_stat(D, lab))
    # energy is symmetric in the two groups, so with 3 vs 3 years the observed split and its mirror
    # are both the most extreme of C(6,3) = 20 relabelings
    assert n == 20 and p == pytest.approx(2 / 20)
