import numpy as np
import pytest

from goera.entropy import js_profiles, yearly_profiles
from goera.stats import holm, n_relabelings, perm_test, year_boot_diff, year_perm_p


def test_year_perm_p_exact():
    pre = np.array([0.0, 0.0, 0.0])
    post = np.array([1.0, 1.0, 1.0])
    # the observed split is the most extreme of C(6,3) = 20 relabelings, and so is its mirror
    assert year_perm_p(pre, post) == pytest.approx(2 / 20)
    assert n_relabelings(3, 3) == 20
    # no difference -> p = 1
    assert year_perm_p(np.array([1.0, 2.0]), np.array([2.0, 1.0])) == pytest.approx(1.0)


def test_year_perm_p_vectorised_over_k():
    rng = np.random.default_rng(0)
    pre, post = rng.normal(size=(6, 4)), rng.normal(size=(8, 4)) + np.array([0, 0, 3, 0])
    p = year_perm_p(pre, post)
    assert p.shape == (4,)
    for k in range(4):
        assert p[k] == pytest.approx(year_perm_p(pre[:, k], post[:, k]))
    assert p[2] < 0.01


def test_year_boot_diff():
    rng = np.random.default_rng(1)
    pre, post = np.full((6, 3), 1.0), np.full((8, 3), 1.5)
    d, lo, hi = year_boot_diff(pre, post, 2000, rng)
    assert np.allclose(d, 0.5) and np.allclose(lo, 0.5) and np.allclose(hi, 0.5)


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(holm([0.5]), [0.5])


def test_perm_test_detects_shift():
    rng = np.random.default_rng(2)
    x = np.r_[rng.normal(0, 1, 50), rng.normal(2, 1, 50)]
    lab = np.r_[np.zeros(50), np.ones(50)]
    obs, p = perm_test(x, lab, 500, rng)
    assert obs > 1 and p == pytest.approx(1 / 501)


def test_profiles_shapes_and_no_overlap():
    rng = np.random.default_rng(3)
    G = 1200
    years = np.repeat(np.arange(2010, 2016), G // 6)
    M = rng.integers(0, 4, size=(G, 5))
    P = np.cumsum(M, axis=1)  # monotone fake "IDs" are fine for shape checks
    prof = yearly_profiles(P, years, [2010, 2011], N=150, B=3, seed=0)
    assert prof["H_mm"].shape == (2, 3, 6)
    assert np.all(prof["c_prev"][:, :, 1] == pytest.approx(1 / 150))
    js = js_profiles(P, years, [2010, 2015], list(range(2010, 2016)), N=120, B=2, seed=0)
    assert js["js"].shape == (2, 2, 6) and js["floor"].shape == (2, 6)
    assert np.nanmax(js["js"]) <= 1 and np.nanmin(js["js"]) >= 0
