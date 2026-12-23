import numpy as np
import pytest

from goera.powerlaw_fit import clauset, heaps_fit, heaps_perm, rarefaction, zipf_mandelbrot, zipf_ols


@pytest.fixture(scope="module")
def zipf1_counts():
    """Synthetic Zipf sample with alpha = 1: p(r) ~ 1/r over R = 10^4 ranks, 10^7 tokens."""
    rng = np.random.default_rng(0)
    r = np.arange(1, 10_001)
    p = 1 / r
    return rng.multinomial(10_000_000, p / p.sum())


def test_zipf_ols_alpha1(zipf1_counts):
    est = zipf_ols(zipf1_counts, r_fit=100)
    assert est["alpha"] == pytest.approx(1.0, abs=0.05)
    assert est["r2"] > 0.99


def test_zipf_mle_alpha1(zipf1_counts):
    est = zipf_mandelbrot(zipf1_counts, fit_b=False)
    assert est["alpha"] == pytest.approx(1.0, abs=0.05)
    assert est["se_alpha"] > 0


def test_zipf_mandelbrot_recovers_b():
    rng = np.random.default_rng(1)
    r = np.arange(1, 2001)
    p = (r + 5.0) ** -1.2
    counts = rng.multinomial(5_000_000, p / p.sum())
    est = zipf_mandelbrot(counts, fit_b=True)
    assert est["alpha"] == pytest.approx(1.2, abs=0.05)
    assert est["b"] == pytest.approx(5.0, abs=1.0)
    zipf = zipf_mandelbrot(counts, fit_b=False)
    assert est["aic"] < zipf["aic"]  # the Mandelbrot shift is detected


@pytest.mark.parametrize("a", [2.0, 2.5])
def test_clauset_tau(a):
    x = np.random.default_rng(2).zipf(a, 50_000)
    est = clauset(x, min_tail=50)
    assert est["tau"] == pytest.approx(a, abs=0.05)
    assert est["n_tail"] >= 50


def test_rarefaction_matches_permutations():
    rng = np.random.default_rng(3)
    ids = rng.zipf(1.8, 20_000) % 3000
    _, counts = np.unique(ids, return_counts=True)
    grid = np.array([100, 1000, 5000, 15_000, 20_000])
    exact = rarefaction(counts, grid)
    perms = heaps_perm(ids, grid, 400, rng)
    mean, se = perms.mean(0), perms.std(0, ddof=1) / np.sqrt(len(perms))
    # exact expectation within 4 Monte-Carlo standard errors of the permutation mean, and within 1.5%
    assert np.all(np.abs(exact - mean) <= 4 * se + 1e-9)
    assert np.allclose(exact, mean, rtol=0.015)
    assert exact[-1] == counts.size


def test_heaps_fit():
    n = np.logspace(3, 5, 30)
    est = heaps_fit(n, 3.0 * n**0.6, n_min=1000)
    assert est["beta"] == pytest.approx(0.6, abs=1e-6) and est["K"] == pytest.approx(3.0, rel=1e-6)
