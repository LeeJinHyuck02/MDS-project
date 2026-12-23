import numpy as np
import pytest

from goera.entropy import LN2, depth_profile, js_divergence, js_ids, miller_madow, plugin_entropy
from goera.symmetry import TRANSFORMS, canonical_prefixes, prefix_ids


@pytest.mark.parametrize("m", [1, 2, 8, 1000])
def test_uniform(m):
    assert plugin_entropy(np.full(m, 5)) == pytest.approx(np.log2(m), abs=1e-12)


def test_miller_madow_single_category():
    assert miller_madow([7]) == 0.0


def test_miller_madow_value():
    assert plugin_entropy([3, 1]) == pytest.approx(0.811278, abs=1e-6)
    assert miller_madow([3, 1]) == pytest.approx(0.991615, abs=1e-6)
    assert miller_madow([3, 1]) - plugin_entropy([3, 1]) == pytest.approx(1 / (8 * LN2), abs=1e-12)
    assert miller_madow([3, 0, 1, 0]) == miller_madow([3, 1])  # zeros ignored


def test_chain_rule_plugin():
    rng = np.random.default_rng(0)
    x1 = rng.integers(0, 5, 4000)
    x2 = (x1 + rng.integers(0, 3, 4000)) % 7
    joint = np.unique(np.stack([x1, x2], 1), axis=0, return_counts=True)[1]
    h1 = plugin_entropy(np.unique(x1, return_counts=True)[1])
    hc = 0.0
    for v in np.unique(x1):
        sel = x2[x1 == v]
        hc += sel.size / x1.size * plugin_entropy(np.unique(sel, return_counts=True)[1])
    assert plugin_entropy(joint) == pytest.approx(h1 + hc, abs=1e-12)


def test_depth_profile_chain_rule_with_mm():
    rng = np.random.default_rng(1)
    M = rng.integers(0, 4, size=(500, 6)) * 20 + 60  # few distinct moves -> collisions
    ids = prefix_ids(canonical_prefixes(M))
    prof = depth_profile(ids)
    N = ids.shape[0]
    for k in range(2, 7):
        h_k = plugin_entropy(np.unique(ids[:, k - 1], return_counts=True)[1])
        h_k1 = plugin_entropy(np.unique(ids[:, k - 2], return_counts=True)[1])
        expected = (h_k - h_k1) + (prof["m"][k] - prof["m"][k - 1]) / (2 * N * LN2)
        assert prof["H_cond"][k] == pytest.approx(expected, abs=1e-12)
    assert prof["c_prev"][1] == pytest.approx(1 / N)
    assert prof["c_prev"][3] == pytest.approx(prof["m"][2] / N)


def test_symmetric_copies_have_zero_entropy():
    rng = np.random.default_rng(2)
    game = rng.integers(0, 361, size=20)
    M = np.stack([TRANSFORMS[g][game] for g in range(8)])
    prof = depth_profile(prefix_ids(canonical_prefixes(M)))
    assert np.allclose(prof["H_mm"], 0.0)


def test_js():
    assert js_divergence([1, 2, 3], [2, 4, 6]) == pytest.approx(0.0, abs=1e-12)
    assert js_divergence([1, 0], [0, 1]) == pytest.approx(1.0, abs=1e-12)
    assert js_divergence([1, 0], [1, 1]) == pytest.approx(0.311278, abs=1e-6)
    a, b = np.array([3, 1, 4, 1, 5]), np.array([9, 2, 6, 5, 3])
    assert js_divergence(a, b) == pytest.approx(js_divergence(b, a), abs=1e-12)
    assert js_ids([1, 1, 2], [2, 2, 1]) == pytest.approx(js_divergence([2, 1], [1, 2]), abs=1e-12)
    assert js_ids([5, 5], [7, 7]) == pytest.approx(1.0)


def test_reliability_flag_hand_example():
    # 4 games: S_1 all the same (60), S_2 two distinct, S_3 four distinct.
    # (72 and 288 are transposes, and 60/300 are fixed by transpose, so [60,300,72] ~ [60,300,288];
    #  game 2 therefore ends on tengen.)
    M = np.array([[60, 300, 72], [60, 300, 180], [60, 288, 72], [60, 288, 300]])
    prof = depth_profile(prefix_ids(canonical_prefixes(M)))
    assert list(prof["m"][1:]) == [1, 2, 4]
    assert prof["c_prev"][2] == pytest.approx(0.25)
    assert prof["c_prev"][3] == pytest.approx(0.5)
