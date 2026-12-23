import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from goera.classify import crossfit_llr, make_cohort, nb_interval, prefix_llr
from goera.features import F2_COLS, LINE, board_features, group_stats, tda_features
from goera.symmetry import transform_board


def board(black=(), white=()):
    b = np.zeros((19, 19), dtype=np.int8)
    for r, c in black:
        b[r, c] = 1
    for r, c in white:
        b[r, c] = -1
    return b


def test_lines():
    assert LINE[0] == 1 and LINE[18] == 1 and LINE[19 * 2 + 3] == 3 and LINE[19 * 9 + 9] == 10


def test_group_stats_hand_boards():
    assert group_stats(board(black=[(9, 9)]), 1) == (1, 4.0, 4, 0)
    assert group_stats(board(black=[(0, 0)]), 1) == (1, 2.0, 2, 0)
    assert group_stats(board(black=[(9, 9), (9, 10)]), 1) == (1, 6.0, 6, 0)
    # white corner stone with black on (0, 1): one liberty left -> atari
    assert group_stats(board(black=[(0, 1)], white=[(0, 0)]), -1) == (1, 1.0, 1, 1)
    # shared liberty counted once per group; two separate black stones
    ng, lm, lmin, at = group_stats(board(black=[(5, 5), (5, 7)]), 1)
    assert (ng, lm, lmin, at) == (2, 4.0, 4, 0)
    assert group_stats(board(), 1) == (0, 0.0, 0, 0)


def test_board_features_counts_and_d4_invariance():
    rng = np.random.default_rng(1)
    B = rng.choice(np.array([-1, 0, 0, 0, 1], dtype=np.int8), size=(6, 361))
    caps = rng.integers(0, 5, size=(6, 2))
    F = board_features(B, caps, 1.5, 0.1)
    line_cols = [c for c in F2_COLS if c.startswith("stones_b_")]
    assert np.array_equal(F[line_cols].sum(axis=1).to_numpy(), (B == 1).sum(1))
    assert np.array_equal(F[["caps_b", "caps_w"]].to_numpy(), caps)
    T3 = tda_features(B, 1.5)
    for g in range(8):
        Bg = transform_board(B, g)
        assert np.allclose(board_features(Bg, caps, 1.5, 0.1).to_numpy(), F.to_numpy())
        assert np.allclose(tda_features(Bg, 1.5).to_numpy(), T3.to_numpy(), atol=1e-9)


def test_prefix_llr_hand_values():
    ids = np.array([[1], [1], [2], [1]])
    y = np.array([1, 1, 0, 0])
    out = prefix_llr(ids, y, np.array([[1], [2], [9]]), alpha=1.0)
    V = 3  # two seen prefixes + unseen bucket; n1 = n0 = 2
    assert out[0, 0] == pytest.approx(np.log(3 / (2 + V)) - np.log(2 / (2 + V)))
    assert out[1, 0] == pytest.approx(np.log(1 / 5) - np.log(2 / 5))
    assert out[2, 0] == pytest.approx(0.0)


def test_crossfit_llr_has_no_leakage():
    """All prefixes unique: an in-sample LLR separates the training rows perfectly,
    while cross-fitted training features carry no label information (AUC 0.5)."""
    n = 400
    ids = np.arange(n * 2).reshape(n, 2)
    y = np.tile([0, 1], n // 2)
    strata = y.copy()
    tr, te = np.arange(300), np.arange(300, 400)
    naive = prefix_llr(ids[tr], y[tr], ids[tr], 1.0)
    assert roc_auc_score(y[tr], naive[:, 0]) == pytest.approx(1.0)
    Xtr, Xte = crossfit_llr(ids, y, strata, tr, te, 1.0, 5, 0)
    assert roc_auc_score(y[tr], Xtr[:, 0]) == pytest.approx(0.5, abs=0.06)
    assert roc_auc_score(y[te], Xte[:, 0]) == pytest.approx(0.5)


def test_nb_interval():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    m, lo, hi, p = nb_interval(x, 0.25)
    se = np.sqrt((1 / 4 + 0.25) * x.var(ddof=1))
    assert m == 2.5 and hi - m == pytest.approx(3.182446305 * se, rel=1e-6) and m - lo == pytest.approx(hi - m)
    assert nb_interval(np.full(5, 0.7), 0.25)[1:3] == (0.7, 0.7)


def test_make_cohort_balanced():
    import pandas as pd

    rng = np.random.default_rng(0)
    g = pd.DataFrame({"game_id": [f"g{i:04d}" for i in range(700)],
                      "year": np.repeat([2010, 2011, 2018, 2019, 2020], [100, 120, 160, 160, 160])})
    coh, per = make_cohort(g, [2010, 2011], [2018, 2019, 2020], rng)
    assert per == 100
    assert (coh.label == 0).sum() == 200 and (coh.label == 1).sum() == 200
    assert coh.groupby("year").size().to_dict() == {2010: 100, 2011: 100, 2018: 67, 2019: 67, 2020: 66}
