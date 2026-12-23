import numpy as np
import pytest

from goera import patterns as P
from goera.symmetry import (PASS, PAD, TRANSFORMS, canon_bruteforce, canonical_prefixes, compose_table,
                            inverse, prefix_ids, transform_board)


def canon(seq):
    return [int(x) for x in canonical_prefixes(np.array([seq]))[0]]


# ---------------------------------------------------------------- group axioms
def test_transforms_are_distinct_permutations():
    assert len({tuple(t) for t in TRANSFORMS}) == 8
    for t in TRANSFORMS:
        assert sorted(t[:361]) == list(range(361))
        assert t[PASS] == PASS and t[PAD] == PAD


def test_identity_closure_inverse():
    assert np.array_equal(TRANSFORMS[0], np.arange(363))
    C = compose_table()  # raises if not closed
    assert C.shape == (8, 8)
    for g in range(8):
        h = inverse(g)
        assert C[g, h] == 0 and C[h, g] == 0


# ---------------------------------------------------------------- hand-checked canonical forms
@pytest.mark.parametrize("seq,expected", [
    ([60], [60]),             # 3-3 point; images 60, 72, 300, 288
    ([59], [41]),             # 3-4 point -> its transpose
    ([180, 319], [180, 41]),  # tengen keeps all 8; 319 -> 41 under rot180
    ([60, 287], [60, 53]),    # 3-3 keeps {e, transpose}
    ([72, 0], [60, 18]),      # argmin set {rot270, flip_h}: second move 342 vs 18
])
def test_hand_cases(seq, expected):
    assert canon(seq) == expected
    assert list(canon_bruteforce(seq)) == expected


# ---------------------------------------------------------------- random sequences
@pytest.fixture(scope="module")
def random_seqs():
    rng = np.random.default_rng(0)
    G, K = 1000, 20
    M = rng.integers(0, 361, size=(G, K))
    # include passes and on-axis / diagonal points so stabilisers are non-trivial
    M[rng.random((G, K)) < 0.05] = PASS
    diag = np.array([r * 19 + r for r in range(19)] + [r * 19 + 9 for r in range(19)])
    mask = rng.random((G, K)) < 0.15
    M[mask] = rng.choice(diag, size=mask.sum())
    return M


def test_vectorised_equals_bruteforce(random_seqs):
    C = canonical_prefixes(random_seqs)
    for i in range(0, len(random_seqs), 7):
        for k in (1, 2, 3, 5, 10, 20):
            assert tuple(int(x) for x in C[i, :k]) == canon_bruteforce(random_seqs[i, :k])


def test_invariance_under_d4(random_seqs):
    C = canonical_prefixes(random_seqs)
    for g in range(8):
        Cg = canonical_prefixes(TRANSFORMS[g][random_seqs])
        assert np.array_equal(C, Cg)


def test_prefix_consistency(random_seqs):
    C = canonical_prefixes(random_seqs)
    for k in range(2, 21):
        Ck = canonical_prefixes(random_seqs[:, :k])
        Ck1 = canonical_prefixes(random_seqs[:, : k - 1])
        assert np.array_equal(Ck[:, : k - 1], Ck1)
        assert np.array_equal(C[:, :k], Ck)


def test_prefix_ids_nest():
    rng = np.random.default_rng(1)
    # few distinct openings so that prefixes collide often
    base = rng.integers(0, 361, size=(30, 20))
    M = base[rng.integers(0, 30, size=2000)].copy()
    M[:, 5:] = np.where(rng.random((2000, 15)) < 0.5, M[:, 5:], rng.integers(0, 361, size=(2000, 15)))
    g = rng.integers(0, 8, size=2000)
    M = np.stack([TRANSFORMS[gi][row] for gi, row in zip(g, M)])
    ids = prefix_ids(canonical_prefixes(M))
    for k in range(1, 20):
        # equal id at depth k+1 implies equal id at depth k
        pairs = {}
        for a, b in zip(ids[:, k], ids[:, k - 1]):
            assert pairs.setdefault(a, b) == b
    # symmetric copies get identical ids
    ids2 = prefix_ids(canonical_prefixes(np.concatenate([M[:1], TRANSFORMS[3][M[:1]]])))
    assert np.array_equal(ids2[0], ids2[1])


def test_transform_board_matches_moves():
    rng = np.random.default_rng(2)
    pts = rng.choice(361, size=40, replace=False)
    b = np.zeros(361, dtype=np.int8)
    b[pts[:20]] = 1
    b[pts[20:]] = -1
    for g in range(8):
        bg = transform_board(b, g)
        assert np.array_equal(np.flatnonzero(bg == 1), np.sort(TRANSFORMS[g][pts[:20]]))
        assert np.array_equal(np.flatnonzero(bg == -1), np.sort(TRANSFORMS[g][pts[20:]]))


# ---------------------------------------------------------------- 3x3 pattern table
def test_pattern_orbit_counts():
    assert len(np.unique(P.CANON3)) == 8740  # Burnside: (4^8 + 2*4^2 + 4^4 + 4*4^5) / 8
    valid = [c for c in range(4**8) if P.geometrically_valid(c)]
    assert len(np.unique(P.CANON3[valid])) == 1107  # 954 interior + 135 edge + 18 corner
    # orbit-counting lemma on the valid subset (checks the action preserves validity)
    fix = sum(int((P.transform_code(np.array(valid), g) == np.array(valid)).sum()) for g in range(8))
    assert fix / 8 == 1107


def test_pattern_invariance():
    codes = np.arange(0, 4**8, 37)
    for g in range(8):
        assert np.array_equal(P.CANON3[codes], P.CANON3[P.transform_code(codes, g)])
