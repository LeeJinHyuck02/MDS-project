import numpy as np

from goera.openings import early_33_invasion, first_move_33, signatures, white_first_relation
from goera.symmetry import TRANSFORMS

D16, Q16, Q4, D4 = 3 * 19 + 3, 3 * 19 + 15, 15 * 19 + 15, 15 * 19 + 3   # the four 4-4 points
C17, R3 = 2 * 19 + 2, 16 * 19 + 16                                       # 3-3 points (top-left, bottom-right)


def test_white_first_relation():
    assert white_first_relation(D16, Q4) == "diagonal corner"
    assert white_first_relation(D16, Q16) == "adjacent corner"
    assert white_first_relation(D16, D4) == "adjacent corner"
    assert white_first_relation(D16, C17) == "same corner"
    assert white_first_relation(D16, 180) == "other"  # tengen is on the centre lines
    assert white_first_relation(D16, 361) == "other"  # pass


def test_early_33_invasion():
    # B D16, W Q4, B Q16, W D4, B R3 (3-3 under White's Q4 hoshi) -> move 5
    assert early_33_invasion([D16, Q4, Q16, D4, R3]) == 5
    # same point but the hoshi above it is Black's own stone -> not an invasion
    assert early_33_invasion([Q4, D16, Q16, D4, R3]) == 0
    # White invades Black's D16 at move 6
    assert early_33_invasion([D16, Q4, Q16, D4, 100, C17]) == 6
    # beyond the 20-move window
    assert early_33_invasion([D16, Q4] + [100 + i for i in range(20)] + [R3]) == 0


def test_signatures_are_d4_invariant():
    games = [[D16, Q4, Q16, D4, R3], [C17, Q16, D4, Q4, 100], [D16, Q16, 100, 101]]
    base = signatures(games)
    for g in range(8):
        sg = signatures([TRANSFORMS[g][np.array(m)].tolist() for m in games])
        for key in base:
            assert np.array_equal(sg[key], base[key])
    assert list(base["first_33"]) == [False, True, False]
    assert first_move_33([C17]) and not first_move_33([D16])
