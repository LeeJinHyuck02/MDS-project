import numpy as np
import pytest

from goera.io_sgf import parse_date, parse_sgf
from goera.patterns import CANON3
from goera.replay import replay_game
from goera.symmetry import TRANSFORMS, transform_board

CAPTURE = "(;GM[1]FF[4]SZ[19]KM[6.5]DT[2019-05-11,12]PB[x]PW[y];B[jb];W[ja];B[kb];W[ka];B[ia];W[pd];B[la])"
KO_LEGAL = "(;GM[1]FF[4]SZ[19];B[cb];W[db];B[bc];W[ec];B[cd];W[dd];B[pp];W[cc];B[dc];W[pd];B[dp];W[cc])"
KO_ILLEGAL = "(;GM[1]FF[4]SZ[19];B[cb];W[db];B[bc];W[ec];B[cd];W[dd];B[pp];W[cc];B[dc];W[cc])"
SUICIDE = "(;GM[1]FF[4]SZ[19];B[pp];W[ba];B[dp];W[ab];B[aa])"
OCCUPIED = "(;GM[1]FF[4]SZ[19];B[pp];W[pp])"
PASS = "(;GM[1]FF[4]SZ[19];B[pp];W[];B[dd];W[tt])"


def moves_of(sgf: str) -> list[int]:
    row = parse_sgf("test.sgf", sgf.encode())
    assert row.get("error") is None, row
    return row["moves"]


def at(board, r, c):
    return int(board[r * 19 + c])


def test_capture():
    row = parse_sgf("t.sgf", CAPTURE.encode())
    assert row["moves"] == [28, 9, 29, 10, 8, 72, 11]
    assert row["date"] == "2019-05-11" and row["year"] == 2019 and row["komi"] == 6.5
    r5 = replay_game(row["moves"], snap_at=(5,))
    b5 = r5.snaps[5]
    assert at(b5, 0, 9) == -1 and at(b5, 0, 10) == -1  # white pair in atari, last liberty (0,11)
    r = replay_game(row["moves"], snap_at=(7,))
    b = r.snaps[7]
    assert r.illegal is None
    assert at(b, 0, 9) == 0 and at(b, 0, 10) == 0
    for rc in [(1, 9), (1, 10), (0, 8), (0, 11)]:
        assert at(b, *rc) == 1
    assert at(b, 3, 15) == -1
    assert int((b != 0).sum()) == 5
    assert r.caps[7] == (2, 0)


def test_ko_legal_and_pattern():
    mv = moves_of(KO_LEGAL)
    assert mv == [21, 22, 39, 42, 59, 60, 300, 40, 41, 72, 288, 40]
    r9 = replay_game(mv, snap_at=(9,))
    assert at(r9.snaps[9], 2, 2) == 0 and at(r9.snaps[9], 2, 3) == 1
    r = replay_game(mv, snap_at=(12,), pat_upto=250)
    assert r.illegal is None
    b = r.snaps[12]
    assert sorted(np.flatnonzero(b == -1).tolist()) == sorted([22, 42, 60, 40, 72])
    assert sorted(np.flatnonzero(b == 1).tolist()) == sorted([21, 39, 59, 300, 288])
    assert at(b, 2, 3) == 0
    assert r.caps[12] == (1, 1)
    digits = [1, 2, 0, 2, 2, 1, 2, 0]
    code = sum(d << (2 * i) for i, d in enumerate(digits))
    assert r.pats[8] == CANON3[code]


@pytest.mark.parametrize("sgf,kind,at_move", [
    (KO_ILLEGAL, "ko", 10),
    (SUICIDE, "suicide", 5),
    (OCCUPIED, "occupied", 2),
])
def test_illegal(sgf, kind, at_move):
    r = replay_game(moves_of(sgf))
    assert r.illegal == kind and r.illegal_at == at_move


def test_pass():
    mv = moves_of(PASS)
    assert mv == [300, 361, 60, 361]
    r = replay_game(mv, snap_at=(4,), pat_upto=10)
    assert r.illegal is None
    assert r.pats[1] == -1 and r.pats[3] == -1
    assert int((r.snaps[4] == 1).sum()) == 2


def test_equivariance():
    mv = np.array(moves_of(KO_LEGAL) + [180, 181, 199, 200])
    base = replay_game(mv.tolist(), snap_at=(12, 16), pat_upto=250)
    for g in range(8):
        r = replay_game(TRANSFORMS[g][mv].tolist(), snap_at=(12, 16), pat_upto=250)
        assert np.array_equal(r.pats, base.pats)
        for n in (12, 16):
            assert np.array_equal(r.snaps[n], transform_board(base.snaps[n], g))


@pytest.mark.parametrize("dt,expected", [
    ("1998", (None, 1998, "year")),
    ("2019-05-11,2019-05-12", ("2019-05-11", 2019, "day")),
    ("2019-05-11,12", ("2019-05-11", 2019, "day")),
    ("2019-05", (None, 2019, "month")),
    ("garbage", (None, None, None)),
    (None, (None, None, None)),
])
def test_parse_date(dt, expected):
    assert parse_date(dt) == expected
