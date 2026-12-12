import numpy as np
import pytest
from numba import njit
from treys import Card, Evaluator

from sol.engine.cards import parse, show
from sol.engine.evaluator import evaluate


def ev(s):
    return evaluate(np.array(parse(s), dtype=np.int64))


@njit(cache=True)
def _category_counts_5():
    counts = np.zeros(9, np.int64)
    h = np.empty(5, np.int64)
    for a in range(52):
        for b in range(a + 1, 52):
            for c in range(b + 1, 52):
                for d in range(c + 1, 52):
                    for e in range(d + 1, 52):
                        h[0], h[1], h[2], h[3], h[4] = a, b, c, d, e
                        counts[evaluate(h) >> 20] += 1
    return counts


def test_exhaustive_5card_category_counts():
    expected = [1_302_540, 1_098_240, 123_552, 54_912, 10_200, 5_108, 3_744, 624, 40]
    assert _category_counts_5().tolist() == expected


# (better, worse) or (a, b, "=") for a split
ORDER = [
    ("6c 5d 4h 3s 2c", "Ac 2d 3h 4s 5c"),             # 6-high straight > wheel
    ("Ac 2d 3h 4s 5c", "Ac Ad Kh Qs Jc"),             # wheel > pair
    ("Ac 2c 3c 4c 5c", "Ks Kd Kh Kc 2s"),             # steel wheel > quads
    ("Ac 2c 3c 4c 5c", "Ah Kh Qh Jh 9h"),             # steel wheel > flush
    ("6c 2c 3c 4c 5c", "Ac 2c 3c 4c 5c"),             # 6-high SF > steel wheel
    ("Ah Kh Qh Jh Th", "Kh Qh Jh Th 9h"),             # royal > K-high SF
    ("2h 4h 6h 8h Th", "As Kd Qh Jc Tc"),             # flush > straight
    ("Ah Kh Qh Jh 9h", "Ah Kh Qh Jh 8h"),             # flush kicker
    ("2c 2d 2h 3s 3c", "Ah Kh Qh Jh 9h"),             # full house > flush
    ("3c 3d 3h 2s 2c", "2c 2d 2h As Ac"),             # FH: trips rank first
    ("3c 3d 3h As Ac", "3c 3d 3h Ks Kc"),             # FH: pair second
    ("Ks Kd Kh Kc 2s 3d 4h", "Ac Ad Ah 2s 2d 2h 3c"), # quads > aces full
    ("Ks Kd Kh Kc Ah", "Ks Kd Kh Kc Qh"),             # quad kicker
    ("9c 9d 9h As 2c", "8c 8d 8h As Kc"),             # trips rank
    ("9c 9d 9h As 2c", "9c 9d 9h Ks Qc"),             # trips kicker
    ("Ac Ad 2h 2s 3c", "Kc Kd Qh Qs Jc"),             # two pair: top pair
    ("Ac Ad 3h 3s 2c", "Ac Ad 2h 2s Kc"),             # two pair: second pair
    ("Ac Ad 3h 3s 5c", "Ac Ad 3h 3s 4c"),             # two pair kicker
    ("Ac Ad Kh 3s 2c", "Ac Ad Qh Js Tc"),             # pair kicker decides
    ("Ac Ad Kh Qs 3c", "Ac Ad Kh Qs 2c"),             # third pair kicker
    ("2c 2d 5h 4s 3c", "Ac Kd Qh Js 9c"),             # any pair > high card
    ("Ac Kd Qh Js 9c", "Ac Kd Qh Js 8c"),             # high card fifth kicker
    # 7-card cases
    ("Ac Ad Kh Ks Qc Qd 2h", "Ac Ad Kh Ks Jc Jd Th"),   # three pairs: Q kicker > J kicker
    ("7c 7d 7h 5s 5c 5d 2h", "7c 7d 7h 4s 4c Ad Kh"),   # two trips -> 7s full of 5s
    ("Ah Kd 2c 2d 3h 3s 9c", "Qh Jd 2c 2d 3h 3s 9c"),   # counterfeit-ish: A kicker
    ("4h 4d 2c 2d 3h 3s 9c", "Ah Kd 2c 2d 3h 3s 9c"),   # 4s up counterfeits the 3s-2s
    ("As Ks Qs Js Ts 2d 2h", "As Ks Qs Js 9s Ad Ah"),   # royal > A-high flush with trips
    ("9c 8d 7h 6s 5c Ad Kd", "Ac Ad Kh Ks Qc Qd Js"),   # straight > two pair (3 pairs)
]
SPLITS = [
    ("Ac Kd 2h 3s 4c 5d 6h", "Qc Jd 2h 3s 4c 5d 6h"),   # board plays (straight)
    ("Ac Ad Kh Ks Qc Qd 2h", "Ac Ad Kh Ks Qc 2d 3h"),   # same best five: AAKKQ
    ("2c 3c Ah Ad Kh Ks Qc", "4c 5d Ah Ad Kh Ks Qc"),   # board two pair + Q
]


@pytest.mark.parametrize("a,b", ORDER)
def test_ordering(a, b):
    assert ev(a) > ev(b), (a, b)


@pytest.mark.parametrize("a,b", SPLITS)
def test_splits(a, b):
    assert ev(a) == ev(b), (a, b)


def test_treys_cross_check():
    rng = np.random.default_rng(0)
    t = Evaluator()
    mismatches = 0
    for _ in range(100_000):
        d = rng.permutation(52)[:9]
        board, h1, h2 = d[:5], d[5:7], d[7:9]
        ours = np.sign(evaluate(np.r_[h1, board]) - evaluate(np.r_[h2, board]))
        tb = [Card.new(show(c)) for c in board]
        theirs = np.sign(t.evaluate(tb, [Card.new(show(c)) for c in h1])
                         - t.evaluate(tb, [Card.new(show(c)) for c in h2]))
        mismatches += ours != -theirs
    assert mismatches == 0
