import numpy as np

from sol.engine.cards import parse
from sol.engine.equity import (equity_exact, equity_mc, equity_vs_random, hand_class,
                               preflop_top_frac)


def test_river_is_0_half_or_1():
    board = parse("2c 7d 9h Js Kc")
    assert equity_exact(parse("Ac Ad"), parse("3c 4d"), board) == 1.0
    assert equity_exact(parse("3c 4d"), parse("Ac Ad"), board) == 0.0
    assert equity_exact(parse("3c 4d"), parse("3h 4s"), board) == 0.5


def test_symmetry_and_mc_close_to_exact():
    rng = np.random.default_rng(0)
    for _ in range(20):
        d = rng.permutation(52)[:7]
        h, v, b = d[:2], d[2:4], d[4:]
        e = equity_exact(h, v, b)
        assert abs(e + equity_exact(v, h, b) - 1) < 1e-12
        assert abs(equity_mc(h, v, b, 20_000, rng) - e) < 0.02


def test_known_turn_count():
    # AKhh vs QQ on 2h 7h Ts 3c: 9 hearts + 3 aces + 3 kings win = 15 of 44 rivers
    e = equity_exact(parse("Ah Kh"), parse("Qc Qd"), parse("2h 7h Ts 3c"))
    assert abs(e - 15 / 44) < 1e-12


def test_vs_random_bounds_and_order():
    rng = np.random.default_rng(1)
    aa = equity_vs_random(parse("Ac Ad"), (), 5_000, rng)
    trash = equity_vs_random(parse("7c 2d"), (), 5_000, rng)
    assert 0.8 < aa < 0.9 and 0.25 < trash < 0.4


def test_hand_classes_and_top_frac():
    classes = [hand_class(a, b) for a in range(52) for b in range(a + 1, 52)]
    counts = np.bincount(classes, minlength=169)
    assert sorted(set(counts)) == [4, 6, 12] and len(set(classes)) == 169
    assert preflop_top_frac(*parse("Ac Ad")) < 0.01
    assert preflop_top_frac(*parse("7c 2d")) > 0.95
