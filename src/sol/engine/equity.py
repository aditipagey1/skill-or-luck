"""Hold'em equity: exact enumeration, Monte Carlo, and vs a random hand.

Equity counts a tie as 0.5. Monte Carlo kernels are seeded per call from a
numpy Generator, so results follow the caller's SeedSequence stream.
Run `python -m sol.engine.equity` to rebuild configs/preflop_equity.npy.
"""
import pathlib

import numpy as np
import yaml
from numba import njit

from sol.engine.evaluator import evaluate

ROOT = pathlib.Path(__file__).resolve().parents[3]
PREFLOP_PATH = ROOT / "configs" / "preflop_equity.npy"


@njit(cache=True)
def _deck_without(dead):
    alive = np.ones(52, np.bool_)
    for c in dead:
        alive[c] = False
    return np.nonzero(alive)[0].astype(np.int64)


@njit(cache=True)
def _score(h7, v7):
    a, b = evaluate(h7), evaluate(v7)
    return 1.0 if a > b else (0.0 if a < b else 0.5)


@njit(cache=True)
def _setup(hero, vill, board):
    h7 = np.empty(7, np.int64)
    v7 = np.empty(7, np.int64)
    h7[0], h7[1], v7[0], v7[1] = hero[0], hero[1], vill[0], vill[1]
    for i in range(len(board)):
        h7[2 + i] = board[i]
        v7[2 + i] = board[i]
    return h7, v7


@njit(cache=True)
def _exact(hero, vill, board):
    h7, v7 = _setup(hero, vill, board)
    deck = _deck_without(np.concatenate((hero, vill, board)))
    k, m, nb = 5 - len(board), len(deck), 2 + len(board)
    if k == 0:
        return _score(h7, v7)
    idx = np.arange(k)
    total, count = 0.0, 0
    while True:
        for i in range(k):
            h7[nb + i] = deck[idx[i]]
            v7[nb + i] = deck[idx[i]]
        total += _score(h7, v7)
        count += 1
        # next k-combination of range(m)
        i = k - 1
        while i >= 0 and idx[i] == m - k + i:
            i -= 1
        if i < 0:
            return total / count
        idx[i] += 1
        for j in range(i + 1, k):
            idx[j] = idx[j - 1] + 1


@njit(cache=True)
def _mc(hero, vill, board, n, seed):
    np.random.seed(seed)
    h7, v7 = _setup(hero, vill, board)
    deck = _deck_without(np.concatenate((hero, vill, board)))
    k, m, nb = 5 - len(board), len(deck), 2 + len(board)
    total = 0.0
    for _ in range(n):
        for i in range(k):  # partial Fisher-Yates: sample without replacement
            j = np.random.randint(i, m)
            deck[i], deck[j] = deck[j], deck[i]
            h7[nb + i] = deck[i]
            v7[nb + i] = deck[i]
        total += _score(h7, v7)
    return total / n


@njit(cache=True)
def _vs_random(hero, board, n, seed):
    np.random.seed(seed)
    h7, v7 = _setup(hero, hero, board)
    deck = _deck_without(np.concatenate((hero, board)))
    k, m, nb = 5 - len(board), len(deck), 2 + len(board)
    total = 0.0
    for _ in range(n):
        for i in range(k + 2):
            j = np.random.randint(i, m)
            deck[i], deck[j] = deck[j], deck[i]
        v7[0], v7[1] = deck[0], deck[1]
        for i in range(k):
            h7[nb + i] = deck[2 + i]
            v7[nb + i] = deck[2 + i]
        total += _score(h7, v7)
    return total / n


def _arr(x):
    return np.asarray(x, dtype=np.int64)


def _seed(rng):
    return int(rng.integers(2**62))


def equity_exact(hero2, vill2, board=()):
    return _exact(_arr(hero2), _arr(vill2), _arr(board))


def equity_mc(hero2, vill2, board, n_samples, rng):
    return _mc(_arr(hero2), _arr(vill2), _arr(board), n_samples, _seed(rng))


def equity_vs_random(hero2, board, n_samples, rng):
    return _vs_random(_arr(hero2), _arr(board), n_samples, _seed(rng))


# --- pre-flop table: 169 starting-hand classes on a 13x13 grid ---
# pairs on the diagonal, suited at [hi, lo], offsuit at [lo, hi]; index = row * 13 + col.

def hand_class(c1, c2):
    r1, r2 = c1 // 4, c2 // 4
    hi, lo = max(r1, r2), min(r1, r2)
    return hi * 13 + lo if (hi == lo or c1 % 4 == c2 % 4) else lo * 13 + hi


def build_preflop_table(rng, n_samples=20_000):
    """Row 0: equity vs a random hand. Row 1: top fraction (share of the 1,326
    combos with equity >= this class), so AA ~ 0.005 and the worst hand = 1."""
    eq, combos = np.zeros(169), np.zeros(169)
    for hi in range(13):
        for lo in range(hi + 1):
            if hi == lo:
                kinds = [((hi * 4, hi * 4 + 1), 6)]
            else:
                kinds = [((hi * 4, lo * 4), 4), ((hi * 4, lo * 4 + 1), 12)]
            for cards, n_combos in kinds:
                i = hand_class(*cards)
                eq[i] = equity_vs_random(cards, (), n_samples, rng)
                combos[i] = n_combos
    top = np.array([combos[eq >= e].sum() / 1326 for e in eq])
    return np.vstack([eq, top])


_TABLE = None


def preflop_top_frac(c1, c2):
    global _TABLE
    if _TABLE is None:
        _TABLE = np.load(PREFLOP_PATH)
    return _TABLE[1, hand_class(c1, c2)]


if __name__ == "__main__":
    seed = yaml.safe_load((ROOT / "configs" / "seeds.yaml").read_text())["p1"]["preflop_table"]
    table = build_preflop_table(np.random.default_rng(seed))
    np.save(PREFLOP_PATH, table)
    best = np.argsort(-table[0])[:3]
    print(f"saved {PREFLOP_PATH.name}; top classes {best.tolist()} eq {table[0, best].round(3).tolist()}")
