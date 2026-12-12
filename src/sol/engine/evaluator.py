"""5/6/7-card hand evaluator. Returns an int64 score; higher is better.

score = category << 20 | k1 << 16 | k2 << 12 | k3 << 8 | k4 << 4 | k5
categories: 0 high card, 1 pair, 2 two pair, 3 trips, 4 straight,
            5 flush, 6 full house, 7 quads, 8 straight flush.
"""
import numpy as np
from numba import njit

WHEEL = 0b1000000001111  # A-2-3-4-5


@njit(cache=True)
def _straight_high(mask):
    for hi in range(12, 3, -1):
        w = 0b11111 << (hi - 4)
        if mask & w == w:
            return hi
    if mask & WHEEL == WHEEL:
        return 3  # five-high
    return -1


@njit(cache=True)
def _pack(cat, k):
    s = cat << 20
    for i in range(len(k)):
        s |= k[i] << (16 - 4 * i)
    return s


@njit(cache=True)
def _top_ranks(mask, n, skip1=-1, skip2=-1):
    out = np.empty(n, np.int64)
    j = 0
    for r in range(12, -1, -1):
        if j == n:
            break
        if mask >> r & 1 and r != skip1 and r != skip2:
            out[j] = r
            j += 1
    return out[:j]


@njit(cache=True)
def evaluate(cards):
    rank_count = np.zeros(13, np.int64)
    suit_mask = np.zeros(4, np.int64)
    suit_count = np.zeros(4, np.int64)
    rank_mask = 0
    for c in cards:
        r, s = c >> 2, c & 3
        rank_count[r] += 1
        suit_mask[s] |= 1 << r
        suit_count[s] += 1
        rank_mask |= 1 << r

    # With <= 7 cards a flush cannot coexist with quads or a full house.
    for s in range(4):
        if suit_count[s] >= 5:
            hi = _straight_high(suit_mask[s])
            if hi >= 0:
                return _pack(8, np.array([hi]))
            return _pack(5, _top_ranks(suit_mask[s], 5))

    quad, t1, t2, p1, p2 = -1, -1, -1, -1, -1
    for r in range(12, -1, -1):
        n = rank_count[r]
        if n == 4:
            quad = r
        elif n == 3:
            if t1 < 0:
                t1 = r
            elif t2 < 0:
                t2 = r
        elif n == 2:
            if p1 < 0:
                p1 = r
            elif p2 < 0:
                p2 = r

    if quad >= 0:
        return _pack(7, np.array([quad, _top_ranks(rank_mask, 1, quad)[0]]))
    if t1 >= 0 and (t2 >= 0 or p1 >= 0):
        return _pack(6, np.array([t1, max(t2, p1)]))
    hi = _straight_high(rank_mask)
    if hi >= 0:
        return _pack(4, np.array([hi]))
    if t1 >= 0:
        k = _top_ranks(rank_mask, 2, t1)
        return _pack(3, np.array([t1, k[0], k[1]]))
    if p2 >= 0:
        k = _top_ranks(rank_mask, 1, p1, p2)  # third pair can be the kicker
        return _pack(2, np.array([p1, p2, k[0]]))
    if p1 >= 0:
        k = _top_ranks(rank_mask, 3, p1)
        return _pack(1, np.array([p1, k[0], k[1], k[2]]))
    return _pack(0, _top_ranks(rank_mask, 5))


def category(score):
    return int(score) >> 20


EXPECTED_5CARD_COUNTS = [1_302_540, 1_098_240, 123_552, 54_912, 10_200, 5_108, 3_744, 624, 40]


@njit(cache=True)
def category_counts_5card():
    """Category counts over all C(52,5) = 2,598,960 five-card hands."""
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
