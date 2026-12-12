"""One hand of heads-up no-limit hold'em (common.md section 4, p1.md task 1.3).

Blinds 0.5/1, both stacks 100 bb every hand, the button posts the small blind,
acts first pre-flop and last post-flop. At most 3 voluntary bets/raises per street.
A bet of size f puts in to_call + f * (pot after calling), at least the last raise,
capped at the stack (= all-in). Seat 0 is hero, seat 1 is villain.
"""
import numpy as np

from sol.engine.equity import equity_exact, equity_mc
from sol.engine.evaluator import evaluate

STACK, SB, BB, MAX_RAISES = 100.0, 0.5, 1.0, 3
N_BOARD = (0, 3, 4, 5)  # board cards visible on streets 0..3


def _betting_round(bots, holes, board, street, first, stacks, contrib, rng):
    """Play one street. Returns the seat that folded, or None."""
    street_bet = [0.0, 0.0]
    if street == 0:  # blinds already in contrib
        street_bet = list(contrib)
    acted = [False, False]
    n_raises, last_raise, p = 0, BB, first
    while True:
        to_call = street_bet[1 - p] - street_bet[p]
        pot = contrib[0] + contrib[1]
        can_raise = n_raises < MAX_RAISES and stacks[1 - p] > 0 and stacks[p] > to_call
        kind, size = bots[p].act(holes[p], board, street, pot, to_call, n_raises > 0, rng)

        if kind == "fold" and to_call > 0:
            return p
        if kind == "raise" and can_raise:
            raise_by = max(size * (pot + to_call), last_raise)
            amount = min(to_call + raise_by, stacks[p])
            last_raise = max(last_raise, amount - to_call)
            n_raises += 1
            acted[1 - p] = False
        else:  # call or check
            amount = min(to_call, stacks[p])
        stacks[p] -= amount
        contrib[p] += amount
        street_bet[p] += amount
        acted[p] = True

        if acted[0] and acted[1] and street_bet[0] == street_bet[1]:
            return None
        p = 1 - p


def play_hand(hero_bot, vill_bot, hero_button, rng):
    """Play one hand; return the hand record (schema columns except hand_id, matchup_id, chunk_seed)."""
    deck = rng.permutation(52)
    holes = (deck[0:2], deck[2:4])
    full_board = deck[4:9]
    bots = (hero_bot, vill_bot)
    btn = 0 if hero_button else 1

    stacks = [STACK, STACK]
    contrib = [0.0, 0.0]
    for seat, blind in ((btn, SB), (1 - btn, BB)):
        stacks[seat] -= blind
        contrib[seat] += blind

    hero_preflop_equity = equity_mc(holes[0], holes[1], (), 200, rng)

    folded, allin_street = None, -1
    pot_at_allin, hero_equity_allin = np.nan, np.nan
    for street in range(4):
        board = full_board[:N_BOARD[street]]
        first = btn if street == 0 else 1 - btn
        folded = _betting_round(bots, holes, board, street, first, stacks, contrib, rng)
        if folded is not None:
            break
        if min(stacks) == 0:  # all-in called: no decisions remain, freeze and run out the board
            allin_street = street
            pot_at_allin = contrib[0] + contrib[1]
            hero_equity_allin = (equity_mc(holes[0], holes[1], (), 5_000, rng) if street == 0
                                 else equity_exact(holes[0], holes[1], board))
            break

    pot = contrib[0] + contrib[1]
    if folded is not None:
        hero_share = 0.0 if folded == 0 else 1.0
    else:
        h = evaluate(np.concatenate((holes[0], full_board)))
        v = evaluate(np.concatenate((holes[1], full_board)))
        hero_share = 1.0 if h > v else (0.0 if h < v else 0.5)
    profit = hero_share * pot - contrib[0]

    assert min(stacks) >= 0 and abs(sum(stacks) + pot - 2 * STACK) < 1e-9

    allin = allin_street >= 0
    return {
        "hero_button": hero_button,
        "profit_bb": profit,
        "allin": allin,
        "allin_street": allin_street,
        "pot_at_allin_bb": pot_at_allin,
        "hero_invested_bb": contrib[0],
        "hero_equity_allin": hero_equity_allin,
        "profit_allin_adj_bb": hero_equity_allin * pot_at_allin - contrib[0] if allin else profit,
        "hero_preflop_equity": hero_preflop_equity,
        "showdown": folded is None,
    }
