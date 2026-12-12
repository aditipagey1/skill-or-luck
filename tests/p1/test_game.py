import numpy as np
import pandas as pd

from sol.common.schema import validate_hands
from sol.engine.bots import AlwaysShove, Bot, load_zoo
from sol.engine.game import play_hand

ZOO = load_zoo()


def test_random_zoo_hands():
    """Random zoo matchups: chip conservation is asserted inside play_hand on every hand."""
    rng = np.random.default_rng(0)
    names = list(ZOO)
    rows = []
    for i in range(10_000):
        a, b = rng.choice(names, 2)
        rows.append(play_hand(ZOO[a], ZOO[b], i % 2 == 0, rng))
    df = pd.DataFrame(rows)
    df["hand_id"], df["matchup_id"], df["chunk_seed"] = range(len(df)), "x", 0
    validate_hands(df)
    assert df.profit_bb.between(-100, 100).all()
    assert (df.hero_invested_bb >= 0.5).all() and (df.hero_invested_bb <= 100).all()
    allin = df[df.allin]
    assert len(allin) > 0 and (allin.pot_at_allin_bb == 200).all()
    assert (df.loc[~df.allin, "allin_street"] == -1).all()


def test_always_shove_is_preflop_allin():
    rng = np.random.default_rng(1)
    s = AlwaysShove()
    for i in range(500):
        h = play_hand(s, s, i % 2 == 0, rng)
        assert h["allin_street"] == 0 and h["pot_at_allin_bb"] == 200 and h["showdown"]
        assert 0 <= h["hero_equity_allin"] <= 1
        assert h["profit_bb"] in (-100, 0, 100)


def test_folder_loses_blinds():
    folder = Bot("fold", open_pct=0.0, aggr=0.0, bluff=0.0, call_margin=1.0)
    rng = np.random.default_rng(2)
    for i in range(200):
        h = play_hand(folder, ZOO["ref"], i % 2 == 0, rng)
        if h["hero_button"]:
            assert h["profit_bb"] == -0.5  # folds the small blind
        else:
            assert h["profit_bb"] >= -1.0  # checks or folds; never risks more than the big blind


def test_seed_reproduces_hand():
    a, b = ZOO["ref"], ZOO["o25_a70_b05_c07"]
    for seed in range(50):
        x = play_hand(a, b, seed % 2 == 0, np.random.default_rng(seed))
        y = play_hand(a, b, seed % 2 == 0, np.random.default_rng(seed))
        assert pd.Series(x).equals(pd.Series(y))
