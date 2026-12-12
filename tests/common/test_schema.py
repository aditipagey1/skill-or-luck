import numpy as np
import pandas as pd
import pytest

from sol.common.io import read_hands, write_chunk
from sol.common.schema import HAND_COLUMNS, validate_hands


def make_hands(n=10, start=0):
    allin = np.arange(n) % 3 == 0
    profit = np.linspace(-5, 5, n)
    eq = np.where(allin, 0.6, np.nan)
    return pd.DataFrame({
        "hand_id": np.arange(start, start + n), "matchup_id": "t_vs_ref", "chunk_seed": 1,
        "hero_button": np.arange(n) % 2 == 0, "profit_bb": profit, "allin": allin,
        "allin_street": np.where(allin, 0, -1), "pot_at_allin_bb": np.where(allin, 200.0, np.nan),
        "hero_invested_bb": np.full(n, 100.0), "hero_equity_allin": eq,
        "profit_allin_adj_bb": np.where(allin, 0.6 * 200 - 100, profit),
        "hero_preflop_equity": np.full(n, 0.5), "showdown": allin,
    })


def test_roundtrip(tmp_path):
    write_chunk(make_hands(10, 0), "t_vs_ref", 0, root=tmp_path)
    write_chunk(make_hands(10, 10), "t_vs_ref", 1, root=tmp_path)
    df = read_hands("t_vs_ref", root=tmp_path)
    assert list(df.columns) == list(HAND_COLUMNS)
    assert df.hand_id.tolist() == list(range(20))
    assert len(read_hands("t_vs_ref", root=tmp_path, max_hands=15)) == 15


def test_validator_rejects_bad_adjustment():
    df = make_hands()
    df.loc[1, "profit_allin_adj_bb"] += 1  # hand 1 is not all-in
    with pytest.raises(AssertionError):
        validate_hands(df)
