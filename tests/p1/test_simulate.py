import numpy as np

from sol.common.io import read_hands
from sol.engine.bots import load_zoo
from sol.engine.simulate import chunk_seed, simulate_matchup


def test_simulate_two_workers(tmp_path):
    z = load_zoo()
    simulate_matchup(z["mirror"], z["ref"], 2_500, 7, "m", chunk_size=1_000, workers=2, root=tmp_path)
    df = read_hands("m", root=tmp_path)
    assert df.hand_id.tolist() == list(range(2_500))
    assert df.hero_button.tolist() == [i % 2 == 0 for i in range(2_500)]
    assert df.chunk_seed.nunique() == 3 and df.chunk_seed.iloc[0] == chunk_seed(7, 0)
    # rerunning gives identical data
    simulate_matchup(z["mirror"], z["ref"], 2_500, 7, "m2", chunk_size=1_000, workers=1, root=tmp_path)
    again = read_hands("m2", root=tmp_path)
    assert np.array_equal(df.profit_bb.values, again.profit_bb.values)
