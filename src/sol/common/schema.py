"""Hand-record schema (contract 1, common.md section 6). Change only with P2's agreement."""

HAND_COLUMNS = {
    "hand_id": "int64", "matchup_id": "string", "chunk_seed": "int64",
    "hero_button": "bool", "profit_bb": "float64", "allin": "bool",
    "allin_street": "int8", "pot_at_allin_bb": "float64",
    "hero_invested_bb": "float64", "hero_equity_allin": "float64",
    "profit_allin_adj_bb": "float64", "hero_preflop_equity": "float64",
    "showdown": "bool",
}

GT_COLUMNS = [
    "matchup_id", "hero_bot", "villain_bot", "n_hands", "master_seed",
    "mu_bb100", "sigma_bb", "se_mu_bb100", "mu_adj_bb100", "sigma_adj_bb",
    "skew", "excess_kurtosis", "allin_frac",
]


def validate_hands(df):
    missing = set(HAND_COLUMNS) - set(df.columns)
    assert not missing, f"missing columns: {missing}"
    assert (df.loc[~df.allin, "profit_allin_adj_bb"] == df.loc[~df.allin, "profit_bb"]).all()
    assert df.hero_preflop_equity.between(0, 1).all()
    assert df.loc[df.allin, "hero_equity_allin"].between(0, 1).all()
