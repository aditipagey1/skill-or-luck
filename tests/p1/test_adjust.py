import numpy as np
import pandas as pd

from sol.engine.adjust import estimators, fit_coefs, n_required


def test_n_required_matches_common_md_check():
    assert abs(n_required(0.05, 10) - 247_000) / 247_000 < 0.01


def test_control_variate_unbiased_and_reduces_variance():
    rng = np.random.default_rng(0)
    n = 200_000
    e = rng.uniform(0, 1, n)                      # mean 0.5, like pre-flop equity
    x = 0.05 + 4 * (e - 0.5) + rng.normal(0, 3, n)
    df = pd.DataFrame({"profit_bb": x, "profit_allin_adj_bb": x, "hero_preflop_equity": e})
    coefs = fit_coefs(df.iloc[:50_000])
    est = estimators(df.iloc[50_000:], coefs)
    assert abs(coefs["cv"] - 4) < 0.2
    assert abs(est["cv"].mean() - 0.05) < 0.03
    assert est["cv"].var() < est["raw"].var()
