"""Variance-reduced estimators of the win rate (E3).

raw    X                      profit_bb
all-in X~                     profit_allin_adj_bb  (equity x pot - invested if all-in)
CV     X  - c (E - 0.5)       E = hero pre-flop equity vs villain's cards; E[E] = 0.5 by symmetry
both   X~ - c (E - 0.5)
c is fitted on a separate pilot sample and then held fixed, so every estimator stays unbiased.
"""
import numpy as np
from scipy import stats


def cv_coef(y, e):
    """c* = Cov(Y, E) / Var(E)."""
    return np.cov(y, e)[0, 1] / np.var(e, ddof=1)


def fit_coefs(pilot):
    e = pilot.hero_preflop_equity.values
    return {"cv": cv_coef(pilot.profit_bb.values, e), "both": cv_coef(pilot.profit_allin_adj_bb.values, e)}


def estimators(df, coefs):
    """Per-hand values of the four estimators (dict of arrays)."""
    e = df.hero_preflop_equity.values - 0.5
    return {"raw": df.profit_bb.values,
            "allin": df.profit_allin_adj_bb.values,
            "cv": df.profit_bb.values - coefs["cv"] * e,
            "both": df.profit_allin_adj_bb.values - coefs["both"] * e}


def n_required(mu, sigma, alpha=0.05, power=0.8):
    """Hands for a one-sided test of mu > 0: ((z_alpha + z_beta) sigma / mu)^2. mu, sigma per hand."""
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    return (z * sigma / mu) ** 2
