"""STUB of P2's sol.inference.bayes.posterior_prob_positive (common.md section 7).
Replace the import in pages/2_Skill_or_Luck.py with P2's version when it lands."""
import numpy as np
from scipy.stats import norm


def posterior_prob_positive(xbar, n, sigma, prior):
    """P(mu > 0 | data) for a Normal prior (m0, tau) and xbar ~ N(mu, sigma^2 / n). Units: bb per hand."""
    m0, tau = prior
    precision = 1 / tau**2 + n / sigma**2
    mean = (m0 / tau**2 + n * xbar / sigma**2) / precision
    return float(norm.sf(0, loc=mean, scale=np.sqrt(1 / precision)))
