"""E3: how much variance (and how many hands) the all-in adjustment and the card-luck
control variate save, and whether they stay unbiased. Saves results/p1/e3_variance_reduction.

Matchups: every winning hero (true mu > 0) vs ref. The control-variate coefficient is fitted on
chunk 0 (first 100k hands) and applied to the remaining hands, which are used for everything else.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

from sol.common.io import GT_DIR, read_hands
from sol.common.results import ROOT, save_result
from sol.engine.adjust import estimators, fit_coefs, n_required

PILOT, R, Z_ALPHA = 100_000, 500, stats.norm.ppf(0.95)
NAMES = ["raw", "allin", "cv", "both"]
COLS = ["hand_id", "profit_bb", "profit_allin_adj_bb", "hero_preflop_equity", "allin"]


def main():
    seed = yaml.safe_load((ROOT / "configs/seeds.yaml").read_text())["p1"]["e3_variance_reduction"]
    rng = np.random.default_rng(seed)
    gt = pd.read_csv(GT_DIR / "ground_truth.csv").set_index("matchup_id")
    main_id = json.loads((ROOT / "results/p1/ground_truth/config.json").read_text())["showcase_clear"]
    matchups = [main_id] + [m for m in gt.index[gt.mu_bb100 > 0] if m != main_id]

    rows, est_main = [], None
    for m in matchups:
        df = read_hands(m, columns=COLS)
        pilot, rest = df[df.hand_id < PILOT], df[df.hand_id >= PILOT]
        coefs = fit_coefs(pilot)
        est = estimators(rest, coefs)
        mu = gt.loc[m, "mu_bb100"] / 100  # true win rate, bb per hand
        sd = {k: v.std(ddof=1) for k, v in est.items()}
        row = {"matchup_id": m, "n_eval": len(rest), "mu_bb100": 100 * mu, "allin_frac": rest.allin.mean(),
               "c_cv": coefs["cv"], "c_both": coefs["both"],
               "corr_profit_equity": np.corrcoef(rest.profit_bb, rest.hero_preflop_equity)[0, 1]}
        for k in NAMES:
            row[f"sigma_{k}_bb"] = sd[k]
            row[f"var_red_{k}_pct"] = 100 * (1 - sd[k] ** 2 / sd["raw"] ** 2)
            row[f"n_{k}"] = n_required(mu, sd[k])
            row[f"mean_{k}_bb100"] = 100 * est[k].mean()
            if k != "raw":  # paired test: E[estimator - raw] = 0
                row[f"pvalue_{k}"] = stats.ttest_1samp(est[k] - est["raw"], 0).pvalue
        rows.append(row)
        if m == main_id:
            est_main = est
        print(f"{m}: var red allin {row['var_red_allin_pct']:.1f}%, cv {row['var_red_cv_pct']:.1f}%, "
              f"both {row['var_red_both_pct']:.1f}%")
    table = pd.DataFrame(rows)
    s = table.iloc[0]

    # power check on the main showcase: R samples of the formula's n, one-sided z test at alpha 0.05
    power = {}
    for k in ("raw", "both"):
        n = int(np.ceil(s[f"n_{k}"]))
        x = est_main[k]
        rejects = 0
        for _ in range(R):
            sample = x[rng.integers(0, len(x), n)]
            rejects += sample.mean() / (sample.std(ddof=1) / np.sqrt(n)) > Z_ALPHA
        power[k] = float(rejects / R)
    print("power at formula n:", power)

    # figure: required n per matchup and estimator (log scale)
    labels = {"raw": "raw", "allin": "all-in adj.", "cv": "control variate", "both": "both"}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    t = table.sort_values("mu_bb100")
    x = np.arange(len(t))
    for i, k in enumerate(NAMES):
        ax.bar(x + (i - 1.5) * 0.2, t[f"n_{k}"], 0.2, label=labels[k])
    ax.set_yscale("log")
    ax.set_xticks(x, [f"{m.replace('_vs_ref', '')}\n{mu:.1f}" for m, mu in zip(t.matchup_id, t.mu_bb100)],
                  fontsize=7, rotation=25)
    ax.set_xlabel("hero vs ref (true win rate, bb/100)")
    ax.set_ylabel("hands for 80% power")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()

    metrics = {
        "e3_allin_frac": float(s.allin_frac),
        "e3_sigma_raw_bb": float(s.sigma_raw_bb),
        "e3_sigma_allin_bb": float(s.sigma_allin_bb),
        "e3_sigma_cv_bb": float(s.sigma_cv_bb),
        "e3_sigma_both_bb": float(s.sigma_both_bb),
        "e3_var_red_allin_pct": float(s.var_red_allin_pct),
        "e3_var_red_both_pct": float(s.var_red_both_pct),
        "e3_n_raw": float(s.n_raw),
        "e3_n_both": float(s.n_both),
        "e3_unbiased_pvalue": float(s.pvalue_allin),
        "e3_var_red_cv_pct": float(s.var_red_cv_pct),
        "e3_pvalue_cv": float(s.pvalue_cv),
        "e3_pvalue_both": float(s.pvalue_both),
        "e3_c_cv": float(s.c_cv),
        "e3_corr_profit_equity": float(s.corr_profit_equity),
        "e3_n_saving_both_pct": float(100 * (1 - s.n_both / s.n_raw)),
        "e3_power_raw": power["raw"],
        "e3_power_both": power["both"],
        "e3_power_mc_se": float(np.sqrt(0.8 * 0.2 / R)),
        "e3_n_matchups": len(table),
        "e3_var_red_both_pct_min": float(table.var_red_both_pct.min()),
        "e3_var_red_both_pct_max": float(table.var_red_both_pct.max()),
    }
    print(metrics)
    save_result(
        "p1", "e3_variance_reduction", metrics,
        config={"seed": seed, "pilot_hands": PILOT, "R": R, "alpha": 0.05, "power_target": 0.8,
                "main_matchup": main_id, "matchups": matchups,
                "power_check": "R samples drawn with replacement from the held-out hands at the formula n; "
                               "one-sided z test; mu from ground_truth.csv"},
        figures={"fig_e3_variance_reduction": fig},
        tables={"table_e3": table},
        caption=(f"Hands needed for 80% power (one-sided, alpha = 0.05) for {len(table)} winning heroes vs ref, "
                 f"log scale, from the formula with the true win rate and each estimator's sigma (bb per hand). "
                 f"Savings are small: on the main showcase the all-in adjustment cuts variance by "
                 f"{s.var_red_allin_pct:.1f}% (only {100 * s.allin_frac:.1f}% of hands are all-in) and the card-luck "
                 f"control variate by {s.var_red_cv_pct:.1f}% (profit-equity correlation {s.corr_profit_equity:.3f})."),
        finding=(f"Main showcase: variance -{s.var_red_allin_pct:.1f}% (all-in), -{s.var_red_cv_pct:.1f}% (CV), "
                 f"-{s.var_red_both_pct:.1f}% (both); n {s.n_raw:,.0f} -> {s.n_both:,.0f}; all estimators "
                 f"unbiased (p = {s.pvalue_allin:.2f}, {s.pvalue_cv:.2f}, {s.pvalue_both:.2f}); "
                 f"power at formula n {power['raw']:.2f} (raw), {power['both']:.2f} (both)."),
        source="ground_truth",
    )


if __name__ == "__main__":
    main()
