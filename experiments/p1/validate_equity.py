"""Validate the equity engine: MC vs exact on 300 flop/turn spots, pre-flop sanity points,
and the exhaustive 5-card category check. Saves results/p1/eq_validation."""
import numpy as np
import pandas as pd
import yaml

from sol.common.results import ROOT, save_result
from sol.engine.cards import parse
from sol.engine.equity import equity_exact, equity_mc
from sol.engine.evaluator import EXPECTED_5CARD_COUNTS, category_counts_5card

N_SPOTS, N_MC, Z = 300, 9_604, 1.96  # 9,604 = problem 7's samples for +-1 pp at p = 0.5

seed = yaml.safe_load((ROOT / "configs/seeds.yaml").read_text())["p1"]["eq_validation"]
rng = np.random.default_rng(seed)

rows = []
for i in range(N_SPOTS):
    n_board = 3 if i < N_SPOTS // 2 else 4
    d = rng.permutation(52)[: 4 + n_board]
    hero, vill, board = d[:2], d[2:4], d[4:]
    exact = equity_exact(hero, vill, board)
    mc = equity_mc(hero, vill, board, N_MC, rng)
    half = Z * np.sqrt(mc * (1 - mc) / N_MC)
    rows.append({"street": "flop" if n_board == 3 else "turn", "exact": exact, "mc": mc,
                 "abs_err_pp": 100 * abs(mc - exact), "inside_95": abs(mc - exact) <= half})
spots = pd.DataFrame(rows)

preflop = pd.DataFrame([
    {"matchup": name, "equity_exact": equity_exact(parse(h), parse(v))}
    for name, h, v in [("AA vs KK", "Ac Ad", "Kh Ks"),
                       ("AKs vs QQ", "Ah Kh", "Qc Qd"),
                       ("72o vs AA", "7c 2d", "Ah As")]
])

cat_ok = int(category_counts_5card().tolist() == EXPECTED_5CARD_COUNTS)
coverage = spots.inside_95.mean()
metrics = {
    "eq_mc_max_abs_err_pp": float(spots.abs_err_pp.max()),
    "eq_mc_samples": N_MC,
    "eval_5card_category_check_passed": cat_ok,
    "eq_mc_mean_abs_err_pp": float(spots.abs_err_pp.mean()),
    "eq_mc_coverage_95": float(coverage),
    "eq_mc_coverage_mc_se": float(np.sqrt(coverage * (1 - coverage) / N_SPOTS)),
    **{f"eq_preflop_{k}": float(v) for k, v in zip(["aa_kk", "aks_qq", "72o_aa"], preflop.equity_exact)},
}
print(spots.groupby("street")[["abs_err_pp", "inside_95"]].mean())
print(preflop)
print(metrics)

save_result(
    "p1", "eq_validation", metrics,
    config={"seed": seed, "n_spots": N_SPOTS, "n_mc": N_MC, "z": Z},
    tables={"table_spots": spots, "table_preflop": preflop},
    finding=(f"MC with n={N_MC} has max error {metrics['eq_mc_max_abs_err_pp']:.2f} pp and 95% "
             f"interval coverage {coverage:.3f} over {N_SPOTS} flop/turn spots; 5-card counts exact."),
    source="engine",
)
