# Decisions

| Date | What | Why | Who |
|---|---|---|---|
| 2026-12-11 | Plan files live in `docs/`, not `docs/plan/` | Simpler layout | P1 |
| 2026-12-11 | P1 wrote `common/results.py` from the common.md section 8 reference code | P1 experiments need it before P2's S0; P2 reviews | P1 |
| 2026-12-11 | Game uses a local stub of `posterior_prob_positive` (common.md section 7 formula) until P2's `bayes` lands | Unblocks the app | P1 |
| 2026-12-11 | Reduced ground-truth sizes: showcase + mirror 2M hands, other zoo 500k (final numbers set after the perf benchmark) | Laptop compute; mirror SE ≈ 0.7 bb/100 is enough | P1 |
| 2026-12-11 | Game answers stored in local `data/human/responses.csv`; app run locally, no hosting | Simplest, no credentials | P1 |
| 2026-12-11 | Keep bots exactly as specified even though all-ins are rare (0.1–0.7% of hands); report the small all-in effect in E3 honestly | Plan's rules; the user chose not to loosen them | P1 |
| 2026-12-11 | Showcase rule fixed before seeing data: among heroes at 500k, clear = mu in [5,15] closest to 10, marginal = mu in (0,5) closest to 2.5; both extended to 2M with later chunks of the same seed stream | Replaces the separate 200k pilot; no hand-picking | P1 |
| 2026-12-11 | ground_truth v1: 17 matchups (all vs ref), 13M hands. Showcase clear `o25_a70_b05_c07_vs_ref` (8.2 bb/100), marginal `o25_a70_b20_c07_vs_ref` (3.5 bb/100), mirror `mirror_vs_ref` | Output of gen_ground_truth.py | P1 |
| 2026-12-11 | Game posterior (stub, `app/posterior.py`): Normal prior fitted to the true mu of the 15 game-pool bots (mean −3.0, sd 18.7 bb/100); sigma = sample sd of the shown hands. Swap for P2's `bayes.posterior_prob_positive` when ready | The game draws bots uniformly from that pool, so this prior is the true base rate; P2 to confirm for H1 | P1 |
| 2026-12-11 | "Guess the equity" page not built (scope cut 1) | Optional; time | P1 |
| 2026-12-11 | Added P1-only metric keys to `results/manifest.yaml` (eq coverage + pre-flop values, 1-worker speed, mirror CI, showcase mu, all-in p-value, CV and power-check keys). No P2 keys changed. **Pending P2 review** | Report numbers must come through `\res{}`; collate only exports manifest keys | P1 |
