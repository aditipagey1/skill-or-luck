# Decisions

| Date | What | Why | Who |
|---|---|---|---|
| 2026-12-11 | Plan files live in `docs/`, not `docs/plan/` | Simpler layout | P1 |
| 2026-12-11 | P1 wrote `common/results.py` from the common.md section 8 reference code | P1 experiments need it before P2's S0; P2 reviews | P1 |
| 2026-12-11 | Game uses a local stub of `posterior_prob_positive` (common.md section 7 formula) until P2's `bayes` lands | Unblocks the app | P1 |
| 2026-12-11 | Reduced ground-truth sizes: showcase + mirror 2M hands, other zoo 500k (final numbers set after the perf benchmark) | Laptop compute; mirror SE ≈ 0.7 bb/100 is enough | P1 |
| 2026-12-11 | Game answers stored in local `data/human/responses.csv`; app run locally, no hosting | Simplest, no credentials | P1 |
