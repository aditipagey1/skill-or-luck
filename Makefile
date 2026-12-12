p1-all:  ## P1: regenerate all P1 results from seeds
	python -m sol.engine.equity && python experiments/p1/validate_equity.py && python experiments/p1/bench_perf.py && \
	python experiments/p1/gen_ground_truth.py && python experiments/p1/e3_variance_reduction.py

p2-all:  ## P2: rerun all P2 experiments on ground truth
	for e in e1_power e2_coverage e4_peeking_sprt e5_bayes_ppv e6_ruin e7_combined h1_human_study; do \
	  python experiments/p2/$$e.py --source ground_truth || exit 1; done

test:
	pytest -q tests

collate:
	python scripts/check_manifest.py && python scripts/collate.py

report: collate
	cd report && latexmk -pdf main.tex

all: test p1-all p2-all report

.PHONY: p1-all p2-all test collate report all
