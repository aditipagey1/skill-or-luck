"""Benchmark the evaluator (pure Python vs Numba) and simulator throughput. Saves results/p1/perf.

Pure Python = the same evaluator code run with NUMBA_DISABLE_JIT=1 in a subprocess.
Numba timings exclude the first call (compile/cache load).
"""
import os
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml
from numba import njit

from sol.common.results import ROOT, save_result
from sol.engine.bots import load_zoo
from sol.engine.evaluator import evaluate
from sol.engine.simulate import chunk_jobs, play_chunk, run_jobs

N_NUMBA, N_PYTHON, N_HANDS_1, N_HANDS_ALL = 1_000_000, 50_000, 20_000, 400_000

BENCH_DIR = ROOT / "results" / "p1" / "_bench"  # scratch, deleted at the end


def random_7card(rng, n):
    return np.argsort(rng.random((n, 52)), axis=1)[:, :7].astype(np.int64)


@njit
def eval_all(hands):
    out = np.empty(len(hands), np.int64)
    for i in range(len(hands)):
        out[i] = evaluate(hands[i])
    return out


def evals_per_sec_python(path):
    code = ("import time, numpy as np; from sol.engine.evaluator import evaluate; "
            f"h = np.load('{path}'); t = time.perf_counter(); [evaluate(x) for x in h]; "
            "print(len(h) / (time.perf_counter() - t))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, "NUMBA_DISABLE_JIT": "1"})
    return float(out.stdout.strip())


def main():
    seed = yaml.safe_load((ROOT / "configs/seeds.yaml").read_text())["p1"]["perf"]
    rng = np.random.default_rng(seed)

    # --- evaluator ---
    hands = random_7card(rng, N_NUMBA)
    eval_all(hands[:10])  # compile, excluded
    t = time.perf_counter()
    eval_all(hands)
    numba_rate = N_NUMBA / (time.perf_counter() - t)

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    np.save(BENCH_DIR / "hands.npy", hands[:N_PYTHON])
    python_rate = evals_per_sec_python(BENCH_DIR / "hands.npy")

    # --- simulator ---
    zoo = load_zoo()
    hero, ref = zoo["mirror"], zoo["ref"]
    play_chunk(chunk_jobs(hero, ref, "bench", 200, seed, chunk_size=200, root=BENCH_DIR)[0])  # warm up
    t = time.perf_counter()
    play_chunk(chunk_jobs(hero, ref, "bench", N_HANDS_1, seed, chunk_size=N_HANDS_1, root=BENCH_DIR)[0])
    hands_1 = N_HANDS_1 / (time.perf_counter() - t)
    workers = os.cpu_count()
    t = time.perf_counter()
    run_jobs(chunk_jobs(hero, ref, "bench", N_HANDS_ALL, seed, chunk_size=N_HANDS_ALL // workers,
                        root=BENCH_DIR), workers)
    hands_all = N_HANDS_ALL / (time.perf_counter() - t)
    shutil.rmtree(BENCH_DIR)

    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                             text=True).stdout.strip() or platform.processor()
    except FileNotFoundError:
        cpu = platform.processor()

    metrics = {
        "perf_evals_per_sec_python": round(python_rate),
        "perf_evals_per_sec_numba": round(numba_rate),
        "perf_speedup_x": round(numba_rate / python_rate, 1),
        "perf_hands_per_sec": round(hands_all),
        "perf_hands_per_sec_1worker": round(hands_1),
    }
    print(metrics, cpu, workers)
    save_result(
        "p1", "perf", metrics,
        config={"seed": seed, "cpu": cpu, "cores": workers, "python": platform.python_version(),
                "n_evals_numba": N_NUMBA, "n_evals_python": N_PYTHON,
                "n_hands_1worker": N_HANDS_1, "n_hands_all_workers": N_HANDS_ALL,
                "note": "Numba timing excludes the first (compile) call; pure Python = NUMBA_DISABLE_JIT=1."},
        finding=(f"Numba evaluator {metrics['perf_speedup_x']}x faster than pure Python; "
                 f"simulator {metrics['perf_hands_per_sec']:,} hands/s on {workers} cores."),
        source="engine",
    )


if __name__ == "__main__":  # required: worker processes re-import this file
    main()
