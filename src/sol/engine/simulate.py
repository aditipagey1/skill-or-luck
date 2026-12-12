"""Simulate matchups in parallel chunks and write them with io.write_chunk.

Chunk k of a matchup uses SeedSequence(master_seed, spawn_key=(k,)), i.e. the k-th
child of the master seed, so chunks can be added later without changing earlier ones.
Its integer seed is stored in `chunk_seed`: default_rng(chunk_seed) replays the chunk.
"""
import math
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from sol.common.io import GT_DIR, write_chunk
from sol.engine.game import play_hand


def chunk_seed(master_seed, k):
    ss = np.random.SeedSequence(master_seed, spawn_key=(k,))
    return int(ss.generate_state(1, np.uint64)[0] >> 1)  # fits int64


def chunk_jobs(hero, villain, matchup_id, n_hands, master_seed, chunk_size=100_000,
               first_chunk=0, root=GT_DIR):
    """Jobs for chunks first_chunk ... covering n_hands hands in total (from chunk 0)."""
    n_chunks = math.ceil(n_hands / chunk_size)
    return [(hero, villain, matchup_id, k, chunk_seed(master_seed, k), k * chunk_size,
             min(chunk_size, n_hands - k * chunk_size), root)
            for k in range(first_chunk, n_chunks)]


def play_chunk(job):
    hero, villain, matchup_id, k, seed, start_id, n, root = job
    rng = np.random.default_rng(seed)
    hand_ids = np.arange(start_id, start_id + n)
    df = pd.DataFrame([play_hand(hero, villain, i % 2 == 0, rng) for i in hand_ids])  # button alternates
    df["hand_id"], df["matchup_id"], df["chunk_seed"] = hand_ids, matchup_id, seed
    return write_chunk(df, matchup_id, k, root)


def run_jobs(jobs, workers=None):
    with Pool(workers or os.cpu_count()) as pool:
        return pool.map(play_chunk, jobs, chunksize=1)


def simulate_matchup(hero, villain, n_hands, master_seed, matchup_id=None,
                     chunk_size=100_000, workers=None, root=GT_DIR):
    matchup_id = matchup_id or f"{hero.name}_vs_{villain.name}"
    return run_jobs(chunk_jobs(hero, villain, matchup_id, n_hands, master_seed, chunk_size,
                               root=root), workers)
