"""Read and write hand-record parquet chunks: <root>/<matchup_id>/chunk_<k>.parquet."""
import pathlib

import pandas as pd

from sol.common.schema import HAND_COLUMNS, validate_hands

ROOT = pathlib.Path(__file__).resolve().parents[3]
GT_DIR = ROOT / "data" / "ground_truth"


def write_chunk(df, matchup_id, k, root=GT_DIR):
    df = df[list(HAND_COLUMNS)].astype(HAND_COLUMNS)
    validate_hands(df)
    out = pathlib.Path(root) / matchup_id
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"chunk_{k:04d}.parquet"
    df.to_parquet(path, index=False)
    return path


def read_hands(matchup_id, root=GT_DIR, columns=None, max_hands=None):
    files = sorted((pathlib.Path(root) / matchup_id).glob("chunk_*.parquet"))
    assert files, f"no chunks for {matchup_id} in {root}"
    parts, n = [], 0
    for f in files:
        parts.append(pd.read_parquet(f, columns=columns))
        n += len(parts[-1])
        if max_hands is not None and n >= max_hands:
            break
    df = pd.concat(parts, ignore_index=True)
    return df if max_hands is None else df.iloc[:max_hands]
