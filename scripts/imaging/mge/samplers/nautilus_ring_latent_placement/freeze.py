"""Freeze native-style weighted posterior selections from two retained GPU fits."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def select(path, seed):
    with path.open() as stream:
        reader = csv.reader(stream)
        columns = [name.strip() for name in next(reader)]
        rows = np.asarray(list(reader), dtype=float)
    weights = rows[:, columns.index("weight")]
    indices = np.random.RandomState(7500 + seed).choice(
        len(rows), size=100, replace=True, p=weights / weights.sum()
    )
    return dict(
        columns=columns,
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_rows=len(rows),
        draw_seed=7500 + seed,
        indices=indices.tolist(),
        rows=rows[indices].tolist(),
        samples_info=json.loads(path.with_name("samples_info.json").read_text()),
    )


if __name__ == "__main__":
    if os.environ.get("AUTOLENS_INFERENCE_SMOKE") == "1":
        raise SystemExit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("posteriors", type=Path, nargs=2)
    args = parser.parse_args()
    data = {seed: select(path, seed) for seed, path in enumerate(args.posteriors, 1)}
    args.output.write_text(json.dumps(data, allow_nan=False) + "\n")
