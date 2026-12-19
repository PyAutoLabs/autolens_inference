"""Compare ordered rows, complete native summaries and the registered timing gates."""

import argparse
import json
import os
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def compare_tree(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare_tree(a[key], b[key])
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            compare_tree(x, y)
    elif type(a) in (float, int):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8)
    else:
        assert a == b


def compare(directory, mode, seed):
    native, cpu = (directory / f"{mode}-{seed}-{arm}" for arm in ("native", "offload"))
    times = [read(p / "timing.json") for p in (native, cpu)]
    assert times[0]["hashes"] == times[1]["hashes"]
    assert times[0]["calls"][0]["input_digest"] == times[1]["calls"][0]["input_digest"]
    inputs = read(native / "input.json")
    assert inputs == read(cpu / "input.json")
    a, b = [read(p / "latent.json") for p in (native, cpu)]
    assert a["paths"] == b["paths"]
    for k in ("weights", "likelihood", "prior"):
        assert a[k] == b[k] == inputs[k]
    left, right = [np.asarray(x["vectors"]) for x in (a, b)]
    assert left.shape == right.shape == (100, len(a["paths"]))
    assert left.shape[1] > 0 and np.isfinite(left).all() and np.isfinite(right).all()
    diff = np.abs(left - right)
    failed = ~np.isclose(right, left, rtol=1e-6, atol=1e-8)
    names = [".".join(path) for path in a["paths"]]
    summary_ok = True
    if mode == "fit":
        summaries = [
            next(p.glob("output/**/files/latent/latent_summary.json")) for p in (native, cpu)
        ]
        for k in ("posterior_hash", "proposals", "logz", "ess"):
            assert times[0][k] == times[1][k]
    else:
        summaries = [p / "summary.json" for p in (native, cpu)]
    try:
        compare_tree(*(read(p) for p in summaries))
    except AssertionError:
        summary_ok = False
    key = "fit_s" if mode == "fit" else "boundary_s"
    n, c = [t[key] for t in times]
    gain = 1 - c / n
    return dict(
        seed=seed,
        native_s=n,
        offload_s=c,
        fraction_saved=gain,
        saved_s=n - c,
        n_values=int(left.size),
        mismatches=int(failed.sum()),
        summary_agrees=summary_ok,
        per_quantity={
            k: dict(max_abs=float(diff[:, i].max()), mismatches=int(failed[:, i].sum()))
            for i, k in enumerate(names)
        },
        input_digest=times[0]["calls"][0]["input_digest"],
        native=times[0],
        offload=times[1],
        passed=not failed.any()
        and summary_ok
        and gain >= (0.05 if mode == "fit" else 0.15)
        and (mode == "fit" or n - c >= 5),
    )


if __name__ == "__main__":
    if os.environ.get("AUTOLENS_INFERENCE_SMOKE") == "1":
        raise SystemExit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("mode", choices=["replay", "fit"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [compare(args.directory, args.mode, i) for i in (1, 2)]
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print(
        [(r["seed"], r["saved_s"], r["mismatches"], r["summary_agrees"], r["passed"]) for r in rows]
    )
    raise SystemExit(0 if all(r["passed"] for r in rows) else 2)
