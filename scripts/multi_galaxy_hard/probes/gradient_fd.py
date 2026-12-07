"""
Small-step finite-difference check of the pixelized multi_galaxy_hard gradients
===============================================================================

autolens_profiling#544, phase 2: the probe that decides whether GalileanNS (a gradient sampler)
is booked on the pixelized cells. The profiling gradient legs' FD rule steps at 1e-3 / 5e-4 and
fails on both cells (max relative error 0.56 Delaunay, 0.13 rectangular), as it does on every
pixelized A100 row; at those steps a pixelized likelihood crosses solver branch flips, so the
failure may be the step, not the gradient. This repeats the check the certified pixelized harness
makes (autolens_workspace_test ``scripts/imaging/jax_grad/pixelization.py`` with
``scripts/misc/util.py``: central differences, step ``rel_step * max(|x_i|, 0.1)``, a step sweep,
``rel_err = |ad - fd| / max(|ad|, |fd|)``) at small steps, on the sampler setup's own likelihood
(``searches/_multi_galaxy_hard.py``: the realistic-prior model, the truth-derived adapt image,
the profiling cell's settings), at a truth-centred point.

Per variant it records:

- ``per_parameter``: for every free parameter, autodiff and central FD at each step of
  :data:`REL_STEPS` (1e-8 .. 1e-6), each step's relative error and the best one;
- ``directions``: the directional derivative ``grad . (s * v)`` against
  ``(f(x + r s v) - f(x - r s v)) / 2r`` (``s_i = max(|x_i|, 0.1)``) along
  :data:`N_RANDOM_DIRECTIONS` seeded random unit directions and the per-parameter
  ``einstein_radius`` / ``slope`` / shear axes, at each step;
- a **plateau** flag per entry: two adjacent steps whose FD values agree to
  :data:`PLATEAU_RTOL` (a smooth surface gives step-independent FD there; branch flips do not),
  and ``agrees``: the plateau FD matches autodiff to :data:`AGREE_RTOL` (the certified
  harness's ``rtol``).

The point is the truth (lenses and shear) with the hyperparameters at the profiled cell's draw 0
(``REFERENCE_HYPERPARAMETERS``), each coordinate shifted by a seeded 0.001-0.005, as the certified
harness shifts its prior medians, so no coordinate sits on a symmetric special point.

The JSON goes to ``output/probes/multi_galaxy_hard/gradient_fd_<variant>_<config>.json`` (gitignored,
pulled by ``hpc/sync pull``); its verdict is read by the next session, not exported as a row.

    python3 scripts/multi_galaxy_hard/probes/gradient_fd.py                # delaunay + rectangular (A100)
    python3 scripts/multi_galaxy_hard/probes/gradient_fd.py --variant rectangular_rtu   # the smooth mesh
    python3 scripts/multi_galaxy_hard/probes/gradient_fd.py --variant rectangular --validate-only

Never run the gradient on the laptop: a dense pixelized value_and_grad peaked at 17 GB there.
"""

import argparse
import json
import os
import socket
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/misc")]

from searches import _multi_galaxy_hard as mgh  # noqa: E402

#: The step sweep (relative to ``max(|x_i|, 0.1)``), 1e-8 .. 1e-6, as the certified harness.
REL_STEPS = (1e-8, 3e-8, 1e-7, 3e-7, 1e-6)
#: Steady-state timing: repeats of each compiled call after the first (compile) call.
TIMING_REPEATS = 5
ABS_FLOOR = 0.1
N_RANDOM_DIRECTIONS = 4
SEED = 42
#: Adjacent-step FD agreement that counts as a plateau, and plateau-vs-autodiff agreement.
PLATEAU_RTOL = 1e-3
AGREE_RTOL = 1e-3


def rel_err(ad: float, fd: float) -> float:
    denom = max(abs(ad), abs(fd))
    return abs(ad - fd) / denom if denom > 0 else 0.0


def judge(ad: float, fds: list[float]) -> dict:
    """Relative errors per step, the best, and the plateau / agreement verdict."""
    errors = [rel_err(ad, fd) for fd in fds]
    plateau = [
        i
        for i in range(len(fds) - 1)
        if rel_err(fds[i], fds[i + 1]) <= PLATEAU_RTOL and abs(fds[i]) + abs(fds[i + 1]) > 0
    ]
    agrees = any(min(errors[i], errors[i + 1]) <= AGREE_RTOL for i in plateau)
    return {
        "ad": ad,
        "fd": fds,
        "rel_err": errors,
        "best_rel_err": min(errors),
        "plateau_steps": [[REL_STEPS[i], REL_STEPS[i + 1]] for i in plateau],
        "plateau": bool(plateau),
        "agrees": bool(agrees),
    }


def probe(variant: str, *, validate_only: bool) -> dict:
    import autofit as af
    import jax
    import jax.numpy as jnp
    import numpy as np
    from autofit.non_linear.fitness import Fitness
    from slam._core import posterior_path

    af.conf.instance.push(new_path=ROOT / "config", output_path=ROOT / "output")
    dataset, data_path = mgh.load_masked(ROOT)
    model = mgh.build_model_realistic(variant)
    analysis, record = mgh.build_analysis(variant, dataset, data_path, use_jax=True)
    names = [posterior_path(n) for n in model.all_names]
    truth = np.asarray(mgh.truth_vector(model, variant), dtype=np.float64)
    shift = np.random.default_rng(SEED).uniform(0.001, 0.005, size=truth.size)
    x0 = truth + shift
    out = {
        "variant": variant,
        "free_parameters": model.prior_count,
        "names": names,
        "point": x0.tolist(),
        "point_basis": (
            "truth (lenses, shear) + REFERENCE_HYPERPARAMETERS, each coordinate + a seeded "
            "uniform(0.001, 0.005) shift (seed 42)"
        ),
        "rel_steps": list(REL_STEPS),
        "abs_floor": ABS_FLOOR,
        "plateau_rtol": PLATEAU_RTOL,
        "agree_rtol": AGREE_RTOL,
        "pixelization": record,
    }
    print(f"  {variant}: {model.prior_count} free parameters, devices {jax.devices()}")
    if validate_only:
        print("  validated; no gradient")
        return out

    fitness = Fitness(
        model=model, analysis=analysis, fom_is_log_likelihood=True, resample_figure_of_merit=-1.0e99
    )
    f = jax.jit(fitness.call)
    value_and_grad = jax.jit(jax.value_and_grad(fitness.call))
    x = jnp.asarray(x0)

    start = time.perf_counter()
    value, grad = value_and_grad(x)
    value, grad = float(value), np.asarray(grad, dtype=np.float64)
    out["value_and_grad_first_s"] = time.perf_counter() - start
    start = time.perf_counter()
    f0 = float(f(x))
    out["forward_first_s"] = time.perf_counter() - start
    # Steady-state per-call times (compiled; median of TIMING_REPEATS).
    vg_times, f_times = [], []
    for _ in range(TIMING_REPEATS):
        start = time.perf_counter()
        jax.block_until_ready(value_and_grad(x))
        vg_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        jax.block_until_ready(f(x))
        f_times.append(time.perf_counter() - start)
    out["value_and_grad_per_call_s"] = float(np.median(vg_times))
    out["forward_per_call_s"] = float(np.median(f_times))
    out["per_call_basis"] = f"median of {TIMING_REPEATS} compiled calls at the probe point"
    print(
        f"  per call: forward {out['forward_per_call_s'] * 1e3:.1f} ms, value_and_grad "
        f"{out['value_and_grad_per_call_s'] * 1e3:.1f} ms"
    )
    out["log_likelihood"] = value
    out["log_likelihood_forward"] = f0
    out["gradient_finite"] = bool(np.all(np.isfinite(grad)))
    out["gradient"] = grad.tolist()
    print(f"  log L {value:.6f} (forward {f0:.6f}); gradient finite {out['gradient_finite']}")

    scale = np.maximum(np.abs(x0), ABS_FLOOR)

    def fd_along(delta_unit: np.ndarray) -> list[float]:
        """Central FD of f along r * delta_unit, divided by r, at every step r."""
        values = []
        for r in REL_STEPS:
            plus = float(f(jnp.asarray(x0 + r * delta_unit)))
            minus = float(f(jnp.asarray(x0 - r * delta_unit)))
            values.append((plus - minus) / (2.0 * r))
        return values

    start = time.perf_counter()
    per_parameter = []
    for i, name in enumerate(names):
        unit = np.zeros_like(x0)
        unit[i] = scale[i]
        # fd_along gives d f / d r with x_i = x0_i + r * scale_i: divide by scale_i.
        fds = [v / scale[i] for v in fd_along(unit)]
        per_parameter.append({"name": name, **judge(float(grad[i]), fds)})
    out["per_parameter"] = per_parameter

    rng = np.random.default_rng(SEED + 1)
    directions = []
    for k in range(N_RANDOM_DIRECTIONS):
        v = rng.standard_normal(x0.size)
        v /= np.linalg.norm(v)
        directions.append((f"random_{k}", v))
    for i, name in enumerate(names):
        if name.endswith(("einstein_radius", "slope", "gamma_1", "gamma_2")):
            v = np.zeros_like(x0)
            v[i] = 1.0
            directions.append((f"axis:{name}", v))
    judged = []
    for label, v in directions:
        delta_unit = scale * v
        ad = float(grad @ delta_unit)
        judged.append({"direction": label, **judge(ad, fd_along(delta_unit))})
    out["directions"] = judged
    out["fd_s"] = time.perf_counter() - start

    summary = {
        "parameters_with_plateau": sum(p["plateau"] for p in per_parameter),
        "parameters_agreeing": sum(p["agrees"] for p in per_parameter),
        "directions_with_plateau": sum(d["plateau"] for d in judged),
        "directions_agreeing": sum(d["agrees"] for d in judged),
        "max_best_rel_err_parameters": max(p["best_rel_err"] for p in per_parameter),
        "max_best_rel_err_directions": max(d["best_rel_err"] for d in judged),
    }
    summary["verdict"] = (
        "gradient agrees with small-step FD on every parameter and direction"
        if summary["parameters_agreeing"] == len(per_parameter)
        and summary["directions_agreeing"] == len(judged)
        else "gradient does NOT agree with small-step FD everywhere: see per_parameter / directions"
    )
    out["summary"] = summary
    print(f"  {variant}: {json.dumps(summary)}")
    for entry in judged:
        errors = ", ".join(f"{e:.1e}" for e in entry["rel_err"])
        print(
            f"    {entry['direction']:55s} ad {entry['ad']:+.6e} rel_err [{errors}] "
            f"plateau {entry['plateau']} agrees {entry['agrees']}"
        )
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--variant", choices=mgh.PIXELIZED, action="append")
    parser.add_argument("--config-name", default="hpc_a100_jax_gpu_dense_fp64")
    parser.add_argument("--validate-only", action="store_true", help="build, no gradient")
    args = parser.parse_args(argv)
    if os.environ.get("AUTOLENS_INFERENCE_SMOKE") == "1":
        print("[smoke] gradient_fd: imports + module setup OK; exiting.")
        return 0
    from autonerves import jax_wrapper  # noqa: F401

    folder = ROOT / "output" / "probes" / "multi_galaxy_hard"
    folder.mkdir(parents=True, exist_ok=True)
    for variant in args.variant or list(mgh.SAMPLED_PIXELIZED):
        result = probe(variant, validate_only=args.validate_only)
        result.update(
            config_name=args.config_name,
            host=socket.gethostname(),
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
            release_pin=os.environ.get("PYAUTO_RELEASE_PIN"),
            measured_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            issue="https://github.com/PyAutoLabs/autolens_profiling/issues/544",
        )
        if args.validate_only:
            continue
        path = folder / f"gradient_fd_{variant}_{args.config_name}.json"
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"  -> {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
