"""
Simulator Profiling: Cluster Scale (Headliner)
================================================

Profiles `autolens_workspace/scripts/cluster/simulator.py` — the script the
user reported as slow despite JIT-wrapped `solver.solve`. Pinpoints where time
goes by timing every major phase separately:

- Pytree registration (register_model + register_instance_pytree)
- PointSolver construction (800×800 @ 0.1"/px)
- JIT-compiled solver.solve PER SOURCE (compile cost shown separately for each)
  so the per-source compile overhead is visible vs. steady-state
- `simulator.via_tracer_from` on 1000×1000 over-sampled imaging grid
  (single call — too slow to repeat; this is the suspected numpy bottleneck)
- FITS + JSON + CSV output

The summary JSON and bar chart make the gap between `solver_compile_total` and
`via_tracer_from` clearly visible — that's the diagnostic the user needs.

Ported from autolens_profiling's ``scripts/misc/simulators/cluster.py`` (main at 99618e530).
Since autolens_inference#84 the Simple dataset is the reviewed gallery fixture the profiling
cells fit (``simple_cluster/``: the velocity-dispersion dPIE tracer, two main galaxies, ten
scaling members and an NFW host; seven observed positions, five at z = 1 and two at z = 2),
copied byte-for-byte into ``dataset/cluster/simple``; the old ``dPIEMassB0Sph`` truth and the
six images it solved are retired. The forward solve and ``via_tracer_from`` are still timed on
the gallery tracer, but the fitted positions are the fixture's, exactly as profiling does.
Writes ``data.fits``, ``psf.fits``, ``noise_map.fits``, the three fixture files
(``point_datasets.csv``, ``scaling_galaxies.csv``, ``tracer.json``), ``point_dataset_{0,1}.json``,
``main_lens_centres.json``, ``host_halo_centre.json`` and ``source_centres.json`` into
``dataset/cluster/simple/``, and the timings into
``results/misc/simulators/cluster_simple_summary_v<ver>.{json,png}``.

``--instrument pandora`` writes ``dataset/cluster/pandora`` from the pinned Abell 2744 gallery
fixture (``pandora_cluster/``): observed data, so nothing is simulated or timed. It copies the
three CSVs (checked by sha256), writes ``point_dataset_<i>.json`` per family and the
``main_lens_centres.json`` / ``host_halo_centre.json`` of ``mass.csv``. ``macs_j0416`` is not
supported yet (TODO, autolens_inference#84: port profiling's ``macs_j0416_cluster/`` download).

Run from any path:
    python scripts/misc/simulators/cluster.py --instrument {simple,pandora} [--output-root <repo>]
"""

import sys as _sys
from pathlib import Path as _Path


def _inference_root() -> _Path:
    for _p in _Path(__file__).resolve().parents:
        if (_p / "ruff.toml").exists():
            return _p
    raise RuntimeError("autolens_inference root (ruff.toml) not found")


_misc_dir = str(_inference_root() / "scripts" / "misc")
if _misc_dir not in _sys.path:
    _sys.path.insert(0, _misc_dir)


import argparse
import json

# AUTOLENS_INFERENCE_SMOKE=1 short-circuit (Phase 5 / CI lint smoke).
# Verifies the import graph + module-level setup succeeded without running
# the full profiling pipeline. Skipped entirely when the env var is unset.
import os as _smoke_os
import shutil
import sys as _smoke_sys
import time
from contextlib import contextmanager
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from autonerves import jax_wrapper  # noqa: F401 — must be first

if _smoke_os.environ.get("AUTOLENS_INFERENCE_SMOKE") == "1":
    print(f"[smoke] {__file__}: imports + module setup OK; exiting.")
    _smoke_sys.exit(0)

matplotlib.use("Agg")
import autofit as af
import autolens as al
import autolens.plot as aplt
import matplotlib.pyplot as plt
import pandora_cluster  # noqa: E402 — the script directory is sys.path[0]
import simple_cluster  # noqa: E402
from autoarray.abstract_ndarray import register_instance_pytree
from autofit.jax import register_model as _register_model_pytrees
from autolens.lens.tracer import Tracer

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class Timer:
    def __init__(self):
        self.records: list[tuple[str, float]] = []

    @contextmanager
    def section(self, label: str):
        start = time.perf_counter()
        yield
        elapsed = time.perf_counter() - start
        self.records.append((label, elapsed))
        print(f"  [{label}] {elapsed:.4f} s")

    def summary(self):
        print("\n" + "=" * 70)
        print("PROFILING SUMMARY")
        print("=" * 70)
        max_label = max(len(r[0]) for r in self.records)
        total = 0.0
        for label, elapsed in self.records:
            print(f"  {label:<{max_label}}  {elapsed:>10.4f} s")
            total += elapsed
        print("-" * 70)
        print(f"  {'TOTAL':<{max_label}}  {total:>10.4f} s")
        print("=" * 70)


def block(x):
    if hasattr(x, "block_until_ready"):
        x.block_until_ready()
    return x


def jit_profile(func, label, *args, n_repeats=10):
    jitted = jax.jit(func)

    with timer.section(f"{label}_lower"):
        lowered = jitted.lower(*args)

    with timer.section(f"{label}_compile"):
        compiled = lowered.compile()

    with timer.section(f"{label}_first_call"):
        result = compiled(*args)
        block(result)

    with timer.section(f"{label}_steady_x{n_repeats}"):
        for _ in range(n_repeats):
            result = compiled(*args)
            block(result)

    per_call = timer.records[-1][1] / n_repeats
    print(f"    -> per-call avg: {per_call:.6f} s")
    return compiled, result


timer = Timer()

# The cluster datasets (``dataset/cluster/<instrument>``): the simulated Simple fixture and the
# observed Pandora one. TODO(autolens_inference#84): ``macs_j0416`` once its downloaded,
# checksummed fixture is ported from autolens_profiling's ``macs_j0416_cluster/``.
INSTRUMENTS = ("simple", "pandora")

_parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
_parser.add_argument(
    "--instrument",
    type=str,
    default="simple",
    choices=list(INSTRUMENTS),
    help="Cluster dataset to write: simple (simulated + timed) or pandora (observed).",
)
_parser.add_argument(
    "--output-root",
    type=Path,
    default=None,
    help=(
        "Override the autolens_inference root that holds dataset/. "
        "Defaults to the repo root inferred from this file's location."
    ),
)
_args = _parser.parse_args()

_script_dir = Path(__file__).resolve().parent
_workspace_root = _args.output_root if _args.output_root is not None else _inference_root()

dataset_name = _args.instrument
dataset_path = _workspace_root / "dataset" / "cluster" / dataset_name
dataset_path.mkdir(parents=True, exist_ok=True)


def _write_pandora(path: Path) -> None:
    """``dataset/cluster/pandora``: the pinned gallery CSVs (checked), one point JSON per family and
    the main-lens / host centres of ``mass.csv`` (the search's prior centres)."""
    for filename in pandora_cluster.INPUTS:
        shutil.copyfile(pandora_cluster.DIRECTORY / filename, path / filename)
    loaded = pandora_cluster.load(path)
    for i, dataset in enumerate(loaded["dataset_list"]):
        al.output_to_json(obj=dataset, file_path=path / f"point_dataset_{i}.json")
    *pair, host = loaded["main"]
    al.output_to_json(
        obj=al.Grid2DIrregular([g.mass.centre for g in pair]),
        file_path=path / "main_lens_centres.json",
    )
    al.output_to_json(
        obj=al.Grid2DIrregular([host.dark.centre]), file_path=path / "host_halo_centre.json"
    )
    print(f"  Pandora fixture written to {path} (gallery {pandora_cluster.GALLERY_REVISION})")


if dataset_name == "pandora":
    _write_pandora(dataset_path)
    _smoke_sys.exit(0)


def _check_simple_fixture() -> None:
    """Refuse an edited copy of the Simple fixture: the dataset must be profiling's."""
    import hashlib

    for filename in simple_cluster.INPUTS:
        digest = hashlib.sha256((simple_cluster.DIRECTORY / filename).read_bytes()).hexdigest()
        if digest != simple_cluster.SHA256[filename]:
            raise ValueError(
                f"{simple_cluster.DIRECTORY / filename} is not the pinned Simple fixture "
                f"(sha256 {digest}); restore it from autolens_profiling/simple_cluster/"
            )


_check_simple_fixture()

# === PART 1 — Setup ===

print("\n--- PART 1: Setup ---")

with timer.section("load_gallery_truth"):
    tracer = al.from_json(file_path=simple_cluster.DIRECTORY / "tracer.json")
    lenses, *sources = tracer.planes
    main_lens_galaxies = lenses[:2]
    host_halo = lenses[-1].dark
    redshift_lens = lenses[0].redshift
    source_redshifts = [plane[0].redshift for plane in sources]
    source_centres = [plane[0].bulge.centre for plane in sources]
    main_lens_centres = [g.mass.centre for g in main_lens_galaxies]
    host_halo_centre = host_halo.centre

with timer.section("setup_imaging_grid"):
    imaging_grid = al.Grid2D.uniform(shape_native=(1000, 1000), pixel_scales=0.1)
    imaging_over_sample = al.util.over_sample.over_sample_size_via_radial_bins_from(
        grid=imaging_grid,
        sub_size_list=[32, 8, 2],
        radial_list=[0.3, 0.6],
        centre_list=main_lens_centres,
    )
    imaging_grid = imaging_grid.apply_over_sampling(over_sample_size=imaging_over_sample)

# === PART 2 — Pytree registration ===

print("\n--- PART 2: Pytree registration ---")

with timer.section("register_pytrees"):
    _lens_models = [
        af.Model(
            al.Galaxy,
            redshift=redshift_lens,
            bulge=af.Model(
                al.lp.SersicSph,
                centre=g.bulge.centre,
                intensity=g.bulge.intensity,
                effective_radius=g.bulge.effective_radius,
                sersic_index=g.bulge.sersic_index,
            ),
            mass=af.Model(
                al.mp.dPIEMassSph,
                centre=g.mass.centre,
                r_core=g.mass.r_core,
                r_cut=g.mass.r_cut,
                sigma=g.mass.sigma,
                H0=g.mass.H0,
                Om0=g.mass.Om0,
                redshift_object=redshift_lens,
                redshift_source=max(source_redshifts),
            ),
        )
        for g in main_lens_galaxies
    ]
    _halo_model = af.Model(
        al.Galaxy,
        redshift=redshift_lens,
        dark=af.Model(
            al.mp.NFWMCRLudlowSph,
            centre=host_halo_centre,
            mass_at_200=host_halo.mass_at_200,
            redshift_object=redshift_lens,
            redshift_source=max(source_redshifts),
        ),
    )
    _source_models = [
        af.Model(
            al.Galaxy,
            redshift=src_z,
            bulge=af.Model(
                al.lp.SersicCore,
                centre=src_centre,
                ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=60.0 + 30.0 * i),
                intensity=2.0,
                effective_radius=0.3,
                sersic_index=1.0,
            ),
            **{
                f"point_{i}": af.Model(al.ps.Point, centre=src_centre),
            },
        )
        for i, (src_centre, src_z) in enumerate(zip(source_centres, source_redshifts))
    ]
    _registration_model = af.Collection(
        galaxies=af.Collection(*(_lens_models + [_halo_model] + _source_models))
    )
    _register_model_pytrees(_registration_model)
    register_instance_pytree(Tracer, no_flatten=("cosmology",))


# === PART 3 — PointSolver build ===

print("\n--- PART 3: PointSolver build ---")

with timer.section("solver_build"):
    solver = al.PointSolver.for_grid(
        grid=al.Grid2D.uniform(shape_native=(800, 800), pixel_scales=0.1),
        pixel_scale_precision=0.001,
        magnification_threshold=0.1,
    )


# === PART 4 — JIT solve per source (compile cost visible per-source) ===

print("\n--- PART 4: jitted_solve per source ---")


# `plane_redshift` is per-source and MUST be passed: `solve` defaults to the tracer's
# final plane, which silently produced positions of a hypothetical final-plane source
# for every non-final source (PyAutoLens#678 phase B discovery — the z=1.0 source's
# committed positions back-traced to the truth centre only on the z=2.0 plane). It is
# closed over per source below (a python float, so it must be static under jit).
def jitted_solve_for(plane_redshift):
    def jitted_solve(source_plane_coordinate):
        return solver.solve(
            tracer=tracer,
            source_plane_coordinate=source_plane_coordinate,
            xp=jnp,
            plane_redshift=plane_redshift,
            remove_infinities=False,
        ).array

    return jitted_solve


positions_list = []

for i, (src_centre, src_z) in enumerate(zip(source_centres, source_redshifts)):
    coord = jnp.asarray(src_centre)
    jitted_solve = jitted_solve_for(float(src_z))

    # Use jit_profile so lower / compile / first / steady are all recorded
    # independently for each source — this is what makes per-source compile
    # cost visible.
    _, raw = jit_profile(
        jitted_solve,
        f"jitted_solve_src{i}",
        coord,
        n_repeats=3,
    )

    raw_np = np.asarray(raw)
    finite_mask = ~(np.isinf(raw_np).any(axis=1) | np.isnan(raw_np).any(axis=1))
    positions_list.append(al.Grid2DIrregular(raw_np[finite_mask]))
    print(f"  src{i}: {len(positions_list[-1])} image positions found")


# === PART 5 — simulator.via_tracer_from (expected numpy bottleneck) ===

print("\n--- PART 5: simulator.via_tracer_from (1000×1000 over-sampled) ---")

with timer.section("setup_psf_simulator"):
    psf = al.Convolver.from_gaussian(
        shape_native=(11, 11), sigma=0.1, pixel_scales=imaging_grid.pixel_scales
    )
    simulator = al.SimulatorImaging(
        exposure_time=300.0,
        psf=psf,
        background_sky_level=0.1,
        add_poisson_noise_to_data=True,
    )

# Single call only — too slow to repeat on 1000×1000 over-sampled grid
np.random.seed(1)
with timer.section("via_tracer_from"):
    imaging_dataset = simulator.via_tracer_from(tracer=tracer, grid=imaging_grid)


# === PART 6 — Outputs (after timing) ===

print("\n--- PART 6: outputs ---")

with timer.section("output_fits"):
    aplt.fits_imaging(
        dataset=imaging_dataset,
        data_path=dataset_path / "data.fits",
        psf_path=dataset_path / "psf.fits",
        noise_map_path=dataset_path / "noise_map.fits",
        overwrite=True,
    )

# The solver above is timed independently. Fit exactly the reviewed noisy observations.
with timer.section("output_gallery_catalogue"):
    for filename in simple_cluster.INPUTS:
        shutil.copyfile(simple_cluster.DIRECTORY / filename, dataset_path / filename)
    dataset_list = al.list_from_csv(file_path=dataset_path / "point_datasets.csv")
    for i, dataset in enumerate(dataset_list):
        al.output_to_json(obj=dataset, file_path=dataset_path / f"point_dataset_{i}.json")

with timer.section("output_json"):
    al.output_to_json(
        obj=al.Grid2DIrregular(main_lens_centres),
        file_path=dataset_path / "main_lens_centres.json",
    )
    al.output_to_json(
        obj=al.Grid2DIrregular([host_halo_centre]),
        file_path=dataset_path / "host_halo_centre.json",
    )
    al.output_to_json(
        obj=al.Grid2DIrregular(source_centres),
        file_path=dataset_path / "source_centres.json",
    )


# === Summary — make compile vs via_tracer_from gap obvious ===

al_version = al.__version__
results_dir = _workspace_root / "results" / "misc" / "simulators"
results_dir.mkdir(parents=True, exist_ok=True)

phases = dict(timer.records)

# Aggregate compile totals across both sources
solver_compile_total = sum(v for k, v in phases.items() if "compile" in k and "solve" in k)
solver_lower_total = sum(v for k, v in phases.items() if "lower" in k and "solve" in k)
solver_steady_total = sum(v for k, v in phases.items() if "steady" in k and "solve" in k)

via_tracer_time = phases.get("via_tracer_from", 0.0)

print("\n" + "=" * 70)
print("CLUSTER DIAGNOSTIC: compile vs via_tracer_from")
print("=" * 70)
print(f"  solver_lower_total  (both sources):  {solver_lower_total:.4f} s")
print(f"  solver_compile_total (both sources): {solver_compile_total:.4f} s")
print(f"  solver_steady_total  (both sources): {solver_steady_total:.4f} s")
print(f"  via_tracer_from:                     {via_tracer_time:.4f} s")
if via_tracer_time > 0:
    ratio = solver_compile_total / via_tracer_time if via_tracer_time > 0 else float("inf")
    print(f"  compile / via_tracer ratio:          {ratio:.2f}x")
print("=" * 70)

results_summary = {
    "autolens_version": al_version,
    "type": "cluster",
    "instrument": dataset_name,
    "configuration": {
        "imaging_grid_shape": [1000, 1000],
        "solver_grid_shape": [800, 800],
        "pixel_scales": 0.1,
        "n_sources": len(source_centres),
        "source_redshifts": source_redshifts,
        "n_lens_galaxies": len(main_lens_centres),
        "host_halo_mass_at_200": 10**15.3,
        "over_sample_sub_sizes": [32, 8, 2],
    },
    "phases": phases,
    "diagnostic": {
        "solver_compile_total_s": solver_compile_total,
        "solver_lower_total_s": solver_lower_total,
        "solver_steady_total_s": solver_steady_total,
        "via_tracer_from_s": via_tracer_time,
        "compile_vs_via_tracer_ratio": (
            round(solver_compile_total / via_tracer_time, 2) if via_tracer_time > 0 else None
        ),
    },
    "gallery_revision": simple_cluster.GALLERY_REVISION,
    "observed_counts": [len(d.positions) for d in dataset_list],
    "positions_found": {f"src{i}": len(p) for i, p in enumerate(positions_list)},
}

json_path = results_dir / f"cluster_{dataset_name}_summary_v{al_version}.json"
json_path.write_text(json.dumps(results_summary, indent=2))
print(f"\n  Results saved to: {json_path}")

# Bar chart — all phases; compile phases highlighted
labels = [r[0] for r in timer.records]
times = [r[1] for r in timer.records]

# Colour compile phases red, via_tracer_from orange, rest blue
colors = []
for lbl in labels:
    if "compile" in lbl:
        colors.append("#C44E52")
    elif "via_tracer" in lbl:
        colors.append("#DD8452")
    elif "lower" in lbl:
        colors.append("#937860")
    else:
        colors.append("#4C72B0")

fig, ax = plt.subplots(figsize=(13, max(5.0, len(labels) * 0.45)))
y_pos = range(len(labels))
bars = ax.barh(y_pos, times, color=colors, edgecolor="white", height=0.6)
for bar, t in zip(bars, times):
    ax.text(
        bar.get_width() + max(times) * 0.01,
        bar.get_y() + bar.get_height() / 2,
        f"{t:.4f} s",
        va="center",
        fontsize=8,
    )
ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Time (s)", fontsize=11)
fig.suptitle(
    "Simulator Profiling: Cluster Scale (Headliner)",
    fontsize=12,
    fontweight="bold",
)
ax.set_title(
    f"AutoLens v{al_version}  |  1000×1000 imaging / 800×800 solver  |  "
    f"red=compile, orange=via_tracer",
    fontsize=8,
)
ax.margins(x=0.22)
fig.tight_layout()
chart_path = results_dir / f"cluster_{dataset_name}_summary_v{al_version}.png"
fig.savefig(chart_path, dpi=150)
plt.close(fig)
print(f"  Bar chart saved to: {chart_path}")

timer.summary()
