"""The multi_galaxy_hard sampler setups (N = 40 MGE, N = 35 Delaunay, N = 37 rectangular).

autolens_profiling#540, phase 3. The setup ``multi_galaxy_hard/mge/hst`` is the profiled N = 40
cell fitted by one non-linear search, so the Galilean NS vs Nautilus comparison made at N = 15
(``Science/development/galilean_ns``, ``STATUS.md``) can be repeated at N = 40. **Only the model
and the dataset change**: every sampler setting below is the N = 15 run's.

The dataset and the model
-------------------------

The dataset is ``dataset/multi_galaxy_hard/hst/`` from ``simulators/multi_galaxy_hard.py``,
byte-for-byte the autolens_profiling cell's (``cell_builders/galaxy_group.py``, commit 3423ed02):
masked at 3.0" and light-profile over-sampled on radial bins (4, 2, 2 at 0.3", 0.6") around the
three lens centres, as ``galaxy_group.load_masked`` does (no noise scaling for this type).

:func:`build_model_realistic` has the profiling cell's parameters (three lenses, each an MGE of 20
linear Gaussians with free centre and ellipticity plus a PowerLaw with free centre, ellipticity,
Einstein radius and slope; an external shear; two MGE sources of 20 Gaussians at z = 1.0:
30 + 2 + 8 = **40** free parameters) but **realistic priors** (human decision 2026-12-02,
autolens_profiling#540): the library defaults, as the N = 15 ``searches_minimal/_setup.py`` uses,
except a sigma = 0.1" Gaussian on each lens's light and mass centre at its observed position, and
a sigma = 0.1" Gaussian on each source's centre at its rough source-plane position. The two sources
share a redshift, so with identical centre priors they are exchangeable and a run can land on
either labelling; the source-centre priors stop that (autolens_inference#79). The profiling cell's
narrow truth priors only choose where a likelihood is timed; a sampler run needs the priors a real
fit would use. Rows record ``prior_policy: realistic_source_centres``; rows run before #79 record
``realistic`` (broad source centres), and :func:`relabel_sources` puts any of them that landed on
the swapped labelling back into truth order.

The analysis is ``al.AnalysisImaging(dataset, use_jax=...)`` with the library's default
``Settings``, as the N = 15 ``searches_minimal/_setup.py::build_analysis`` builds it.

The legs
--------

:data:`LEGS` is the run table, one entry per submit arm. Nautilus runs with ``n_batch=100``,
``seed=1``; the A100 legs pass ``number_of_cores=1`` (JAX vmaps each batch on the GPU), as
``galilean_ns_mge.py`` did. af.NSS runs with ``n_live=500``, ``num_delete=50``,
``num_mcmc_steps=5``, ``checkpoint_interval=20``, ``seed=1`` and the default ``termination``.

The af.NSS settings scan (autolens_profiling#540, after the baseline leg's 3.6 h sampling),
every other setting the baseline's (human-approved grid, 2026-12-03)::

    leg  name                              n_live  num_delete  num_mcmc_steps  seed
    A    a100_nss_live500_del100_mcmc5        500         100               5     1
    B    a100_nss_live500_del250_mcmc5        500         250               5     1
    C    a100_nss_live250                     250          50               5     1
    D    a100_nss_live250_del125_mcmc5        250         125               5     1
    E    a100_nss_live150_del75_mcmc5         150          75               5     1
    G    a100_nss_live500 (baseline repeat)   500          50               5     2
    H    a100_nss_live250_del125_mcmc40       250         125              40     1
    I    a100_nss_live500_del100_mcmc20       500         100              20     1

Why H and I: five slice steps per new point (~15.5 likelihood evaluations) is far from
decorrelated at d = 40, where fully decorrelating a new point is expected to take ~800
evaluations, so a short-chain log Z can be biased. H runs ``num_mcmc_steps = d = 40``: it is the
well-decorrelated reference log Z the other legs are judged against; I is a midway point at 20.

:data:`NSS_SCAN_LEGS` holds A-E, H and I. A leg holds its own ``num_delete`` and
``num_mcmc_steps`` (default: :data:`NSS_SETTINGS`), so the baseline leg ``a100_nss_live500`` is
unchanged; G, its seed repeat, is that leg with ``--seed 2``, not a new leg.

The RAL CPU leg is Nautilus n_live 500 under numba (``use_jax=False``), eight forked workers on one
``ral`` node, each single-threaded (``NUMBA_NUM_THREADS`` and the BLAS / OpenMP pools pinned to 1):
it is compared with the A100 legs as node throughput, never as per-call latency.

The row
-------

One ``search.json`` per leg and seed, in the mirrored search layout::

    results/multi_galaxy_hard/mge/hst/samplers/default/<sampler>_live<n_live>/explicit/
        <setup_id>/seed_<n>/search.json

where an af.NSS leg off the baseline's ``num_delete`` / ``num_mcmc_steps`` adds both to its
folder, ``nss_live<n_live>_del<num_delete>_mcmc<num_mcmc_steps>`` (:attr:`Leg.directory`).

It declares its likelihood (``{"dataset_type": "multi_galaxy_hard", "variant": "mge"}``) and
model variant, so the exporter binds it to the catalogue setup ``multi_galaxy_hard/mge/hst``
with no path heuristic, and it carries the v2 conditions (``initialization``, ``environment``,
``work``) the inference summary publishes. A pilot (``--pilot-max-calls``) writes the same row
under the gitignored ``output/autolens/pilot/`` instead, so a pilot can never become a result.

Resuming an af.NSS leg (``--resume``)
-------------------------------------

A timed leg is never resumed by default: the runner refuses an existing row or output folder.
An af.NSS leg killed at its SLURM limit can be finished with ``--resume``: the same leg, seed
and settings resolve to the same search identifier folder, and af.NSS reloads its
``nss_checkpoint.pkl`` (every 20 iterations) and continues. ``--resume`` still refuses an
existing row, and refuses unless that folder holds a checkpoint and is not completed (anything
else would start fresh or reload a finished fit). af.NSS's sampler clock (``samples_info``
``time``) covers only the resumed segment, while its evaluations, dead points, log Z and
posterior are cumulative. The row says so: ``resumed: true``, ``timing_comparable: false``,
``segments`` (the earlier segment's wall *estimated* from its own output, with the basis, and
this segment's SLURM ids and wall) and ``wall_s`` their sum. log Z, max log L and mode recovery
are unaffected; its timing is never a clean measurement.

The pixelized variants (autolens_profiling#544, phase 2)
---------------------------------------------------------

``multi_galaxy_hard/delaunay/hst`` (N = 35) and ``multi_galaxy_hard/rectangular/hst`` (N = 37)
are the profiled pixelized cells (autolens_profiling ``cell_builders/galaxy_group.py``, merged in
autolens_profiling#548) fitted by one search, on the same dataset. The lenses and shear are
:func:`build_model_realistic`'s, unchanged (human decision on #544); the two MGE sources become
one ``source`` galaxy at z = 1.0 whose pixelization reconstructs both, built as the profiling
presets build it (:data:`PIXELIZED_PRESETS`, mirrored from ``_production_config``):

- ``delaunay``: ``hst_source_pix_2_standard_multi_galaxy_hard``, ``al.mesh.Delaunay`` over 1250
  Hilbert vertices (weights 3.5 / 0.01) plus 30 zeroed circle-edge points, free ``AdaptSplit``
  (inner / outer coefficient LogUniform(1e-6, 1e6), signal scale Uniform(0, 1)): 30 + 2 + 3 = 35;
- ``rectangular``: ``hst_rect_adapt_standard_multi_galaxy_hard``,
  ``RectangularBilinearAdaptImage`` 35 x 35 with free weight power Uniform(0, 10) and floor
  LogUniform(1e-5, 1), free ``Adapt`` (library-default priors): 30 + 2 + 5 = 37;
- ``rectangular_rtu`` (probe-first, human 2026-12-07): ``rectangular`` with the mesh swapped for
  ``RectangularRTUAdaptImage`` (kernel-CDF adaptive grid, Enzi et al.; ``bandwidth`` and
  ``n_knots`` at the kernel defaults, not free), everything else identical: N = 37. The small-step
  gradient probe found ``RectangularBilinearAdaptImage`` not smooth (its rank-CDF sort); PyAutoArray
  documents the RTU mesh as C-infinity with correct mass and shear gradients, the mesh for GPU
  gradient samplers. It has no sampler legs here: its gradient sampler run is routed separately.

**The adapt image is derived from the truth** (human decision on #544): the lens-subtracted S/N
of the true tracer (every lens-plane galaxy removed, floored at ``adapt_minimum_percent``), which
stands in for the earlier pipeline stage a real fit would take it from. The uncapped map cuts the
pixelization over-sampling (4 above S/N 3, else 2); capped at S/N 3 it drives the Hilbert mesh
and the adaptive regularization. The analysis is the profiling cell's: ``al.Settings
(use_border_relocator=True, nnls_warm_start_memo=False)``, no positions likelihood. Its
likelihood at the profiling cell's own point reproduces the profiled log evidence (16117.674
Delaunay, 12885.123 rectangular).

The hyperparameters have no truth. :data:`REFERENCE_HYPERPARAMETERS` holds the profiled cell's
values (its seeded iid draw 0), so ``log_likelihood_at_truth`` of a pixelized row is the true
lenses and shear at those hyperparameters: a reference, not a maximum over the hyperparameters.
A sampler's max log L may therefore exceed it without being a wrong mode; judge the mode on the
lens parameters.

**Memory (GPU only, human 2026-12-04).** A dense pixelized likelihood holds an image x source
mapping matrix per point: the profiled A100 vmap of 16 used ~18 GB of 80 GB, and earlier
pixelized NSS runs ran out of memory unchunked. A JAX Nautilus fit vmaps each whole batch of
``n_batch`` points in one call (``Fitness`` does not chunk it): at the MGE legs' ``n_batch=100``
the rectangular likelihood asks for one 59 GB allocation (laptop pilot, 2026-12-07). So the
pixelized legs cap the vmap width at :data:`PIXELIZED_VMAP_CHUNK` = 20: af.NSS through its
``chunk_size`` (``jax.lax.map`` in place of ``jax.vmap`` over the ``num_delete`` particles and
the initial ``n_live`` draws, the same algorithm; ``num_delete`` stays the leg's), Nautilus
through ``n_batch=20``, the repo's pixelized Nautilus setting (the imaging pixelized sampler
leaves' ``--batch 20``, the SLaM pixelized stages' ``n_batch`` 20). ``n_batch`` sets only how
many points Nautilus proposes per likelihood call, not its live points or bounds; rows record it
in ``search_settings``.

The pixelized legs are the MGE base legs on the A100 (Nautilus n_live 150 and 500, the af.NSS
baseline 500/50/5) plus one af.NSS log Z reference leg with ``num_mcmc_steps = d``
(:data:`VARIANT_LEGS`); there is no CPU leg (GPU only, human 2026-12-04).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import sys
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
for _path in (str(ROOT), str(ROOT / "scripts" / "misc")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from simulators._galaxy_group import SPECS, TRUTH, dataset_path, simulate  # noqa: E402

from _inference_cli import parse_config_name, row_stem, split_config_name  # noqa: E402

DATASET_TYPE = "multi_galaxy_hard"
VARIANT = "mge"
#: The likelihood variants: the N = 40 MGE setup and its pixelized pair (autolens_profiling#544).
VARIANTS = ("mge", "delaunay", "rectangular", "rectangular_rtu")
#: The pixelized variants with Nautilus / af.NSS legs, and those built for the gradient probe
#: (and a separately routed gradient sampler) only.
SAMPLED_PIXELIZED = ("delaunay", "rectangular")
PROBE_ONLY_PIXELIZED = ("rectangular_rtu",)
PIXELIZED = SAMPLED_PIXELIZED + PROBE_ONLY_PIXELIZED
INSTRUMENT = "hst"
MODEL_VARIANT = "default"
FREE_PARAMETERS = 40
#: Free parameters per variant (the profiled cells' prior counts).
FREE_PARAMETERS_BY_VARIANT = {"mge": 40, "delaunay": 35, "rectangular": 37, "rectangular_rtu": 37}
#: The N = 15 runs' seed (``galilean_ns_mge.py --seed 1`` in both submits).
SEED = 1
SAMPLERS = ("nautilus", "nss")

#: Nautilus settings of the N = 15 runs (``galilean_ns_mge.py``: ``af.Nautilus(n_live=...,
#: n_batch=100, seed=1, number_of_cores=1)``, library defaults for everything else).
NAUTILUS_SETTINGS = {"n_batch": 100}
#: af.NSS settings of the N = 15 run (``galilean_ns_mge.py``: ``af.NSS(n_live=500,
#: num_delete=50, num_mcmc_steps=5, checkpoint_interval=20, seed=1, number_of_cores=1)``,
#: default ``termination``).
NSS_SETTINGS = {"num_delete": 50, "num_mcmc_steps": 5, "checkpoint_interval": 20}

#: The pilot NSS termination: ``logZ_live - logZ`` starts infinite, so the loop always runs one
#: outer iteration and then stops at any finite gap.
PILOT_NSS_TERMINATION = 1.0e30

EXPERIMENT_PROTOCOL = "multi-galaxy-hard-single-search-v1"


@dataclass(frozen=True)
class Leg:
    """One run of the setup: sampler, live points, where it runs and with how many workers."""

    name: str
    sampler: str
    n_live: int
    config_name: str
    #: ``number_of_cores`` passed to the search: 1 on the A100 (vmapped batches), the forked
    #: Nautilus worker count on the RAL CPU node.
    number_of_cores: int
    hardware_id: str
    #: af.NSS points replaced per outer iteration and slice-sampling steps per replacement
    #: (the settings scan's knobs; the baseline's by default, unused by Nautilus).
    num_delete: int = NSS_SETTINGS["num_delete"]
    num_mcmc_steps: int = NSS_SETTINGS["num_mcmc_steps"]

    @property
    def backend(self) -> str:
        return parse_config_name(self.config_name).backend

    @property
    def nss_settings(self) -> dict:
        """:data:`NSS_SETTINGS` with this leg's ``num_delete`` and ``num_mcmc_steps``."""
        return {
            **NSS_SETTINGS,
            "num_delete": self.num_delete,
            "num_mcmc_steps": self.num_mcmc_steps,
        }

    @property
    def directory(self) -> str:
        """The leg's results folder, ``<sampler>_live<n_live>`` (the sampler-variant layout of
        ``multi_start_adam_n3000``): two Nautilus live-point counts never share a row. An
        af.NSS leg off the baseline's ``num_delete`` / ``num_mcmc_steps`` appends both,
        ``nss_live250_del125_mcmc5``, so no two scan legs share a row either."""
        name = f"{self.sampler}_live{self.n_live}"
        if self.nss_settings != NSS_SETTINGS:
            name += f"_del{self.num_delete}_mcmc{self.num_mcmc_steps}"
        return name


def _nss_scan_leg(n_live: int, num_delete: int, num_mcmc_steps: int) -> Leg:
    """One A100 af.NSS leg of the settings scan, named for its results folder."""
    leg = Leg(
        "",
        "nss",
        n_live,
        "hpc_a100_jax_gpu_dense_fp64",
        1,
        "ral-a100-1gpu-4cpu",
        num_delete=num_delete,
        num_mcmc_steps=num_mcmc_steps,
    )
    return replace(leg, name=f"a100_{leg.directory}")


#: The af.NSS settings scan (autolens_profiling#540): ``(n_live, num_delete, num_mcmc_steps)``
#: of the scan's new legs A-E, H, I (the module docstring's table, with why H and I); leg G is
#: the baseline ``a100_nss_live500`` with ``--seed 2``.
NSS_SCAN = (
    (500, 100, 5),
    (500, 250, 5),
    (250, 50, 5),
    (250, 125, 5),
    (150, 75, 5),
    (250, 125, 40),
    (500, 100, 20),
)
NSS_SCAN_LEGS = tuple(_nss_scan_leg(*settings) for settings in NSS_SCAN)

#: The af.NSS log Z reference leg of each pixelized variant (autolens_profiling#544): the N = 40
#: scan's leg H (n_live 250, num_delete 125) with ``num_mcmc_steps = d``, the variant's free
#: parameter count, so a new point is decorrelated as H's was at d = 40.
PIXELIZED_REFERENCE_LEGS = {
    variant: _nss_scan_leg(250, 125, FREE_PARAMETERS_BY_VARIANT[variant])
    for variant in SAMPLED_PIXELIZED
}


LEGS = {
    leg.name: leg
    for leg in (
        Leg(
            "a100_nautilus_live150",
            "nautilus",
            150,
            "hpc_a100_jax_gpu_dense_fp64",
            1,
            "ral-a100-1gpu-8cpu",
        ),
        Leg(
            "a100_nautilus_live500",
            "nautilus",
            500,
            "hpc_a100_jax_gpu_dense_fp64",
            1,
            "ral-a100-1gpu-8cpu",
        ),
        Leg("a100_nss_live500", "nss", 500, "hpc_a100_jax_gpu_dense_fp64", 1, "ral-a100-1gpu-4cpu"),
        Leg(
            "ral_cpu_nautilus_live500",
            "nautilus",
            500,
            "hpc_ral_numba_cpu_dense_fp64",
            8,
            "ral-cpu-8core-8workers",
        ),
        *NSS_SCAN_LEGS,
        *PIXELIZED_REFERENCE_LEGS.values(),
    )
}

#: The A100 legs both pixelized variants share: the MGE base legs, no CPU leg (GPU only,
#: human 2026-12-04).
PIXELIZED_BASE_LEGS = ("a100_nautilus_live150", "a100_nautilus_live500", "a100_nss_live500")

#: The legs each variant runs. The MGE setup keeps every N = 40 leg; a pixelized variant runs
#: the A100 base legs and its own log Z reference leg.
VARIANT_LEGS = {
    "mge": tuple(
        name for name in LEGS if name not in {ref.name for ref in PIXELIZED_REFERENCE_LEGS.values()}
    ),
    **{
        variant: (*PIXELIZED_BASE_LEGS, PIXELIZED_REFERENCE_LEGS[variant].name)
        for variant in SAMPLED_PIXELIZED
    },
    **{variant: () for variant in PROBE_ONLY_PIXELIZED},
}

#: The vmap width of a pixelized likelihood on the A100: af.NSS ``chunk_size`` and Nautilus's
#: ``n_batch`` (module docstring, "Memory"), near the profiled vmap of 16 (~18 GB of 80 GB).
PIXELIZED_VMAP_CHUNK = 20


def nautilus_settings(variant: str = VARIANT) -> dict:
    """:data:`NAUTILUS_SETTINGS`, with ``n_batch`` at :data:`PIXELIZED_VMAP_CHUNK` for a
    pixelized variant (module docstring, "Memory")."""
    if variant in PIXELIZED:
        return {**NAUTILUS_SETTINGS, "n_batch": PIXELIZED_VMAP_CHUNK}
    return dict(NAUTILUS_SETTINGS)


#: The laptop form of each backend for ``--local`` pilots: the A100 legs' JAX likelihood runs
#: on the CPU, the numba leg stays numba.
LOCAL_BACKEND = {"jax_gpu": "jax_cpu", "jax_cpu": "jax_cpu", "numba_cpu": "numba_cpu"}

#: One BLAS / OpenMP / numba thread per forked Nautilus worker (numba prange must never run
#: inside multiprocessing workers, and ``OMP_NUM_THREADS`` does not cap numba).
NUMBA_WORKER_THREADS = {"NUMBA_NUM_THREADS": "1"}


# --------------------------------------------------------------------------- the model


#: The prior policy every row records (human decision 2026-12-02, #540).
PRIOR_POLICY = "realistic_source_centres"
#: A pixelized variant has no source centres, so #79 left its priors as they were.
PIXELIZED_PRIOR_POLICY = "realistic"
#: Sigma of the GaussianPrior on each lens's light and mass centre, around its observed position.
LENS_CENTRE_SIGMA = 0.1
#: Sigma of the GaussianPrior on each source's centre, around its rough source-plane position
#: (autolens_inference#79: the two z = 1.0 sources otherwise swap labels).
SOURCE_CENTRE_SIGMA = 0.1


#: The profiled pixelized presets (autolens_profiling ``_production_config``:
#: ``standard_size_preset`` of ``HST_SOURCE_PIX_2`` / ``HST_RECT_ADAPT``, renamed by
#: ``galaxy_group.standard_preset``), the fields the cell builds its mesh, regularization and
#: data from. Both share the adapt S/N cap and the pixelization over-sampling rule.
PIXELIZED_PRESETS = {
    "delaunay": {
        "name": "hst_source_pix_2_standard_multi_galaxy_hard",
        "mesh": "Delaunay",
        "hilbert_pixels": 1250,
        "edge_pixels": 30,
        "hilbert_weight_power": 3.5,
        "hilbert_weight_floor": 0.01,
        "regularization": "AdaptSplit",
    },
    "rectangular": {
        "name": "hst_rect_adapt_standard_multi_galaxy_hard",
        "mesh": "RectangularBilinearAdaptImage",
        "rect_pixels_yx": 35,
        "regularization": "Adapt",
    },
    # The rectangular preset with the smooth kernel-CDF mesh (human 2026-12-07); not a
    # profiled cell, so no profiling draw of its own.
    "rectangular_rtu": {
        "name": "hst_rect_adapt_standard_multi_galaxy_hard (mesh RectangularRTUAdaptImage)",
        "mesh": "RectangularRTUAdaptImage",
        "rect_pixels_yx": 35,
        "regularization": "Adapt",
    },
}
#: The source adapt image's S/N cap (mesh and regularization) and the pixelization over-sampling
#: cut on the uncapped map: sub-size 4 above S/N 3, else 2 (``HST_SOURCE_PIX_2`` /
#: ``HST_RECT_ADAPT``: adapt_snr_cap, pix_snr_cut, pix_high, pix_low).
ADAPT_SNR_CAP = 3.0
PIX_SNR_CUT = 3.0
PIX_HIGH = 4
PIX_LOW = 2
#: The production priors (``ProductionPreset.adapt_split_priors``;
#: ``PRODUCTION_RECT_WEIGHT_PRIORS``). ``Adapt`` takes the library defaults, as the cell does.
ADAPT_SPLIT_PRIORS = {
    "inner_coefficient": ("LogUniform", 1.0e-6, 1.0e6),
    "outer_coefficient": ("LogUniform", 1.0e-6, 1.0e6),
    "signal_scale": ("Uniform", 0.0, 1.0),
}
RECT_WEIGHT_PRIORS = {
    "weight_power": ("Uniform", 0.0, 10.0),
    "weight_floor": ("LogUniform", 1.0e-5, 1.0),
}
#: The hyperparameters' reference values: the profiled cell's seeded iid draw 0
#: (autolens_profiling ``galaxy_group.standard_cell``, preset seed 235), the point whose log
#: evidence the profiling rows record. They have no truth; ``truth_value`` returns these.
REFERENCE_HYPERPARAMETERS = {
    "delaunay": {
        "galaxies.source.pixelization.regularization.inner_coefficient": 0.9940629058281788,
        "galaxies.source.pixelization.regularization.outer_coefficient": 0.09295938506413173,
        "galaxies.source.pixelization.regularization.signal_scale": 0.41327450881715,
    },
    "rectangular": {
        "galaxies.source.pixelization.mesh.weight_power": 4.99784489007424,
        "galaxies.source.pixelization.mesh.weight_floor": 0.001175228146635378,
        "galaxies.source.pixelization.regularization.inner_coefficient": 0.09105296779086883,
        "galaxies.source.pixelization.regularization.outer_coefficient": 0.10969853174449844,
        "galaxies.source.pixelization.regularization.signal_scale": 0.57895140472886,
    },
}
#: ``rectangular_rtu`` takes the rectangular cell's draw 0 (same free hyperparameters).
REFERENCE_HYPERPARAMETERS["rectangular_rtu"] = dict(REFERENCE_HYPERPARAMETERS["rectangular"])


def _prior(af, kind: str, lower: float, upper: float):
    cls = af.LogUniformPrior if kind == "LogUniform" else af.UniformPrior
    return cls(lower_limit=lower, upper_limit=upper)


def delaunay_vertices() -> int:
    """The Delaunay mesh's vertex count: the Hilbert vertices plus the zeroed edge points."""
    preset = PIXELIZED_PRESETS["delaunay"]
    return preset["hilbert_pixels"] + preset["edge_pixels"]


def pixelization_model(variant: str):
    """The pixelized source's ``af.Model(al.Pixelization)``, as the profiling cell builds it
    (``_production_config.production_mesh`` / ``regularization_model``): free hyperparameters,
    production priors."""
    import autofit as af
    import autolens as al

    preset = PIXELIZED_PRESETS[variant]
    if variant == "delaunay":
        # An instance, as production_mesh builds it (no free mesh parameters; library-default
        # areas_factor).
        mesh = al.mesh.Delaunay(pixels=delaunay_vertices(), zeroed_pixels=preset["edge_pixels"])
        regularization = af.Model(al.reg.AdaptSplit)
        for name, (kind, lower, upper) in ADAPT_SPLIT_PRIORS.items():
            setattr(regularization, name, _prior(af, kind, lower, upper))
    elif variant in ("rectangular", "rectangular_rtu"):
        side = preset["rect_pixels_yx"]
        # RTU: bandwidth / n_knots stay at the kernel defaults (None), not free.
        mesh = af.Model(getattr(al.mesh, preset["mesh"]), shape=(side, side))
        for name, (kind, lower, upper) in RECT_WEIGHT_PRIORS.items():
            setattr(mesh, name, _prior(af, kind, lower, upper))
        regularization = af.Model(al.reg.Adapt)
    else:
        raise ValueError(f"{variant!r} is not a pixelized variant ({PIXELIZED})")
    return af.Model(al.Pixelization, mesh=mesh, regularization=regularization)


def build_model_realistic(variant: str = VARIANT):
    """The N = 40 model with realistic priors (human decision 2026-12-02, autolens_profiling#540).

    A pixelized ``variant`` (``delaunay`` N = 35, ``rectangular`` N = 37; autolens_profiling#544)
    keeps the lenses and shear exactly and replaces the two MGE sources with one ``source`` at
    z = 1.0 carrying :func:`pixelization_model`, created first, as the profiling cell creates it.

    The parameters are the profiling cell's (``galaxy_group.build_model("multi_galaxy_hard",
    "mge")``, 3423ed02), 40 in all, but the priors are what a real fit would use:

    - **library defaults** for every parameter, the choices of the N = 15 model
      (``searches_minimal/_setup.py``): PowerLaw ``ell_comps``, ``einstein_radius`` and ``slope``,
      ExternalShear ``gamma_1`` / ``gamma_2``, MGE ``ell_comps``; the source MGEs take
      ``mge_model_from``'s defaults with ``centre_prior_is_uniform=False``, as N = 15 passes it;
    - **except the lens centres**: each lens's light centre and its (separate) mass centre get a
      ``GaussianPrior(sigma=0.1")`` on the observed galaxy position (the truth centre, standing in
      for a position read off the image), which stops the three lenses swapping labels;
    - **and the source centres**: each source's centre gets a ``GaussianPrior(sigma=0.1")`` on its
      rough source-plane position (the truth centre, standing in for a position from a quick
      first fit). Both sources sit at z = 1.0, so with identical priors they are exchangeable
      and runs land on either labelling (autolens_inference#79); the priors stop that.

    Lenses, shear and sources are created in that order, as in the profiling cell.
    """
    import autofit as af
    import autolens as al

    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r} ({VARIANTS})")
    spec = SPECS[DATASET_TYPE]
    truth = TRUTH[DATASET_TYPE]
    sigma_min = spec.pixel_scale / 10.0
    pixelization = pixelization_model(variant) if variant in PIXELIZED else None

    lenses = {}
    for i, (centre, _einstein_radius, _axis_ratio, _angle) in enumerate(truth["lenses"]):
        bulge = al.model_util.mge_model_from(
            mask_radius=spec.mask_radius,
            total_gaussians=20,
            centre_prior_is_uniform=False,
            centre=tuple(centre),
            centre_sigma=LENS_CENTRE_SIGMA,
            sigma_min=sigma_min,
        )
        mass = af.Model(al.mp.PowerLaw)
        mass.centre.centre_0 = af.GaussianPrior(mean=centre[0], sigma=LENS_CENTRE_SIGMA)
        mass.centre.centre_1 = af.GaussianPrior(mean=centre[1], sigma=LENS_CENTRE_SIGMA)
        lenses[f"lens_{i}"] = af.Model(al.Galaxy, redshift=0.5, bulge=bulge, mass=mass)

    field = af.Model(al.MassField, redshift=0.5, shear=af.Model(al.mp.ExternalShear))

    if pixelization is not None:
        source = af.Model(al.Galaxy, redshift=1.0, pixelization=pixelization)
        return af.Collection(galaxies=af.Collection(**lenses, source=source), fields=field)

    sources = {}
    for j, (centre, _axis_ratio, _angle) in enumerate(truth["sources"]):
        source_bulge = al.model_util.mge_model_from(
            mask_radius=spec.mask_radius,
            total_gaussians=20,
            gaussian_per_basis=1,
            centre_prior_is_uniform=False,
            centre=tuple(centre),
            centre_sigma=SOURCE_CENTRE_SIGMA,
        )
        sources[f"source_{j}"] = af.Model(al.Galaxy, redshift=1.0, bulge=source_bulge)

    return af.Collection(galaxies=af.Collection(**lenses, **sources), fields=field)


def truth_value(path: str, variant: str = VARIANT) -> float:
    """The true value of one free parameter, from its dotted path (:data:`TRUTH`).

    Lens light centre and ellipticity are the simulated Sersic's; mass centre, ellipticity,
    Einstein radius and slope the PowerLaw's; the source MGE centre and ellipticity the
    SersicCore's. MGE intensities are linear, so not free. A pixelized source's hyperparameters
    have no truth: their :data:`REFERENCE_HYPERPARAMETERS` (the profiled cell's draw 0).
    """
    import autolens as al

    truth = TRUTH[DATASET_TYPE]
    parts = path.split(".")
    leaf = parts[-1]
    if "pixelization" in parts:
        return float(REFERENCE_HYPERPARAMETERS[variant][path])
    if parts[-2] == "shear":
        return float(truth["shear"][0 if leaf == "gamma_1" else 1])
    galaxy = parts[1]
    index = int(galaxy.rsplit("_", 1)[1])
    if galaxy.startswith("lens_"):
        centre, einstein_radius, axis_ratio, angle = truth["lenses"][index]
        if parts[2] == "bulge":
            axis_ratio, angle = truth["lens_light_ell"][index]
        elif leaf == "einstein_radius":
            return float(einstein_radius)
        elif leaf == "slope":
            return float(truth["lens_slopes"][index])
    else:
        centre, axis_ratio, angle = truth["sources"][index]
    if leaf.startswith("centre_"):
        return float(centre[int(leaf[-1])])
    ell = al.convert.ell_comps_from(axis_ratio=axis_ratio, angle=angle)
    return float(ell[int(leaf[-1])])


#: A labelling is accepted only when both of its matched source centres lie this close (arcsec)
#: to the truth...
SOURCE_MATCH_TOLERANCE = 0.1
#: ...and the other labelling's total centre distance is larger by at least this much (arcsec).
SOURCE_MATCH_MARGIN = 0.2


def _source_centre(block: dict, j: int, *, median: bool) -> tuple[float, float] | None:
    values = []
    for axis in (0, 1):
        value = block.get(f"galaxies.source_{j}.bulge.profile_list.0.centre_{axis}")
        if median:
            value = value.get("median") if isinstance(value, dict) else None
        if not isinstance(value, (int, float)):
            return None
        values.append(float(value))
    return values[0], values[1]


def source_label_permutation(posterior: dict, truths: dict) -> tuple[int, int] | None:
    """Which truth source each fitted source is: (0, 1) in truth order, (1, 0) swapped.

    Compares the posterior medians of the two source centres with the truth centres. Returns
    None when a centre is missing, or when neither labelling matches cleanly: both matched
    centres within :data:`SOURCE_MATCH_TOLERANCE` and the other labelling worse by
    :data:`SOURCE_MATCH_MARGIN` in total (a wrong-mode run matches neither, so is never swapped).
    """
    if not posterior or not truths:
        return None
    fitted = [_source_centre(posterior, j, median=True) for j in (0, 1)]
    true = [_source_centre(truths, j, median=False) for j in (0, 1)]
    if None in fitted or None in true:
        return None
    for order in ((0, 1), (1, 0)):
        matched = [math.dist(fitted[j], true[order[j]]) for j in (0, 1)]
        other = [math.dist(fitted[j], true[1 - order[j]]) for j in (0, 1)]
        if (
            max(matched) < SOURCE_MATCH_TOLERANCE
            and sum(other) - sum(matched) > SOURCE_MATCH_MARGIN
        ):
            return order
    return None


def _swap_sources(block: dict) -> dict:
    swapped = {}
    for key, value in block.items():
        for a, b in (
            ("galaxies.source_0.", "galaxies.source_1."),
            ("galaxies.source_1.", "galaxies.source_0."),
        ):
            if key.startswith(a):
                key = b + key[len(a) :]
                break
        swapped[key] = value
    return swapped


def relabel_sources(row: dict) -> bool:
    """Put a row that landed on the swapped source labelling back into truth order.

    When :func:`source_label_permutation` says (1, 0), the ``source_0`` / ``source_1`` entries
    of ``posterior`` and ``max_likelihood_parameters`` are swapped (``truths`` are already in
    truth order and never change) and ``source_labels_relabelled`` is set. Any other row is
    left unchanged. Returns whether the row changed (autolens_inference#79).
    """
    if source_label_permutation(row.get("posterior") or {}, row.get("truths") or {}) != (1, 0):
        return False
    for block in ("posterior", "max_likelihood_parameters"):
        if isinstance(row.get(block), dict):
            row[block] = _swap_sources(row[block])
    row["source_labels_relabelled"] = True
    return True


def posterior_path_of(name) -> str:
    """The row key of one ``model.all_names`` entry (``slam._core.posterior_path``)."""
    from slam._core import posterior_path

    return posterior_path(name)


def truth_vector(model, variant: str = VARIANT) -> list[float]:
    """Every free parameter's true value, in the model's vector order."""
    from slam._core import posterior_path

    return [truth_value(posterior_path(name), variant) for name in model.all_names]


def prior_table(model) -> list[tuple[str, str]]:
    """``(path, prior)`` for every free parameter, in vector order (printed by ``--validate-only``)."""
    from slam._core import posterior_path

    def describe(prior) -> str:
        fields = ("mean", "sigma", "lower_limit", "upper_limit")
        values = [f"{f}={getattr(prior, f):g}" for f in fields if hasattr(prior, f)]
        return f"{type(prior).__name__}({', '.join(values)})"

    priors = [prior for _, prior in model.prior_tuples_ordered_by_id]
    return [(posterior_path(name), describe(prior)) for name, prior in zip(model.all_names, priors)]


# --------------------------------------------------------------------------- the dataset


def ensure_dataset(root: Path) -> Path:
    """The simulated dataset, simulated (deterministically) when missing, under a lock."""
    import fcntl

    path = dataset_path(DATASET_TYPE, root)
    lock_dir = Path(root) / "output"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with open(lock_dir / f"dataset_{DATASET_TYPE}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (path / "tracer.json").is_file() or not (path / "data.fits").is_file():
            print(f"  [simulate] {path} missing; simulating the {DATASET_TYPE} dataset")
            simulate(DATASET_TYPE, root)
    return path


def dataset_id(path: Path) -> str:
    """``sha256:`` of the data, noise-map and PSF FITS bytes, in that order."""
    h = hashlib.sha256()
    for name in ("data.fits", "noise_map.fits", "psf.fits"):
        h.update((path / name).read_bytes())
    return "sha256:" + h.hexdigest()


def load_masked(root: Path):
    """The dataset as the profiling cell fits it: 3.0" mask, radial-bin light over-sampling."""
    import autolens as al

    spec = SPECS[DATASET_TYPE]
    path = ensure_dataset(root)
    dataset = al.Imaging.from_fits(
        data_path=path / "data.fits",
        psf_path=path / "psf.fits",
        noise_map_path=path / "noise_map.fits",
        pixel_scales=spec.pixel_scale,
    )
    mask = al.Mask2D.circular(
        shape_native=dataset.shape_native,
        pixel_scales=dataset.pixel_scales,
        radius=spec.mask_radius,
    )
    dataset = dataset.apply_mask(mask=mask)
    over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
        grid=dataset.grid,
        sub_size_list=list(spec.lp_sub_size_list),
        radial_list=list(spec.lp_radial_list),
        centre_list=spec.centres,
    )
    return dataset.apply_over_sampling(over_sample_size_lp=over_sample_size), path


def source_snr(dataset, data_path: Path):
    """The truth-derived source adapt image (autolens_profiling ``production_source_snr``):
    ``(data - true lens-plane image) / noise``, the lens light PSF-blurred on the light-profile
    grid, floored at ``adapt_minimum_percent`` of its maximum; uncapped. Returns
    ``(snr, minimum_percent)``."""
    import autolens as al
    import numpy as np

    try:
        from autoconf import conf

        minimum_percent = float(conf.instance["general"]["adapt"]["adapt_minimum_percent"])
    except Exception:  # noqa: BLE001 - the library default
        minimum_percent = 0.01
    tracer = al.from_json(file_path=Path(data_path) / "tracer.json")
    planes = tracer.blurred_image_2d_list_from(
        grid=dataset.grids.lp, blurring_grid=dataset.grids.blurring, psf=dataset.psf
    )
    snr = (np.asarray(dataset.data) - np.asarray(planes[0])) / np.asarray(dataset.noise_map)
    snr = np.maximum(snr, minimum_percent * np.max(snr))
    return al.Array2D(values=snr, mask=dataset.mask), minimum_percent


def pixelized_data(dataset, data_path: Path, variant: str):
    """``(dataset, adapt_images, record)`` for a pixelized variant, as the profiling cell builds
    them (``galaxy_group.standard_pixelized_data``, ``_production_config.
    production_image_mesh_grid``): the pixelization over-sampling cut on the uncapped truth S/N,
    the capped S/N as the source adapt image and, for Delaunay, the Hilbert image-plane mesh grid
    plus the zeroed circle-edge points. Keyed by the source galaxy's path, so every instance of
    the fit finds them."""
    import autolens as al
    import numpy as np

    preset = PIXELIZED_PRESETS[variant]
    spec = SPECS[DATASET_TYPE]
    lp = al.util.over_sample.over_sample_size_via_radial_bins_from(
        grid=dataset.grid,
        sub_size_list=list(spec.lp_sub_size_list),
        radial_list=list(spec.lp_radial_list),
        centre_list=spec.centres,
    )
    dataset = dataset.apply_over_sampling(
        over_sample_size_lp=lp, over_sample_size_pixelization=PIX_LOW
    )
    snr, minimum_percent = source_snr(dataset, data_path)
    above = np.asarray(snr) > PIX_SNR_CUT
    pix = al.Array2D(values=np.where(above, PIX_HIGH, PIX_LOW), mask=dataset.mask)
    dataset = dataset.apply_over_sampling(over_sample_size_lp=lp, over_sample_size_pixelization=pix)
    adapt_image = al.Array2D(values=np.minimum(np.asarray(snr), ADAPT_SNR_CAP), mask=dataset.mask)
    key = "('galaxies', 'source')"
    kwargs = {"galaxy_name_image_dict": {key: adapt_image}}
    record = {
        "preset": preset["name"],
        "adapt_image": (
            "truth-derived (human decision, autolens_profiling#544): the subtracted S/N of the "
            "true tracer (every lens-plane galaxy removed), floored at adapt_minimum_percent, "
            f"capped at S/N {ADAPT_SNR_CAP:g} for the mesh and regularization; it stands in for "
            "the earlier pipeline stage a real fit would take it from"
        ),
        "adapt_minimum_percent": minimum_percent,
        "adapt_snr_cap": ADAPT_SNR_CAP,
        "over_sample_size_pixelization_rule": {
            "source_snr_cut": PIX_SNR_CUT,
            "sub_size_above": PIX_HIGH,
            "sub_size_below": PIX_LOW,
            "pixels_above": int(above.sum()),
            "pixels_below": int((~above).sum()),
        },
    }
    if variant == "delaunay":
        image_mesh = al.image_mesh.Hilbert(
            pixels=preset["hilbert_pixels"],
            weight_power=preset["hilbert_weight_power"],
            weight_floor=preset["hilbert_weight_floor"],
        )
        mask = dataset.mask
        grid = image_mesh.image_plane_mesh_grid_from(mask=mask, adapt_data=adapt_image)
        grid = al.image_mesh.append_with_circle_edge_points(
            image_plane_mesh_grid=grid,
            centre=mask.mask_centre,
            radius=spec.mask_radius + mask.pixel_scale / 2.0,
            n_points=preset["edge_pixels"],
        )
        if int(grid.shape[0]) != delaunay_vertices():
            raise ValueError(
                f"the Hilbert mesh grid has {grid.shape[0]} points, the mesh expects "
                f"{delaunay_vertices()}"
            )
        kwargs["galaxy_name_image_plane_mesh_grid_dict"] = {key: grid}
        record.update(
            mesh="Delaunay",
            source_pixels=int(grid.shape[0]),
            image_mesh={
                "kind": "Hilbert",
                "pixels": preset["hilbert_pixels"],
                "weight_power": preset["hilbert_weight_power"],
                "weight_floor": preset["hilbert_weight_floor"],
                "edge_points": preset["edge_pixels"],
                "zeroed_pixels": preset["edge_pixels"],
            },
            regularization={"scheme": "AdaptSplit", "free": True, "priors": ADAPT_SPLIT_PRIORS},
        )
    else:
        side = preset["rect_pixels_yx"]
        record.update(
            mesh=preset["mesh"],
            source_pixels=side * side,
            shape=[side, side],
            mesh_priors=RECT_WEIGHT_PRIORS,
            regularization={"scheme": "Adapt", "free": True, "priors": "library defaults"},
        )
        if variant == "rectangular_rtu":
            record["mesh_kernel"] = {
                "bandwidth": None,
                "n_knots": None,
                "free": False,
                "note": "RectangularRTUAdaptImage kernel-CDF defaults (None: the library's own)",
            }
    return dataset, al.AdaptImages(**kwargs), record


#: The analysis settings of the profiled pixelized cells (``_production_config.
#: analysis_settings``, memo "off").
PIXELIZED_SETTINGS = {"use_border_relocator": True, "nnls_warm_start_memo": False}


def build_analysis(variant: str, dataset, data_path: Path, *, use_jax: bool):
    """``(analysis, record)``: the MGE setup's ``al.AnalysisImaging`` with the library's default
    ``Settings`` (as N = 15), or a pixelized variant's on the profiling cell's data, adapt images
    and settings, with no positions likelihood (the cell has none). ``record`` is None for mge."""
    import autolens as al

    if variant not in PIXELIZED:
        return al.AnalysisImaging(dataset=dataset, use_jax=use_jax), None
    dataset, adapt_images, record = pixelized_data(dataset, data_path, variant)
    # Both memo gates, as the profiling cell sets them (the Settings flag and the env switch).
    os.environ["AUTOARRAY_NNLS_WARM_START"] = "0"
    analysis = al.AnalysisImaging(
        dataset=dataset,
        adapt_images=adapt_images,
        settings=al.Settings(**PIXELIZED_SETTINGS),
        raise_inversion_positions_likelihood_exception=False,
        use_jax=use_jax,
    )
    record["analysis_settings"] = dict(PIXELIZED_SETTINGS)
    record["positions_likelihood"] = None
    return analysis, record


# --------------------------------------------------------------------------- the search


def make_search(
    af,
    leg: Leg,
    *,
    path_prefix: str,
    seed: int,
    pilot_max_calls: int | None,
    variant: str = VARIANT,
):
    """The leg's search at the N = 15 settings (a pilot caps only its length). A pixelized
    variant caps the vmap width at :data:`PIXELIZED_VMAP_CHUNK` (module docstring, "Memory"):
    af.NSS ``chunk_size``, Nautilus ``n_batch``."""
    common = dict(
        name=leg.sampler, path_prefix=path_prefix, number_of_cores=leg.number_of_cores, seed=seed
    )
    chunked = variant in PIXELIZED
    if leg.sampler == "nautilus":
        extra = {} if pilot_max_calls is None else {"n_like_max": pilot_max_calls}
        settings = nautilus_settings(variant)
        return af.Nautilus(**common, n_live=leg.n_live, **settings, **extra)
    if leg.sampler == "nss":
        extra = {} if pilot_max_calls is None else {"termination": PILOT_NSS_TERMINATION}
        if chunked:
            extra["chunk_size"] = PIXELIZED_VMAP_CHUNK
        return af.NSS(**common, n_live=leg.n_live, **leg.nss_settings, **extra)
    raise ValueError(f"unknown sampler {leg.sampler!r}")


def search_settings(search, sampler: str) -> dict:
    """The settings the search object actually holds (read back, not the requested ones)."""
    keys = {
        "nautilus": ("n_live", "n_batch", "f_live", "n_eff", "n_like_max", "seed"),
        "nss": (
            "n_live",
            "num_delete",
            "num_mcmc_steps",
            "termination",
            "chunk_size",
            "checkpoint_interval",
            "seed",
        ),
    }[sampler]
    out = {}
    for key in keys:
        value = getattr(search, key, None)
        if isinstance(value, float) and not math.isfinite(value):
            value = str(value)
        out[key] = value
    out["number_of_cores"] = getattr(search, "number_of_cores", None)
    return out


# --------------------------------------------------------------------------- the row


#: What each ``work`` counter means for this setup's rows.
WORK_DEFINITIONS = {
    "likelihood_evaluations": (
        "samples_info total_samples: Nautilus n_like (every likelihood call, rejected and "
        "accepted, exploration included); af.NSS evals (every forward likelihood call of the "
        "initial draws and the slice-sampling steps)"
    ),
    "gradient_evaluations": "Neither Nautilus nor af.NSS evaluates a gradient",
    "iterations": "Not instrumented: sampler-native iterations are not a common work unit",
    "retained_samples": "Length of PyAutoFit's returned sample list",
    "effective_sample_size": "No common posterior ESS estimator instrumented",
}

TIMING_DEFINITIONS = {
    "total_s": (
        "total_wall_s: elapsed search.fit call, from a fresh process (compilation included); "
        "excludes dataset loading, simulation and model construction"
    ),
    "sampling_s": "wall_s: the sampler's own clock (samples_info time)",
    "preparation_s": "Not applicable: a single search on the simulated dataset, no prerequisite fits",
    "initialization_s": "Sampler initialization (and JAX compilation) is inside total_s, not timed apart",
}


def results_path(root: Path, leg: Leg, config_name: str, seed: int, variant: str = VARIANT) -> Path:
    setup_id, host_class = split_config_name(config_name)
    return (
        Path(root)
        / "results"
        / DATASET_TYPE
        / variant
        / INSTRUMENT
        / "samplers"
        / MODEL_VARIANT
        / leg.directory
        / "explicit"
        / setup_id
        / f"seed_{seed}"
        / f"{row_stem('search', host_class)}.json"
    )


def target_id(seed: int, variant: str = VARIANT) -> str:
    """Shared by every leg of one seed: same dataset, model and seed, any sampler or host."""
    return f"{INSTRUMENT}/{DATASET_TYPE}_{variant}/seed{seed}"


def model_id(model) -> str:
    """``sha256:`` of ``model.dict()`` with its prior ids renumbered by first appearance.

    Prior ids come from a process-wide counter, so the raw dict differs between two builds of
    the same model; the renumbering keeps which parameters share a prior (the MGE bases share
    one centre and ellipticity) and drops the counter.
    """
    ids: dict = {}

    def canonical(value):
        if isinstance(value, dict):
            out = {}
            for key in sorted(value):
                item = value[key]
                if key == "id" and isinstance(item, int):
                    out[key] = ids.setdefault(item, len(ids))
                else:
                    out[key] = canonical(item)
            return out
        if isinstance(value, list):
            return [canonical(v) for v in value]
        return value

    text = json.dumps(canonical(model.dict()), sort_keys=True)
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def truths_from(model, variant: str = VARIANT) -> dict:
    """Every free parameter's true value, keyed by its dotted path."""
    from slam._core import posterior_path

    return {posterior_path(n): v for n, v in zip(model.all_names, truth_vector(model, variant))}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def _float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def diagnostics(af, result, model, analysis) -> dict:
    """Posterior, evidence, likelihood and work fields of a completed fit."""
    from slam._core import posterior_from_result, posterior_path

    samples = result.samples
    info = samples.samples_info or {}
    evals = info.get("total_samples")
    out = {
        "wall_s": _float(info.get("time")),
        "likelihood_evals": int(evals) if evals is not None else None,
        "log_evidence": _float(info.get("log_evidence")),
        "log_evidence_err": _float(info.get("log_evidence_error")),
        "max_log_likelihood": float(samples.max_log_likelihood_sample.log_likelihood),
        "max_likelihood_parameters": {
            posterior_path(name): float(value)
            for name, value in zip(samples.names, samples.max_log_likelihood(as_instance=False))
        },
        "posterior": posterior_from_result(af, result),
        "work": {
            "likelihood_evaluations": int(evals) if evals is not None else None,
            "gradient_evaluations": 0,
            "iterations": None,
            "iterations_reason": WORK_DEFINITIONS["iterations"],
            "retained_samples": len(samples.sample_list),
            "effective_sample_size": None,
            "effective_sample_size_reason": WORK_DEFINITIONS["effective_sample_size"],
            "definitions": WORK_DEFINITIONS,
        },
    }
    if out["log_evidence_err"] is None:
        out["log_evidence_err_note"] = "Not reported by the sampler"
    if evals is None:
        out["work"]["likelihood_evaluations_reason"] = "samples_info has no total_samples"
    return out


def log_likelihood_at_truth(model, analysis, variant: str = VARIANT) -> float | None:
    """The likelihood of the true model, outside the timed fit (a pixelized variant's
    hyperparameters at their :data:`REFERENCE_HYPERPARAMETERS`)."""
    try:
        instance = model.instance_from_vector(vector=truth_vector(model, variant))
        return _float(analysis.log_likelihood_function(instance=instance))
    except Exception as exc:  # never costs the row
        print(f"  log_likelihood_at_truth failed: {type(exc).__name__}: {exc}")
        return None


def write_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(row), indent=2, sort_keys=True, allow_nan=False) + "\n")


# --------------------------------------------------------------------------- resuming a leg

#: af.NSS's resume state, under ``<fit folder>/files/search_internal/`` (PyAutoFit
#: ``autofit/non_linear/search/nest/nss/search.py``).
NSS_CHECKPOINT = "nss_checkpoint.pkl"

#: The scan submit's ``--time``: the fallback basis for an earlier segment's wall.
SEGMENT_LIMIT_S = 12 * 3600

RESUMED_TIMING_NOTE = (
    "RESUMED from an af.NSS checkpoint: not a clean timing. af.NSS's sampler clock "
    "(samples_info time) restarts at the resume, so wall_s is this segment's clock plus the "
    "earlier segment(s)' wall as estimated in segments (basis given there; the iterations after "
    "the last checkpoint of a killed segment are lost and redone); the resumed segment also "
    "recompiles. likelihood_evals, the dead points, log Z and the posterior are cumulative over "
    "segments. log Z, max log L and mode recovery are valid; wall_s and wall_s / "
    "likelihood_evals are not comparable with an unresumed leg."
)


def is_unfinished_row(row_path: Path) -> bool:
    """Whether ``row_path`` is the ``failed`` row of a killed first segment: not completed, and
    not itself a resumed row (only two segments are ever summed)."""
    try:
        row = json.loads(row_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return (
        row.get("completed") is False
        and str(row.get("status")).startswith("failed:")
        and not row.get("resumed")
    )


def refuse_existing(row_path: Path, output_dir: Path, *, resume: bool) -> None:
    """Refuse to overwrite a timed leg. Without ``resume`` an existing row *or* output folder
    refuses; with it only a completed or already resumed row does (the output folder is what is
    resumed). A segment killed by SLURM's time limit catches SIGTERM and writes a ``failed`` row
    on its way out, so that row must not block the resume that finishes the leg."""
    if not resume:
        if row_path.exists() or output_dir.exists():
            # A timed leg is never resumed (a resumed Nautilus clock reads 3-4x high) nor overwritten.
            raise SystemExit(
                f"{row_path.relative_to(ROOT)} or {output_dir.relative_to(ROOT)} already exists: "
                "move it aside to rerun this leg fresh"
            )
        return
    if row_path.exists() and not is_unfinished_row(row_path):
        raise SystemExit(
            f"--resume: {row_path.relative_to(ROOT)} already exists: a resumed segment never "
            "overwrites a row, except the failed row its own killed segment wrote"
        )
    if not output_dir.exists():
        raise SystemExit(
            f"--resume: {output_dir.relative_to(ROOT)} does not exist: nothing to resume "
            "(run without --resume)"
        )


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text()
    except OSError:
        return None


def earlier_segment(fit_dir: Path, *, is_complete: bool) -> dict:
    """What the killed segment left in its fit folder, read before the resumed fit rewrites it,
    and its wall as an explicit estimate with its basis.

    ``fit_dir`` is the search's ``paths.output_path`` (``<output_dir>/nss/<identifier>``). Refuses
    (``SystemExit``) when there is no checkpoint there (af.NSS would start fresh: a different
    identifier, or a segment killed before its first checkpoint) or the fit is complete.

    The estimate, in order of preference:

    - ``checkpoint_mtime - .start_time``: the search's start (``files/.start_time``, written by
      the fit's ``Timer`` at the segment's start and kept on resume) to the last checkpoint
      write. It includes the segment's start-up and compile and excludes the iterations after
      the last checkpoint (lost, and redone by the resumed segment).
    - ``status.json`` ``resources.wall_s``: the attempt's wall at its last status write.
    - the submit's ``--time`` (12 h), a ceiling.
    """
    if is_complete:
        raise SystemExit(
            f"--resume: {fit_dir.relative_to(ROOT)} is a completed fit: nothing to resume"
        )
    checkpoint = fit_dir / "files" / "search_internal" / NSS_CHECKPOINT
    if not checkpoint.exists():
        found = sorted(p.relative_to(ROOT).as_posix() for p in fit_dir.parent.rglob(NSS_CHECKPOINT))
        raise SystemExit(
            f"--resume: no {checkpoint.relative_to(ROOT)}: af.NSS would start fresh, not resume "
            f"(checkpoints under {fit_dir.parent.relative_to(ROOT)}: {found or 'none'})"
        )
    checkpoint_mtime = checkpoint.stat().st_mtime
    start_time = _float(_read_text(fit_dir / "files" / ".start_time"))
    status_text = _read_text(Path(f"{fit_dir}.status.json"))
    try:
        status = json.loads(status_text) if status_text else {}
    except json.JSONDecodeError:
        status = {}
    status_wall = _float((status.get("resources") or {}).get("wall_s"))

    def iso(epoch):
        if epoch is None:
            return None
        return datetime.fromtimestamp(epoch, UTC).isoformat().replace("+00:00", "Z")

    segment = {
        "segment": 1,
        "measured": False,
        "checkpoint_written_at": iso(checkpoint_mtime),
        "search_started_at": iso(start_time),
        "status": {k: status.get(k) for k in ("state", "attempt", "job", "started", "updated")}
        | {"resources_wall_s": status_wall},
    }
    if start_time is not None and checkpoint_mtime > start_time:
        segment["wall_s"] = checkpoint_mtime - start_time
        segment["wall_s_basis"] = (
            "estimate: last nss_checkpoint.pkl write minus files/.start_time (the search's "
            "start, kept on resume): start-up and compile included, the iterations after the "
            "last checkpoint (lost, redone in the next segment) excluded"
        )
    elif status_wall is not None:
        segment["wall_s"] = status_wall
        segment["wall_s_basis"] = (
            "estimate: the earlier attempt's status.json resources.wall_s at its last status "
            "write (files/.start_time unreadable)"
        )
    else:
        segment["wall_s"] = float(SEGMENT_LIMIT_S)
        segment["wall_s_basis"] = (
            "estimate: the submit's --time (12 h), a ceiling; neither files/.start_time nor "
            "status.json recorded the earlier segment's wall"
        )
    return segment


def resumed_fields(earlier: dict, environ) -> dict:
    """The row fields a resumed segment adds before its fit: the flags and both segments."""
    return {
        "resumed": True,
        "timing_comparable": False,
        "timing_note": RESUMED_TIMING_NOTE,
        "segments": [
            earlier,
            {
                "segment": 2,
                "measured": True,
                "slurm_job_id": environ.get("SLURM_JOB_ID"),
                "slurm_array_job_id": environ.get("SLURM_ARRAY_JOB_ID"),
                "slurm_array_task_id": environ.get("SLURM_ARRAY_TASK_ID"),
                "wall_s": None,
                "wall_s_basis": "af.NSS samples_info time of this segment (its own clock)",
                "total_wall_s": None,
            },
        ],
    }


def finish_resumed_timing(row: dict) -> None:
    """After the resumed fit: record this segment's clocks and make ``wall_s`` the explicit sum
    of the segments (the earlier one an estimate), keeping this segment's own clock too."""
    current = row["segments"][-1]
    current["wall_s"] = row.get("wall_s")
    current["total_wall_s"] = row.get("total_wall_s")
    walls = [segment.get("wall_s") for segment in row["segments"]]
    if all(isinstance(w, (int, float)) for w in walls):
        row["wall_s_segment"] = current["wall_s"]
        row["wall_s"] = float(sum(walls))
        row["wall_s_estimated"] = True
        row["wall_s_note"] = (
            "sum of segments[].wall_s: this segment's af.NSS clock plus the earlier segment's "
            "estimated wall (see its wall_s_basis); not comparable with an unresumed leg"
        )


# --------------------------------------------------------------------------- the CLI


def parse_args(argv, sampler, variant: str = VARIANT):
    legs = [name for name in VARIANT_LEGS[variant] if LEGS[name].sampler == sampler]
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--leg", required=True, choices=legs, help="the run, from LEGS")
    parser.add_argument("--seed", type=int, default=SEED, help="sampler seed (N = 15: 1)")
    parser.add_argument("--hardware-id", default=None, help="override the leg's hardware id")
    parser.add_argument(
        "--local",
        action="store_true",
        help="laptop pilot: the leg's backend on this machine (jax_gpu -> jax_cpu)",
    )
    parser.add_argument(
        "--cores",
        type=int,
        default=None,
        help="override the leg's number_of_cores (laptop pilots only)",
    )
    parser.add_argument(
        "--pilot-max-calls",
        type=int,
        default=None,
        help="pilot: Nautilus n_like_max / af.NSS one outer iteration; the row goes under output/",
    )
    parser.add_argument(
        "--validate-only", action="store_true", help="build everything, fit nothing"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "af.NSS only: resume a killed leg from its checkpoint in the existing output folder "
            "(the row is flagged resumed, timing not comparable)"
        ),
    )
    args = parser.parse_args(argv)
    if args.resume and sampler != "nss":
        parser.error("--resume is for af.NSS legs only (a resumed Nautilus clock reads 3-4x high)")
    if args.resume and args.pilot_max_calls is not None:
        parser.error("--resume is for timed legs, not pilots")
    if (args.local or args.cores is not None) and args.pilot_max_calls is None:
        parser.error("--local / --cores are for pilots only: pass --pilot-max-calls")
    if args.pilot_max_calls is not None and args.pilot_max_calls <= 0:
        parser.error("--pilot-max-calls must be positive")
    return args


def resolve_leg(args) -> tuple[Leg, str]:
    """The leg as it runs here, and its config name."""
    leg = LEGS[args.leg]
    config_name = leg.config_name
    if args.local:
        fields = parse_config_name(config_name)
        backend = LOCAL_BACKEND[fields.backend]
        config_name = f"local_{backend}_{fields.inversion}_{fields.precision}"
    hardware_id = args.hardware_id or ("laptop" if args.local else leg.hardware_id)
    cores = args.cores if args.cores is not None else leg.number_of_cores
    leg = replace(leg, number_of_cores=cores, hardware_id=hardware_id)
    return leg, config_name


def set_environment(backend: str, cores: int) -> dict:
    """The backend's environment (``slam._core.set_backend_env``), plus one numba thread per
    worker on a numba leg. Must run before ``import autolens``."""
    from slam._core import set_backend_env

    env = set_backend_env(backend, cores)
    if backend == "numba_cpu":
        os.environ.update(NUMBA_WORKER_THREADS)
        env.update(NUMBA_WORKER_THREADS)
    return env


#: The row's model description per variant.
MODEL_DESCRIPTIONS = {
    "mge": (
        "build_model_realistic: the parameters of autolens_profiling galaxy_group.build_model('multi_galaxy_hard', 'mge') (3423ed02), "
        "3 x (MGE 20 linear Gaussians + PowerLaw), ExternalShear, 2 x MGE 20 Gaussians; "
        "40 free parameters; library-default priors except sigma 0.1 Gaussian lens centres "
        "(human decision 2026-12-02)"
    ),
    "delaunay": (
        "build_model_realistic('delaunay'): the parameters of autolens_profiling "
        "galaxy_group.build_model('multi_galaxy_hard', 'delaunay') (#548), 3 x (MGE 20 linear "
        "Gaussians + PowerLaw), ExternalShear, one source at z = 1.0 with Delaunay 1250 + 30 "
        "zeroed edge vertices and free AdaptSplit; 35 free parameters; library-default priors "
        "except sigma 0.1 Gaussian lens centres (human decision 2026-12-02), production "
        "AdaptSplit priors (autolens_profiling#544)"
    ),
    "rectangular": (
        "build_model_realistic('rectangular'): the parameters of autolens_profiling "
        "galaxy_group.build_model('multi_galaxy_hard', 'rectangular') (#548), 3 x (MGE 20 "
        "linear Gaussians + PowerLaw), ExternalShear, one source at z = 1.0 with "
        "RectangularBilinearAdaptImage 35 x 35 (free weight power and floor) and free Adapt; "
        "37 free parameters; library-default priors except sigma 0.1 Gaussian lens centres "
        "(human decision 2026-12-02), production mesh-weight priors (autolens_profiling#544)"
    ),
    "rectangular_rtu": (
        "build_model_realistic('rectangular_rtu'): the 'rectangular' model with the mesh "
        "RectangularRTUAdaptImage 35 x 35 (free weight power and floor; kernel bandwidth and "
        "n_knots at their defaults, not free) and free Adapt; 37 free parameters "
        "(autolens_profiling#544, human 2026-12-07)"
    ),
}


def run_search(argv=None, *, sampler: str, variant: str = VARIANT) -> int:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r} ({VARIANTS})")
    args = parse_args(argv, sampler, variant)
    leg, config_name = resolve_leg(args)
    fields = parse_config_name(config_name)
    env = set_environment(fields.backend, leg.number_of_cores)

    from autonerves import jax_wrapper  # noqa: F401

    if os.environ.get("AUTOLENS_INFERENCE_SMOKE") == "1":
        print(f"[smoke] {sampler} / {leg.name}: imports + module setup OK; exiting.")
        return 0

    import autofit as af
    import autolens as al
    from slam._core import library_revisions_or_note, release_pin_from, slurm_job_id_from

    af.conf.instance.push(new_path=ROOT / "config", output_path=ROOT / "output")
    pilot = args.pilot_max_calls is not None
    setup_id, host_class = split_config_name(config_name)
    results_root = ROOT / "output" / "autolens" / "pilot" if pilot else ROOT
    row_path = results_path(results_root, leg, config_name, args.seed, variant)
    run_segment = f"{leg.directory}/{setup_id}/seed_{args.seed}"
    path_prefix = f"autolens/samplers/{DATASET_TYPE}/{variant}/{INSTRUMENT}/{run_segment}"
    if pilot:
        path_prefix = f"autolens/pilot/samplers/{DATASET_TYPE}/{variant}/{INSTRUMENT}/{run_segment}"
    output_dir = ROOT / "output" / path_prefix

    dataset, data_path = load_masked(ROOT)
    model = build_model_realistic(variant)
    expected = FREE_PARAMETERS_BY_VARIANT[variant]
    if model.prior_count != expected:
        raise ValueError(f"expected {expected} free parameters, got {model.prior_count}")
    use_jax = fields.backend != "numba_cpu"
    analysis, pixelized_record = build_analysis(variant, dataset, data_path, use_jax=use_jax)
    search = make_search(
        af,
        leg,
        path_prefix=path_prefix,
        seed=args.seed,
        pilot_max_calls=args.pilot_max_calls,
        variant=variant,
    )
    print(
        f"  {sampler} / {leg.name}: config {config_name}, n_live {leg.n_live}, "
        f"settings {leg.nss_settings if sampler == 'nss' else nautilus_settings(variant)}, cores {leg.number_of_cores}, use_jax {use_jax}, free parameters {model.prior_count}, "
        f"pilot {args.pilot_max_calls}"
    )
    if args.validate_only:
        for path, prior in prior_table(model):
            print(f"    {path:60s} {prior}")
        print(f"  validated; no fit. Row would be {row_path.relative_to(ROOT)}")
        return 0
    if not pilot:
        refuse_existing(row_path, output_dir, resume=args.resume)
    earlier = None
    if args.resume:
        # The fit folder af.NSS will use: the identifier of this search and model, as fit sets it.
        search.paths.model = model
        fit_dir = Path(search.paths.output_path)
        earlier = earlier_segment(fit_dir, is_complete=search.paths.is_complete)
        print(
            f"  RESUMED SEGMENT: af.NSS continues from {fit_dir.relative_to(ROOT)}/files/"
            f"search_internal/{NSS_CHECKPOINT} (written {earlier['checkpoint_written_at']}); "
            f"earlier segment ~{earlier['wall_s']:.0f} s ({earlier['wall_s_basis']}). "
            "The row is flagged resumed; its timing is not comparable."
        )

    revisions, revisions_note = library_revisions_or_note(ROOT)
    row = {
        "schema_version": 2,
        "target": target_id(args.seed, variant),
        "dataset_class": DATASET_TYPE,
        "instrument": INSTRUMENT,
        "variant": variant,
        "likelihood": {"dataset_type": DATASET_TYPE, "variant": variant},
        "model_variant": MODEL_VARIANT,
        "dataset_id": dataset_id(data_path),
        "dataset_id_basis": "sha256 of data.fits, noise_map.fits and psf.fits bytes, in order",
        "model": model_id(model),
        "model_description": MODEL_DESCRIPTIONS[variant],
        "free_parameters": model.prior_count,
        "prior_policy": PRIOR_POLICY if variant == VARIANT else PIXELIZED_PRIOR_POLICY,
        "pipeline": "search",
        "sampler": sampler,
        "leg": leg.name,
        "search_settings": search_settings(search, sampler),
        "n_live": leg.n_live,
        "n_batch": nautilus_settings(variant)["n_batch"] if sampler == "nautilus" else None,
        "settings_source": (
            "Science/development/galilean_ns galilean_ns_mge.py and hpc/batch_gpu/"
            "submit_mge_{nautilus,a100} (the N = 15 comparison, 2026-12-02)"
        ),
        "config_name": config_name,
        "backend": fields.backend,
        "inversion": fields.inversion,
        "precision": fields.precision,
        "use_jax": use_jax,
        "analysis_settings": (
            "library default al.Settings (as the N = 15 build_analysis)"
            if pixelized_record is None
            else PIXELIZED_SETTINGS
        ),
        "cores": leg.number_of_cores,
        "environment_exports": env,
        "seed": args.seed,
        "test_mode": bool(os.environ.get("PYAUTO_TEST_MODE")),
        "pilot": pilot,
        "pilot_max_calls": args.pilot_max_calls,
        "version": getattr(al, "__version__", None),
        "library_revisions": revisions,
        "release_pin": release_pin_from(os.environ),
        "host": socket.gethostname(),
        "slurm_job_id": slurm_job_id_from(os.environ),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "experiment_protocol": EXPERIMENT_PROTOCOL,
        "initialization": {
            "mode": "cold",
            "recipe": "Draw from the model's priors; no earlier run's information",
            "sources": [],
        },
        "environment": {
            "hardware_id": leg.hardware_id,
            "compilation": "cold",
            "cache": "unknown",
            "cache_reason": "Not independently measured; operator did not declare state",
        },
        "preparation_s": None,
        "preparation_s_reason": TIMING_DEFINITIONS["preparation_s"],
        "initialization_s": None,
        "initialization_s_reason": TIMING_DEFINITIONS["initialization_s"],
        "timing_definitions": TIMING_DEFINITIONS,
        "measured_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "completed": False,
        "status": "incomplete",
        "output_path": output_dir.relative_to(ROOT).as_posix(),
    }
    if revisions_note:
        row["library_revisions_note"] = revisions_note
    if leg.name in {scan.name for scan in NSS_SCAN_LEGS}:
        row["settings_scan"] = (
            "af.NSS settings scan (autolens_profiling#540): n_live, num_delete and "
            "num_mcmc_steps varied from the baseline leg a100_nss_live500; every other "
            "setting the baseline's"
        )
    if pixelized_record is not None:
        row["pixelization"] = pixelized_record
        row["truth_note"] = (
            "The hyperparameters have no truth: truths and log_likelihood_at_truth take them at "
            "the profiled cell's iid draw 0 (REFERENCE_HYPERPARAMETERS), with the true lenses and "
            "shear. max_log_likelihood may exceed log_likelihood_at_truth by optimising the "
            "hyperparameters; judge the mode on the lens parameters."
        )
    if leg.name in {ref.name for ref in PIXELIZED_REFERENCE_LEGS.values()}:
        row["logz_reference"] = (
            "af.NSS log Z reference leg (autolens_profiling#544): n_live 250, num_delete 125, "
            "num_mcmc_steps = d, the N = 40 scan's leg H at this variant's dimension"
        )
    if pilot:
        row["status_note"] = "PILOT: capped run, never a result (written under output/)"
    if earlier is not None:
        row.update(resumed_fields(earlier, os.environ))
    try:
        from _inference_cli import device_info_dict

        row["device"] = device_info_dict()
    except Exception as exc:
        row["device"] = {"error": f"{type(exc).__name__}: {exc}"}

    start = time.perf_counter()
    try:
        result = search.fit(model=model, analysis=analysis)
    except BaseException as exc:
        row["total_wall_s"] = time.perf_counter() - start
        row["status"] = f"failed: {type(exc).__name__}: {exc}"
        if earlier is not None:
            finish_resumed_timing(row)
        write_row(row_path, row)
        raise
    row["total_wall_s"] = time.perf_counter() - start
    row.update(completed=True, status="complete")
    try:
        row.update(diagnostics(af, result, model, analysis))
        row["truths"] = truths_from(model, variant)
        relabel_sources(row)  # a no-op for a pixelized variant: one source, no source centres
        row["log_likelihood_at_truth"] = log_likelihood_at_truth(model, analysis, variant)
    except Exception as exc:  # the fit completed; a diagnostics failure never costs the row
        row["status"] = f"complete; diagnostics failed: {type(exc).__name__}: {exc}"
    if earlier is not None:
        finish_resumed_timing(row)
    write_row(row_path, row)
    print(
        f"  {row['status']}: wall {row.get('wall_s')} s (fit {row['total_wall_s']:.1f} s), "
        f"evals {row.get('likelihood_evals')}, log Z {row.get('log_evidence')}, "
        f"max log L {row.get('max_log_likelihood')} -> {row_path.relative_to(ROOT)}"
    )
    return 0
