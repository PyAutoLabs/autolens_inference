"""Fixed single-search sampler comparison problems, one per lens setup (Insight phase 2a).

autolens_inference#81. PyAutoInsight's results table compares samplers only where two or more
of them fitted the **same model to the same dataset**. The SLaM validation rows cannot do that:
each stage's priors are chained from the previous stage's result, so two runs never fit the
same model. This module defines one **fixed problem** per lens setup (fixed model, fixed priors,
the setup's simulator dataset, no chaining) and runs it with one search, so Nautilus (the
baseline) and af.NSS are compared on one likelihood.

The problems
------------

:data:`PROBLEMS` holds eight, keyed by their setup id ``<dataset_type>/<variant>/<instrument>``.
Each reuses its SLaM family's ``load`` (the dataset, its masking and over-sampling, exactly as
the validation rows fit it) and builds the model as follows.

The four single-search families (``point_source_image/image_plane``, ``cluster/source_plane``,
``cluster/image_plane``, ``weak/isothermal``) already fit one search, ``modeling[1]``: the fixed
problem **is** that search's model, priors and analysis (the family's own stage builder), with
the stage's Nautilus ``n_live`` / ``n_batch``.

The four MGE families (``imaging/mge``, ``interferometer/mge``, ``group/mge``,
``multi_galaxy/mge``) are three- or two-stage SLaM chains. Their fixed problem is the
**parametric model of the headline stage ``mass_total[1]``** in its default ``linear`` lens-light
mode, with the chained inputs replaced by fixed ones:

- every lens mass is a ``PowerLaw`` with free centre, ellipticity, Einstein radius and slope at
  the library-default priors, except that each lens of a multi-deflector setup (group,
  multi_galaxy) takes a ``GaussianPrior(sigma=0.1")`` centre on its observed position (the
  ``multi_galaxy_hard`` rule, which stops two lenses swapping labels); a group's extra galaxies
  keep the chain's free ``dPIEMassSph`` dispersion, ``U(0, 300)``;
- the lens light is the chain's linear MGE (intensities solved at every evaluation) with its
  centre and ellipticity **fixed to the simulator's true lens light**: the stand-in for the
  ``light[1]`` result the chain would pass in;
- the source is the chain's MGE with free centre and ellipticity at ``source_lp[1]``'s priors;
- an ``ExternalShear`` at the library-default priors.

That gives 12 free parameters for imaging and interferometer, 14 for group and 18 for
multi_galaxy: the free-parameter counts of the committed ``mass_total[1]`` rows. The Nautilus
settings are ``mass_total[1]``'s (``n_live`` 150, 250 for multi_galaxy; ``n_batch`` 20).

The samplers
------------

Nautilus at the stage settings above (the baseline) and af.NSS at the library defaults
(``n_live`` 200, ``num_delete`` 50, ``num_mcmc_steps`` 5, ``termination`` -3) with
``checkpoint_interval`` 20. Seeds 0, 1 and 2. On the A100 both run with ``number_of_cores=1``
(JAX vectorises each batch on the GPU).

The row
-------

One ``search.json`` per problem, sampler and seed, in the mirrored search layout::

    results/<dataset_type>/<variant>/<instrument>/samplers/fixed/<sampler>_live<n_live>/
        explicit/<setup_id>/seed_<n>/search.json

with ``pipeline: "search"`` (no stage), the declared ``likelihood``, ``dataset_id`` (sha256 of
the dataset files) and ``model`` (sha256 of the model with renumbered prior ids), so the
exporter binds it to the catalogue setup and PyAutoInsight groups every sampler of one problem.
It records ``truths``, ``truth_delta_sigma`` and the likelihood at the truth. Seed 0 also draws
the max-likelihood fit (``fit.png`` beside the row, the viz producer's ``subplot_fit`` with
``quick_update=True``, ported from autolens_profiling ``_profile_cli._draw_fit``); a smoke run
draws nothing. A pilot (``--pilot``, or a capped ``--pilot-max-calls``) writes its row and
figure under the gitignored ``output/autolens/pilot/`` instead, so a pilot can never become a
result.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import math
import os
import socket
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
for _path in (str(ROOT), str(ROOT / "scripts" / "misc")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from _inference_cli import parse_config_name, row_stem, split_config_name  # noqa: E402
from searches._multi_galaxy_hard import (  # noqa: E402
    TIMING_DEFINITIONS,
    _float,
    diagnostics,
    model_id,
    refuse_existing,
    search_settings,
    write_row,
)

MODEL_VARIANT = "fixed"
SAMPLERS = ("nautilus", "nss")
SEEDS = (0, 1, 2)
#: The seed whose run draws ``fit.png`` (one figure per problem and sampler).
FIGURE_SEED = 0
FIT_PNG = "fit.png"

#: af.NSS at the library defaults (PyAutoFit ``af.NSS``), checkpointing every 20 iterations as
#: the multi_galaxy_hard legs do.
NSS_SETTINGS = {
    "n_live": 200,
    "num_delete": 50,
    "num_mcmc_steps": 5,
    "termination": -3.0,
    "checkpoint_interval": 20,
}
#: The pilot NSS termination: one outer iteration, then stop at any finite gap.
PILOT_NSS_TERMINATION = 1.0e30

#: A100 hardware ids: 4 CPUs per task for both samplers.
A100_HARDWARE_ID = "ral-a100-1gpu-4cpu"

EXPERIMENT_PROTOCOL = "fixed-single-search-problem-v1"
PRIOR_POLICY = "fixed-problem"
#: Sigma of the GaussianPrior on each lens's mass centre in a multi-deflector setup.
LENS_CENTRE_SIGMA = 0.1


# --------------------------------------------------------------------------- the problems


@dataclass(frozen=True)
class Problem:
    """One fixed comparison problem: a setup, its family's dataset and a fixed model."""

    dataset_type: str
    variant: str
    instrument: str
    #: ``() -> slam._core.Family``, imported lazily (the family modules import the stack).
    family: Callable
    #: ``(leg, context) -> (model, analysis)``.
    build: Callable
    #: ``(leg, context, model) -> {posterior key: truth}``.
    truths: Callable
    #: The figure kind of :func:`draw_fit`.
    figure: str
    inversion: str
    transformer: str | None
    n_live: int
    n_batch: int
    description: str
    #: ``af.NSS`` ``chunk_size`` (``None``: one vmap over all live points). The
    #: interferometer likelihood holds every visibility per particle, so its 200-point vmap
    #: exhausts memory (killed at >36 GB on the laptop pilot); chunking changes batching only.
    nss_chunk_size: int | None = None

    @property
    def setup(self) -> str:
        return f"{self.dataset_type}/{self.variant}/{self.instrument}"

    def config_name(self, *, local: bool) -> str:
        where, backend = ("local", "jax_cpu") if local else ("hpc_a100", "jax_gpu")
        name = f"{where}_{backend}_{self.inversion}_fp64"
        return f"{name}_{self.transformer}" if self.transformer else name


def _family(module: str, name: str) -> Callable:
    def get():
        import importlib

        return getattr(importlib.import_module(f"slam.{module}"), name)

    return get


# ---- the four single-search families: their own modeling[1] -----------------------------


def _modeling_build(leg, context):
    family = leg.family
    model, analysis, _ = family.stages[0].build(leg, context, {})
    return model, analysis


def _context_truths(leg, context, model):
    """The family's own truths, keyed as the posterior is (``slam._core.posterior_keys``).

    A cluster's model is the factor graph's global model, whose names carry the factor
    index (``0.galaxies.main_0.mass.b0``) where the family keyed its truths on the plain
    model (``galaxies.main_0.mass.b0``): such a key takes the truth of its unprefixed name.
    """
    from slam._core import posterior_keys

    keys = set(posterior_keys(list(model.all_names)))
    truths = {}
    for key in keys:
        plain = key.split(".", 1)[1] if key.split(".", 1)[0].isdigit() else key
        if key in context.truths:
            truths[key] = context.truths[key]
        elif plain in context.truths:
            truths[key] = context.truths[plain]
    missing = keys - set(truths)
    if missing:
        raise ValueError(f"the family's truths miss free parameters {sorted(missing)}")
    return truths


# ---- the four MGE families: mass_total[1] with fixed inputs -------------------------------


def fixed_mge(al, mask_radius, *, total_gaussians, gaussian_per_basis, sigma_min, light):
    """The chain's linear lens-light MGE with every Gaussian's centre and ellipticity fixed to
    the true light profile ``light`` (the ``light[1]`` result's stand-in): 0 free parameters,
    the intensities still solved linearly at every evaluation."""
    bulge = al.model_util.mge_model_from(
        mask_radius=mask_radius,
        total_gaussians=total_gaussians,
        gaussian_per_basis=gaussian_per_basis,
        sigma_min=sigma_min,
        centre_fixed=tuple(float(c) for c in light.centre),
    )
    ell = tuple(float(e) for e in getattr(light, "ell_comps", (0.0, 0.0)))
    for gaussian in bulge.profile_list:
        gaussian.ell_comps = ell
    if bulge.prior_count != 0:
        raise ValueError(f"fixed lens-light MGE has {bulge.prior_count} free parameters")
    return bulge


def power_law(af, al, centre=None):
    """A ``PowerLaw`` at the library-default priors; ``centre`` gives it a sigma 0.1" Gaussian
    centre on that position (multi-deflector setups)."""
    mass = af.Model(al.mp.PowerLaw)
    if centre is not None:
        mass.centre.centre_0 = af.GaussianPrior(mean=float(centre[0]), sigma=LENS_CENTRE_SIGMA)
        mass.centre.centre_1 = af.GaussianPrior(mean=float(centre[1]), sigma=LENS_CENTRE_SIGMA)
    return mass


def _shear_field(af, al):
    return af.Model(al.MassField, redshift=0.5, shear=af.Model(al.mp.ExternalShear))


def _tracer_truth(leg):
    """``(lens-plane galaxies, source galaxies, shear)`` of ``dataset/.../tracer.json``."""
    tracer = leg.al.from_json(file_path=str(leg.dataset_path / "tracer.json"))
    galaxies = list(tracer.galaxies)
    fields = list(getattr(tracer, "fields", None) or [])
    return _split_truth(galaxies, fields)


def _split_truth(galaxies, fields):
    lenses = [g for g in galaxies if g.redshift < 0.75]
    sources = [g for g in galaxies if g.redshift >= 0.75]
    shears = [g.shear for g in [*galaxies, *fields] if getattr(g, "shear", None) is not None]
    if len(shears) > 1:
        raise ValueError(f"truth has {len(shears)} shears; expected at most one")
    return lenses, sources, (shears[0] if shears else None)


def truth_from(path: str, galaxies: dict, shear) -> float:
    """The true value of one free parameter, from its dotted path.

    ``galaxies`` maps the model's galaxy names (``lens``, ``lens_0``, ``source``,
    ``extra_galaxies.0``) to the simulator's galaxies; ``shear`` is the true
    ``ExternalShear`` (``None``: the simulation has none, so its truth is zero). A
    ``PowerLaw``'s slope against an ``Isothermal`` truth is 2.0 (``Isothermal.slope``).
    """
    parts = path.split(".")
    leaf = parts[-1]
    if "shear" in parts:
        return 0.0 if shear is None else float(getattr(shear, leaf))
    if parts[0] == "galaxies":
        name, component = parts[1], parts[2]
    elif parts[0] == "extra_galaxies":
        name, component = f"extra_galaxies.{parts[1]}", parts[2]
    else:
        raise KeyError(path)
    profile = getattr(galaxies[name], component)
    if leaf.startswith("centre_"):
        return float(profile.centre[int(leaf[-1])])
    if leaf.startswith("ell_comps_"):
        return float(getattr(profile, "ell_comps", (0.0, 0.0))[int(leaf[-1])])
    return float(getattr(profile, leaf))


def path_truths(model, galaxies: dict, shear) -> dict:
    """Every free parameter's truth keyed as the row's posterior (``posterior_keys``), plus
    the derived ``shear_magnitude`` the posterior also carries."""
    from slam._core import posterior_keys, posterior_path

    names = list(model.all_names)
    truths = {
        key: truth_from(posterior_path(name), galaxies, shear)
        for key, name in zip(posterior_keys(names), names)
    }
    if "gamma_1" in truths and "gamma_2" in truths:
        truths["shear_magnitude"] = math.hypot(truths["gamma_1"], truths["gamma_2"])
    return truths


def _source_mge(al, mask_radius, **kwargs):
    return al.model_util.mge_model_from(
        mask_radius=mask_radius, total_gaussians=20, centre_prior_is_uniform=False, **kwargs
    )


def build_imaging(leg, context):
    af, al = leg.af, leg.al
    (lens,), _, _ = _tracer_truth(leg)
    model = af.Collection(
        galaxies=af.Collection(
            lens=af.Model(
                al.Galaxy,
                redshift=0.5,
                bulge=fixed_mge(
                    al,
                    context.mask_radius,
                    total_gaussians=20,
                    gaussian_per_basis=1,
                    sigma_min=context.dataset.pixel_scales[0] / 10.0,
                    light=lens.bulge,
                ),
                disk=None,
                mass=power_law(af, al),
            ),
            source=af.Model(
                al.Galaxy,
                redshift=1.0,
                bulge=_source_mge(al, context.mask_radius, gaussian_per_basis=1),
                disk=None,
            ),
        ),
        fields=_shear_field(af, al),
    )
    analysis = al.AnalysisImaging(
        dataset=context.dataset, use_jax=leg.use_jax, settings=context.settings
    )
    return model, analysis


def truths_single_lens(leg, context, model):
    (lens,), (source,), shear = _tracer_truth(leg)
    return path_truths(model, {"lens": lens, "source": source}, shear)


def build_interferometer(leg, context):
    af, al = leg.af, leg.al
    model = af.Collection(
        galaxies=af.Collection(
            lens=af.Model(al.Galaxy, redshift=0.5, bulge=None, disk=None, mass=power_law(af, al)),
            source=af.Model(
                al.Galaxy, redshift=1.0, bulge=_source_mge(al, context.mask_radius), disk=None
            ),
        ),
        fields=_shear_field(af, al),
    )
    analysis = al.AnalysisInterferometer(
        dataset=context.dataset, use_jax=leg.use_jax, settings=context.settings
    )
    return model, analysis


def _group_truth(dataset_type):
    from simulators._galaxy_group import truth_galaxies

    return _split_truth(*truth_galaxies(dataset_type))


def build_multi_galaxy(leg, context):
    """multi_galaxy ``mass_total[1]``: two PowerLaw deflectors (sigma 0.1" centres on the
    observed positions, the Einstein radius ``U(0, 3)`` as ``source_lp[1]`` bounds it), each
    with its fixed two-basis MGE light, one shear, an MGE source."""
    af, al = leg.af, leg.al
    from slam._group import analysis
    from slam._multi_galaxy import UPPER_EINSTEIN_RADIUS

    spec = context.spec
    lens_truths, _, _ = _group_truth("multi_galaxy")
    lenses = {}
    for i, centre in enumerate(spec.main_lens_centres):
        mass = power_law(af, al, centre)
        mass.einstein_radius = af.UniformPrior(lower_limit=0.0, upper_limit=UPPER_EINSTEIN_RADIUS)
        lenses[f"lens_{i}"] = af.Model(
            al.Galaxy,
            redshift=0.5,
            bulge=fixed_mge(
                al,
                spec.mask_radius,
                total_gaussians=20,
                gaussian_per_basis=2,
                sigma_min=spec.pixel_scale / 10.0,
                light=lens_truths[i].bulge,
            ),
            mass=mass,
        )
    model = af.Collection(
        galaxies=af.Collection(
            **lenses,
            source=af.Model(al.Galaxy, redshift=1.0, bulge=_source_mge(al, spec.mask_radius)),
        ),
        fields=_shear_field(af, al),
    )
    return model, analysis(leg, context)


def truths_multi_galaxy(leg, context, model):
    lenses, (source,), shear = _group_truth("multi_galaxy")
    # The extra galaxy (light only) is noise-scaled out, not modelled: only the two deflectors.
    deflectors = [g for g in lenses if getattr(g, "mass", None) is not None]
    galaxies = {f"lens_{i}": g for i, g in enumerate(deflectors)}
    return path_truths(model, {**galaxies, "source": source}, shear)


def build_group(leg, context):
    """group ``mass_total[1]``: the main lens a PowerLaw (sigma 0.1" centre), each extra galaxy
    the chain's dPIE with a free dispersion ``U(0, 300)``, every light a fixed MGE, one shear,
    an MGE source (``sigma_min`` 1e-4, as the chain's)."""
    af, al = leg.af, leg.al
    from slam._group import analysis, dpie

    spec = context.spec
    sigma_min = spec.pixel_scale / 10.0
    lens_truths, _, _ = _group_truth("group")
    main = lens_truths[: len(spec.main_lens_centres)]
    extra = lens_truths[len(spec.main_lens_centres) :]
    lenses = {
        f"lens_{i}": af.Model(
            al.Galaxy,
            redshift=0.5,
            bulge=fixed_mge(
                al,
                spec.mask_radius,
                total_gaussians=20,
                gaussian_per_basis=1,
                sigma_min=sigma_min,
                light=main[i].bulge,
            ),
            mass=power_law(af, al, centre),
        )
        for i, centre in enumerate(spec.main_lens_centres)
    }
    extras = [
        af.Model(
            al.Galaxy,
            redshift=0.5,
            bulge=fixed_mge(
                al,
                spec.mask_radius,
                total_gaussians=10,
                gaussian_per_basis=1,
                sigma_min=sigma_min,
                light=extra[i].bulge,
            ),
            mass=dpie(leg, centre, af.UniformPrior(lower_limit=0.0, upper_limit=300.0)),
        )
        for i, centre in enumerate(spec.extra_galaxies_centres)
    ]
    model = af.Collection(
        galaxies=af.Collection(
            **lenses,
            source=af.Model(
                al.Galaxy,
                redshift=1.0,
                bulge=_source_mge(al, spec.mask_radius, gaussian_per_basis=1, sigma_min=0.0001),
            ),
        ),
        fields=_shear_field(af, al),
        extra_galaxies=af.Collection(extras),
    )
    return model, analysis(leg, context)


def truths_group(leg, context, model):
    lenses, (source,), shear = _group_truth("group")
    n_main = len(context.spec.main_lens_centres)
    galaxies = {f"lens_{i}": g for i, g in enumerate(lenses[:n_main])}
    galaxies.update({f"extra_galaxies.{i}": g for i, g in enumerate(lenses[n_main:])})
    return path_truths(model, {**galaxies, "source": source}, shear)


_FIXED_LIGHT = (
    "the lens light the chain's linear MGE with centre and ellipticity fixed to the simulator's "
    "true light (the light[1] result's stand-in); "
)
_MASS_TOTAL = (
    "mass_total[1] of the {chain} SLaM chain (default linear lens-light mode) without chaining: "
    "{mass}; {light}the source MGE (20 Gaussians) "
    "with free centre and ellipticity at source_lp[1]'s priors; ExternalShear at library-default "
    "priors. {n} free parameters."
)

PROBLEMS = {
    problem.setup: problem
    for problem in (
        Problem(
            "imaging",
            "mge",
            "hst",
            _family("_imaging_mge", "FAMILY"),
            build_imaging,
            truths_single_lens,
            "imaging",
            "dense",
            None,
            150,
            20,
            _MASS_TOTAL.format(
                chain="imaging MGE",
                light=_FIXED_LIGHT,
                mass="a PowerLaw with library-default priors",
                n=12,
            ),
        ),
        Problem(
            "interferometer",
            "mge",
            "sma",
            _family("_interferometer", "MGE"),
            build_interferometer,
            truths_single_lens,
            "interferometer",
            "dense",
            "nufft",
            150,
            20,
            _MASS_TOTAL.format(
                chain="interferometer MGE",
                mass="a PowerLaw with library-default priors (no lens light)",
                light="",
                n=12,
            ),
            nss_chunk_size=20,
        ),
        Problem(
            "group",
            "mge",
            "euclid",
            _family("_group", "FAMILY_MGE"),
            build_group,
            truths_group,
            "imaging",
            "dense",
            None,
            150,
            20,
            _MASS_TOTAL.format(
                chain="group MGE",
                light=_FIXED_LIGHT,
                mass=(
                    "the main lens a PowerLaw (library-default priors, sigma 0.1 Gaussian centre "
                    "on its observed position), each extra galaxy a dPIEMassSph with free "
                    "sigma U(0, 300)"
                ),
                n=14,
            ),
        ),
        Problem(
            "multi_galaxy",
            "mge",
            "hst",
            _family("_multi_galaxy", "FAMILY_MGE"),
            build_multi_galaxy,
            truths_multi_galaxy,
            "imaging",
            "dense",
            None,
            250,
            20,
            _MASS_TOTAL.format(
                chain="multi_galaxy MGE",
                light=_FIXED_LIGHT,
                mass=(
                    "two PowerLaw deflectors (library-default priors, sigma 0.1 Gaussian centres "
                    "on the observed positions, Einstein radius U(0, 3))"
                ),
                n=18,
            ),
        ),
        Problem(
            "point_source_image",
            "image_plane",
            "simple",
            _family("_point", "IMAGE_PLANE"),
            _modeling_build,
            _context_truths,
            "point_source",
            "na",
            None,
            100,
            50,
            "modeling[1] of the point_source_image/image_plane family (searches._point_runner."
            "point_model: Isothermal, Einstein radius U(0.5, 4.0), PointSolved source; "
            "FitPositionsImagePairAllSolved). 5 free parameters.",
        ),
        Problem(
            "cluster",
            "source_plane",
            "simple",
            _family("_cluster", "SOURCE_PLANE"),
            _modeling_build,
            _context_truths,
            "cluster",
            "na",
            None,
            100,
            50,
            "modeling[1] of the cluster/source_plane family (slam._cluster.cluster_model: 2 "
            "dPIEMassSph main galaxies, 10 members on one sigma_ref, NFW host; "
            "FitPositionsSourceSolved). 11 free parameters.",
        ),
        Problem(
            "cluster",
            "image_plane",
            "simple",
            _family("_cluster", "IMAGE_PLANE"),
            _modeling_build,
            _context_truths,
            "cluster",
            "na",
            None,
            100,
            50,
            "modeling[1] of the cluster/image_plane family (slam._cluster.cluster_model; "
            "FitPositionsImagePairRepeatSolved, CertifiedPointSolver). 11 free parameters.",
        ),
        Problem(
            "weak",
            "isothermal",
            "simple",
            _family("_weak", "ISOTHERMAL"),
            _modeling_build,
            _context_truths,
            "weak",
            "dense",
            None,
            100,
            100,
            "modeling[1] of the weak/isothermal family (slam._weak.weak_model: elliptical "
            "Isothermal). 5 free parameters.",
        ),
    )
}


# --------------------------------------------------------------------------- the dataset


def dataset_id(path: Path) -> str:
    """``sha256:`` over every ``.fits`` / ``.json`` / ``.csv`` file of the dataset folder, in
    sorted relative-path order, each preceded by its relative path."""
    h = hashlib.sha256()
    files = sorted(
        p for p in Path(path).rglob("*") if p.is_file() and p.suffix in (".fits", ".json", ".csv")
    )
    if not files:
        raise FileNotFoundError(f"no dataset files under {path}")
    for p in files:
        h.update(p.relative_to(path).as_posix().encode() + b"\0")
        h.update(p.read_bytes())
    return "sha256:" + h.hexdigest()


def open_shim_leg(problem: Problem, af, al, config_name: str, seed: int, *, use_jax: bool):
    """What a family's ``load`` and stage builders read off a :class:`slam._core.Leg`, without
    the SLaM leg's output tree: the stack, the flags of this setup, the dataset path."""
    family = problem.family()
    fields = parse_config_name(config_name)
    cli = SimpleNamespace(
        backend=fields.backend,
        inversion=fields.inversion,
        transformer=problem.transformer,
        use_mixed_precision=False,
        memo="off",
        mesh=None,
        mesh_pixels=None,
        config_name=config_name,
        seed=seed,
    )
    return SimpleNamespace(
        af=af,
        al=al,
        cli=cli,
        family=family,
        instrument=problem.instrument,
        dataset_class=family.data_class,
        dataset_path=ROOT / "dataset" / family.data_class / problem.instrument,
        root=ROOT,
        use_jax=use_jax,
        config_name=config_name,
        seed=seed,
        test_mode=False,
        lens_light_mode="linear",
        nautilus=lambda stage, settings_search=None: None,
    )


def load_context(leg):
    """The family's context, under a lock: concurrent array tasks never simulate one dataset
    twice at once."""
    lock_dir = ROOT / "output"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with open(lock_dir / f"dataset_{leg.dataset_class}_{leg.instrument}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        context = leg.family.load(leg)
    if isinstance(context, int):
        raise SystemExit(context)
    return context


# --------------------------------------------------------------------------- the figure


def draw_fit(fit, image_path: Path, kind: str, solver=None) -> None:
    """Write ``image_path/fit.png`` with the viz producer's plotter (autolens_profiling
    ``_profile_cli._draw_fit``, ported: ``quick_update=True`` always writes ``fit.png``)."""
    if kind == "imaging":
        from autolens.imaging.model.plotter import PlotterImaging

        PlotterImaging(image_path=image_path).fit_imaging(fit=fit, quick_update=True)
    elif kind == "interferometer":
        from autolens.interferometer.model.plotter import PlotterInterferometer

        PlotterInterferometer(image_path=image_path).fit_interferometer(fit=fit, quick_update=True)
    elif kind in ("point_source", "cluster"):
        from autolens.point.model.plotter import PlotterPoint
        from autolens.point.model.visualizer import curves_for_point_fits

        fits = list(fit) if kind == "cluster" else [fit]
        solver = solver if solver is not None else getattr(fits[0], "solver", None)
        curves = curves_for_point_fits(fits=fits, solver=solver)
        plotter = PlotterPoint(image_path=image_path)
        if kind == "cluster":
            plotter.fit_point_combined(
                fit_list=fits, curves=curves, solver=solver, quick_update=True
            )
        else:
            plotter.fit_point(fit=fits[0], quick_update=True, curves=curves)
    elif kind == "weak":
        from autolens.weak.model.plotter import PlotterWeak

        PlotterWeak(image_path=image_path).fit_weak(fit=fit, quick_update=True)
        written = Path(image_path) / "subplot_fit_weak.png"
        if written.is_file():
            os.replace(written, Path(image_path) / FIT_PNG)
    else:
        raise ValueError(f"no fit.png plotter for {kind!r}")


def eager_fit(problem: Problem, af, al, config_name: str, seed: int, instance):
    """The NumPy fit of ``instance``: the problem rebuilt with ``use_jax=False``. Returns
    ``(fit, solver)``; a cluster's fit is the list of its per-source fits."""
    leg = open_shim_leg(problem, af, al, config_name, seed, use_jax=False)
    context = load_context(leg)
    _, analysis = problem.build(leg, context)
    solver = getattr(context, "solver", None)
    if problem.figure == "cluster":
        fits = []
        for i, factor in enumerate(analysis.model_factors):
            factor_instance = instance[i] if _indexable(instance) else instance
            fits.append(factor.analysis.fit_from(instance=factor_instance))
        return fits, solver
    return analysis.fit_from(instance=instance), solver


def _indexable(instance) -> bool:
    try:
        instance[0]
    except (TypeError, KeyError, IndexError, AttributeError):
        return False
    return True


def render_fit_png(problem, af, al, config_name, seed, instance, cell_dir: Path) -> Path | None:
    """``cell_dir/fit.png`` of ``instance``, or None. Never raises: a figure that fails to draw
    must not cost the row it describes. Drawn in a temp folder and renamed into place."""
    import shutil
    import tempfile

    if os.environ.get("AUTOLENS_INFERENCE_SMOKE") == "1":
        return None
    target = Path(cell_dir) / FIT_PNG
    try:
        target.unlink(missing_ok=True)
        fit, solver = eager_fit(problem, af, al, config_name, seed, instance)
        with tempfile.TemporaryDirectory(prefix="fit_png_") as tmp:
            draw_fit(fit, Path(tmp), problem.figure, solver=solver)
            written = Path(tmp) / FIT_PNG
            if not written.is_file():
                raise FileNotFoundError(f"the {problem.figure} plotter wrote no {FIT_PNG}")
            staged = Path(cell_dir) / ".fit_png.tmp"
            shutil.copyfile(written, staged)
            os.replace(staged, target)
    except Exception as exc:  # noqa: BLE001 — see the docstring
        (Path(cell_dir) / ".fit_png.tmp").unlink(missing_ok=True)
        print(f"  WARNING: fit.png NOT RENDERED ({type(exc).__name__}: {exc}); row kept")
        return None
    print(f"  [fit.png] {target}")
    return target


# --------------------------------------------------------------------------- the search


def sampler_directory(sampler: str, n_live: int) -> str:
    return f"{sampler}_live{n_live}"


def make_search(af, sampler, problem, *, path_prefix, seed, cores, pilot_max_calls):
    common = dict(name=sampler, path_prefix=path_prefix, number_of_cores=cores, seed=seed)
    if sampler == "nautilus":
        extra = {} if pilot_max_calls is None else {"n_like_max": pilot_max_calls}
        return af.Nautilus(**common, n_live=problem.n_live, n_batch=problem.n_batch, **extra)
    if sampler == "nss":
        settings = dict(NSS_SETTINGS, chunk_size=problem.nss_chunk_size)
        if pilot_max_calls is not None:
            settings["termination"] = PILOT_NSS_TERMINATION
        return af.NSS(**common, **settings)
    raise ValueError(f"unknown sampler {sampler!r}")


def results_path(root: Path, problem: Problem, sampler: str, config_name: str, seed: int) -> Path:
    setup_id, host_class = split_config_name(config_name)
    n_live = problem.n_live if sampler == "nautilus" else NSS_SETTINGS["n_live"]
    return (
        Path(root)
        / "results"
        / problem.dataset_type
        / problem.variant
        / problem.instrument
        / "samplers"
        / MODEL_VARIANT
        / sampler_directory(sampler, n_live)
        / "explicit"
        / setup_id
        / f"seed_{seed}"
        / f"{row_stem('search', host_class)}.json"
    )


def target_id(problem: Problem, seed: int) -> str:
    """Shared by every sampler of one problem and seed."""
    return (
        f"{problem.instrument}/{problem.dataset_type}_{problem.variant}_{MODEL_VARIANT}/seed{seed}"
    )


def truth_vector(model, truths: dict) -> list[float] | None:
    from slam._core import posterior_keys

    keys = posterior_keys(list(model.all_names))
    if any(key not in truths for key in keys):
        return None
    return [truths[key] for key in keys]


def log_likelihood_at_truth(model, analysis, truths) -> float | None:
    vector = truth_vector(model, truths)
    if vector is None:
        return None
    try:
        instance = model.instance_from_vector(vector=vector)
        return _float(analysis.log_likelihood_function(instance=instance))
    except Exception as exc:  # never costs the row
        print(f"  log_likelihood_at_truth failed: {type(exc).__name__}: {exc}")
        return None


# --------------------------------------------------------------------------- the CLI


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--sampler", required=True, choices=SAMPLERS)
    parser.add_argument("--seed", type=int, default=0, help="sampler seed (the campaign: 0 1 2)")
    parser.add_argument(
        "--local", action="store_true", help="laptop pilot: jax_cpu instead of the A100"
    )
    parser.add_argument(
        "--cores", type=int, default=1, help="number_of_cores (1: JAX vectorises the batch)"
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="pilot: an uncapped run whose row and fit.png go under output/autolens/pilot/",
    )
    parser.add_argument(
        "--pilot-max-calls",
        type=int,
        default=None,
        help="pilot: Nautilus n_like_max / af.NSS one outer iteration; row under output/",
    )
    parser.add_argument(
        "--validate-only", action="store_true", help="build everything, fit nothing"
    )
    args = parser.parse_args(argv)
    if args.pilot_max_calls is not None:
        args.pilot = True
    if args.local and not args.pilot and not args.validate_only:
        parser.error("--local is for pilots only: pass --pilot or --pilot-max-calls")
    if args.pilot_max_calls is not None and args.pilot_max_calls <= 0:
        parser.error("--pilot-max-calls must be positive")
    return args


def run_problem(setup: str, argv=None) -> int:
    from slam._core import (
        library_revisions_or_note,
        posterior_keys,
        release_pin_from,
        set_backend_env,
        slurm_job_id_from,
        truth_delta_sigma_from,
    )

    problem = PROBLEMS[setup]
    args = parse_args(argv)
    config_name = problem.config_name(local=args.local)
    fields = parse_config_name(config_name)
    env = set_backend_env(fields.backend, args.cores)

    from autonerves import jax_wrapper  # noqa: F401

    if os.environ.get("AUTOLENS_INFERENCE_SMOKE") == "1":
        print(f"[smoke] {setup} / {args.sampler}: imports + module setup OK; exiting.")
        return 0

    import autofit as af
    import autolens as al

    af.conf.instance.push(new_path=ROOT / "config", output_path=ROOT / "output")
    pilot = args.pilot
    setup_id, host_class = split_config_name(config_name)
    results_root = ROOT / "output" / "autolens" / "pilot" if pilot else ROOT
    row_path = results_path(results_root, problem, args.sampler, config_name, args.seed)
    n_live = problem.n_live if args.sampler == "nautilus" else NSS_SETTINGS["n_live"]
    run_segment = f"{sampler_directory(args.sampler, n_live)}/{setup_id}/seed_{args.seed}"
    path_prefix = f"autolens/samplers/{problem.setup}/{MODEL_VARIANT}/{run_segment}"
    if pilot:
        path_prefix = f"autolens/pilot/{path_prefix.split('/', 1)[1]}"
    output_dir = ROOT / "output" / path_prefix

    leg = open_shim_leg(problem, af, al, config_name, args.seed, use_jax=True)
    context = load_context(leg)
    model, analysis = problem.build(leg, context)
    truths = problem.truths(leg, context, model)
    search = make_search(
        af,
        args.sampler,
        problem,
        path_prefix=path_prefix,
        seed=args.seed,
        cores=args.cores,
        pilot_max_calls=args.pilot_max_calls,
    )
    print(
        f"  {setup} / {args.sampler}: config {config_name}, free parameters {model.prior_count}, "
        f"settings {search_settings(search, args.sampler)}, pilot {args.pilot_max_calls}"
    )
    if args.validate_only:
        keys = posterior_keys(list(model.all_names))
        for key in keys:
            print(f"    {key:60s} truth {truths.get(key)}")
        print(f"  log L at truth: {log_likelihood_at_truth(model, analysis, truths)}")
        print(f"  validated; no fit. Row would be {row_path.relative_to(ROOT)}")
        return 0
    if not pilot:
        refuse_existing(row_path, output_dir, resume=False)

    revisions, revisions_note = library_revisions_or_note(ROOT)
    data_path = leg.dataset_path
    row = {
        "schema_version": 2,
        "target": target_id(problem, args.seed),
        "dataset_class": leg.dataset_class,
        "instrument": problem.instrument,
        "variant": problem.variant,
        "likelihood": {"dataset_type": problem.dataset_type, "variant": problem.variant},
        "model_variant": MODEL_VARIANT,
        "dataset_id": dataset_id(data_path),
        "dataset_id_basis": (
            "sha256 over the dataset folder's .fits/.json/.csv files in sorted relative-path "
            "order, each preceded by its path"
        ),
        "model": model_id(model),
        "model_description": problem.description,
        "free_parameters": model.prior_count,
        "prior_policy": PRIOR_POLICY,
        "pipeline": "search",
        "sampler": args.sampler,
        "search_settings": search_settings(search, args.sampler),
        "n_live": n_live,
        "n_batch": problem.n_batch if args.sampler == "nautilus" else None,
        "settings_source": (
            "Nautilus: the family's SLaM stage settings (mass_total[1] or modeling[1]); "
            "af.NSS: library defaults, checkpoint_interval 20 (autolens_inference#81)"
        ),
        "config_name": config_name,
        "backend": fields.backend,
        "inversion": fields.inversion,
        "transformer": problem.transformer,
        "precision": fields.precision,
        "use_jax": True,
        "analysis_settings": "the family's load(): al.Settings defaults (no mixed precision, no memo)",
        "cores": args.cores,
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
            "hardware_id": "laptop" if args.local else A100_HARDWARE_ID,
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
    if pilot:
        row["status_note"] = "PILOT: laptop or capped run, never a result (written under output/)"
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
        write_row(row_path, row)
        raise
    row["total_wall_s"] = time.perf_counter() - start
    row.update(completed=True, status="complete")
    try:
        row.update(diagnostics(af, result, model, analysis))
        row["truths"] = truths
        row["truth_delta_sigma"] = truth_delta_sigma_from(row["posterior"], truths)
        row["log_likelihood_at_truth"] = log_likelihood_at_truth(model, analysis, truths)
    except Exception as exc:  # the fit completed; a diagnostics failure never costs the row
        row["status"] = f"complete; diagnostics failed: {type(exc).__name__}: {exc}"
    write_row(row_path, row)
    if args.seed == FIGURE_SEED or pilot:
        instance = result.samples.max_log_likelihood()
        render_fit_png(problem, af, al, config_name, args.seed, instance, row_path.parent)
    print(
        f"  {row['status']}: wall {row.get('wall_s')} s (fit {row['total_wall_s']:.1f} s), "
        f"evals {row.get('likelihood_evals')}, log Z {row.get('log_evidence')}, "
        f"max log L {row.get('max_log_likelihood')} (truth {row.get('log_likelihood_at_truth')}) "
        f"-> {row_path.relative_to(ROOT)}"
    )
    return 0
