"""The cluster families: one Nautilus search over a factor graph, on the shared core.

The pipeline is ``autolens_workspace/scripts/cluster/modeling.py``: ONE Nautilus search
(``n_live=100``, ``n_batch=50``) of one shared lens model, fitted to every multiply-imaged
source at once — one ``AnalysisPoint`` per source, each wrapped in an ``af.AnalysisFactor``
of the same model and summed by an ``af.FactorGraphModel``. Each source is a parameter-free
``PointSolved`` at its own redshift, so the lens is multi-plane and the source centres are
solved analytically.

The model, fit classes and point solver are the current profiled cell's
(``autolens_profiling/scripts/misc/likelihood_breakdown/cluster_standard.py`` at 99618e530:
``load_cell``, ``model``, ``build_solver``), on two datasets (``--instrument``):

- ``simple`` (``dataset/cluster/simple``, ``scripts/misc/simulators/cluster.py``): the reviewed
  gallery fixture profiling fits, copied byte-for-byte (``simulators/simple_cluster/``). Seven
  positions, five at z = 1 and two at z = 2, from a velocity-dispersion ``dPIEMassSph`` tracer:
  two main galaxies, ten members scaled from one ``sigma_ref`` (85 km/s), an
  ``NFWMCRLudlowSph`` host. The parameters are recorded against the simulator truth.
- ``pandora`` (``dataset/cluster/pandora``, Abell 2744, ``simulators/pandora_cluster/``): 24
  observed positions in seven families (z = 1.688 to 5.662), the ``mass.csv`` dPIE pair and NFW
  host and 188 luminosity-scaled members (sigma = sigma_ref L^0.25, r_cut = 5 L^0.7). Observed
  data has no truth: the row's ``truths`` are the gallery's **reference model** (its fixed
  starting configuration, sigma_ref 150 km/s), and the row says so (``truth_kind``).
- ``macs_j0416`` is not run yet. TODO(autolens_inference#84): port profiling's downloaded,
  checksummed ``macs_j0416_cluster/`` fixture and its 222-potential model (H0 = 70 cosmology,
  passed through ``cosmology=``).

Each dataset's model has 11 free parameters: per main galaxy a free centre, ``sigma`` and
``r_cut`` (``r_core``, redshifts and cosmology fixed); one shared member normalisation
``sigma_ref``; a free host centre at fixed ``mass_at_200``; and parameter-free sources.

The two likelihoods differ only in the fit class (decision D3 of the profiling cluster
campaign, human 2026-10-29: "the cluster default setup should use solved"):

- :data:`SOURCE_PLANE` (``cluster/source_plane``) — ``al.FitPositionsSourceSolved``, the
  workspace's search-stage fit, which ray-traces the observed images back and never
  forward-solves;
- :data:`IMAGE_PLANE` (``cluster/image_plane``) — ``al.FitPositionsImagePairRepeatSolved``,
  forward-solving every source's images with ``al.CertifiedPointSolver`` built as profiling's
  ``build_solver(..., point_solver="certified")`` builds it: ``for_grid`` on the standard
  cell's solver grid (Simple 100 x 100 @ 1", Pandora 120 x 120 @ 1"), the field box the grid's
  extent, ``magnification_threshold`` 0.1, library defaults otherwise. The certified solver is
  the cell's canonical one since 2026-12-06 (the triangle ``PointSolver`` this family used
  before loses one of Simple's ``point_0`` images). The workspace has no image-plane cluster
  search, so this family is ``modeling.py``'s search with the profiled image-plane fit swapped in.
  At Pandora's reference model two families' certified solves are flagged; inside JIT the
  solver then fails closed (NaN log L), so a search treats such a point as impossible.

The analyses are built with ``al.AnalysisPoint.list_from`` (PyAutoLens#922), so under JAX the
factor graph traces the lens model once for every family through the lead factor's
``shared_state_from``, as the profiled likelihood does.

Departures from ``modeling.py``, each forced by the ruling "workspace pipeline + profiled
preset" (human, 2026-11-02):

1. **The parameterisation is the profiled cell's** (above), not the workspace's.
2. **The priors are a search's, not the profiled cell's.** Profiling times one call at the
   prior medians, so it puts 1%-wide Gaussians on the truth; a search that started there would
   measure a fit nobody runs. Each main-galaxy centre takes a Gaussian of sigma
   :data:`MAIN_CENTRE_SIGMA` on its light centre (``main_lens_centres.json``; Pandora's are the
   ``mass.csv`` centres); the host centre a Gaussian of sigma :data:`HOST_CENTRE_SIGMA` on
   ``host_halo_centre.json``; every main-galaxy ``sigma`` / ``r_cut`` and the member
   ``sigma_ref`` a box ``U(value / b, b value)`` around the truth or reference value, with ``b``
   from :data:`PRIOR_BOX`: 2 for Simple, whose value is the simulator truth, and 5 for Pandora,
   whose reference is only the gallery's starting configuration. At ``b = 2`` the Pandora fits
   (autolens_inference#84, both seeds) piled up on four box edges: ``main_0`` sigma and
   ``r_cut`` on their lower edges and ``sigma_ref`` within 4 sigma of its upper one.
3. **Every analysis is given** ``use_jax=leg.use_jax`` (the workspace hard-codes ``True``),
   so the row says what it ran.

Changed in autolens_inference#84: the old ``dPIEMassB0Sph`` model (13 free parameters), its
simulator truth with six images and the triangle ``PointSolver`` are retired, so rows before it
are a different model on a different dataset; Pandora is new.

The likelihood has no linear inversion, so the leaves accept only ``--inversion na`` and the
Optimal setups profiling measured (``jax_cpu_na_fp64`` on a RAL CPU node, ``jax_gpu_na_fp64``
on an A100).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
for _path in (str(_ROOT), str(_ROOT / "scripts" / "misc")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from simulators import pandora_cluster, simple_cluster  # noqa: E402

from _inference_cli import auto_simulate_if_missing  # noqa: E402
from slam._core import Family, Stage, posterior_keys  # noqa: E402
from slam._point import (  # noqa: E402
    PROFILED_SETUPS,
    SEARCH_NAME,
    STAGE_KEY,
    refuse_unprofiled_setup,
)

#: The cluster datasets a leg can fit (``--instrument``).
INSTRUMENTS = ("simple", "pandora")
#: TODO(autolens_inference#84): MACS J0416, once its fixture is ported.
NOT_YET = {"macs_j0416": "MACS J0416 is not ported yet (autolens_inference#84)"}

#: The search's priors (departure 2 in the module docstring).
MAIN_CENTRE_SIGMA = 0.1
HOST_CENTRE_SIGMA = 1.0
PRIOR_BOX = {"simple": 2.0, "pandora": 5.0}

#: The standard cell's solver grid (profiling ``cluster_standard.STANDARD_SOLVER``, decision
#: D1). The certified solver takes its field box from this grid's extent and its
#: ``magnification_threshold``; the refinement settings are the triangle solver's, kept only
#: so the grid reads as profiling's does.
STANDARD_SOLVER = {
    "shape_native": (100, 100),
    "pixel_scales": 1.0,
    "pixel_scale_precision": 0.001,
    "magnification_threshold": 0.1,
    "residual_threshold": 10.0,
}
#: Pandora's field, 120 x 120 @ 1" (+-60"), so every observed image lies inside it
#: (profiling ``cluster_standard.PANDORA_SOLVER``).
PANDORA_SOLVER = {**STANDARD_SOLVER, "shape_native": (120, 120)}
SOLVERS = {"simple": STANDARD_SOLVER, "pandora": PANDORA_SOLVER}

#: What the row's ``truths`` are, per dataset.
TRUTH_KIND = {
    "simple": "simulator truth (the gallery tracer.json the Simple dataset was made from)",
    "pandora": (
        "reference model, not a truth: the gallery's fixed starting configuration "
        f"(autolens_visualization {pandora_cluster.GALLERY_SCRIPT} at "
        f"{pandora_cluster.GALLERY_REVISION}: mass.csv dPIE pair + NFW host, 188 members at "
        f"sigma_ref {pandora_cluster.SIGMA_REF:g} km/s); truth_delta_sigma measures distance "
        "from it"
    ),
}


def _centres(path: Path) -> list[tuple[float, float]]:
    """The (y, x) centres of a simulator ``Grid2DIrregular`` JSON."""
    values = json.loads(path.read_text())["arguments"]["values"]["array"]
    return [(float(y), float(x)) for y, x in values]


def _check_pinned(directory: Path, fixture) -> None:
    """The dataset's fixture files must be the pinned ones (byte-for-byte profiling's)."""
    for filename in fixture.INPUTS:
        path = Path(directory) / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != fixture.SHA256[filename]:
            raise ValueError(
                f"{path} is not the pinned fixture (sha256 {digest}); delete "
                f"{Path(directory)} and rerun to re-copy it from {fixture.DIRECTORY}"
            )


#: A member profile's fixed settings, besides its centre and cut radius.
_MEMBER_FIXED = ("r_core", "redshift_object", "redshift_source", "H0", "Om0")


def _member(fixed: dict, centre, sigma_scale: float, r_cut: float) -> dict:
    """A member's fixed profile settings; its sigma is ``sigma_ref * sigma_scale``."""
    return {
        "centre": tuple(float(v) for v in centre),
        "sigma_scale": float(sigma_scale),
        "r_cut": float(r_cut),
        **{key: float(fixed[key]) for key in _MEMBER_FIXED},
    }


def cluster_cell(al, instrument: str, dataset_path: Path) -> SimpleNamespace:
    """The dataset and the truth (Simple) or reference (Pandora) lens of ``instrument``: what
    :func:`cluster_model` builds the search model from. Mirrors profiling's ``load_cell``."""
    dataset_path = Path(dataset_path)
    if instrument == "simple":
        _check_pinned(dataset_path, simple_cluster)
        dataset_list = al.list_from_csv(file_path=dataset_path / "point_datasets.csv")
        lens_plane = al.from_json(file_path=dataset_path / "tracer.json").planes[0]
        main, members, host = lens_plane[:2], lens_plane[2:-1], lens_plane[-1]
        sigma_ref = simple_cluster.SIGMA_REF
        member_specs = [
            _member(
                {key: getattr(g.mass, key) for key in _MEMBER_FIXED},
                g.mass.centre,
                g.mass.sigma / sigma_ref,
                g.mass.r_cut,
            )
            for g in members
        ]
        gallery_revision = simple_cluster.GALLERY_REVISION
    elif instrument == "pandora":
        loaded = pandora_cluster.load(dataset_path)
        dataset_list = loaded["dataset_list"]
        *main, host = loaded["main"]
        sigma_ref = pandora_cluster.SIGMA_REF
        source_redshift = max(float(d.redshift) for d in dataset_list)
        fixed = {
            "r_core": 0.0,
            "redshift_object": pandora_cluster.LENS_REDSHIFT,
            "redshift_source": source_redshift,
            "H0": pandora_cluster.H0,
            "Om0": pandora_cluster.OM0,
        }
        table = loaded["members"]
        member_specs = [
            _member(
                fixed,
                centre,
                float(lum) ** pandora_cluster.SIGMA_EXPONENT,
                pandora_cluster.R_CUT_REF * float(lum) ** pandora_cluster.R_CUT_EXPONENT,
            )
            for centre, lum in zip(table.centres, table.luminosities, strict=True)
        ]
        gallery_revision = pandora_cluster.GALLERY_REVISION
    else:
        raise ValueError(f"unknown cluster instrument {instrument!r}; expected {INSTRUMENTS}")
    return SimpleNamespace(
        instrument=instrument,
        dataset_list=dataset_list,
        main=list(main),
        members=member_specs,
        member_redshift=float(host.redshift),
        sigma_ref=float(sigma_ref),
        host=host,
        main_centres=_centres(dataset_path / "main_lens_centres.json"),
        host_centre=_centres(dataset_path / "host_halo_centre.json")[0],
        gallery_revision=gallery_revision,
        cosmology=None,
    )


def build_solver(al, settings: dict):
    """``al.CertifiedPointSolver.for_grid`` on the standard cell's grid: the field box is the
    grid's extent, ``magnification_threshold`` the cell's, every other setting the library
    default (profiling ``cluster_standard.build_solver(..., point_solver="certified")``)."""
    grid = al.Grid2D.uniform(
        shape_native=tuple(settings["shape_native"]),
        pixel_scales=settings["pixel_scales"],
        origin=tuple(settings.get("origin") or (0.0, 0.0)),
    )
    return al.CertifiedPointSolver.for_grid(
        grid=grid, magnification_threshold=settings["magnification_threshold"]
    )


def _load(fit_positions_cls: str):
    def load(leg):
        code = refuse_unprofiled_setup(leg, PROFILED_SETUPS)
        if code is not None:
            return code
        if leg.instrument in NOT_YET:
            print(f"ERROR: {NOT_YET[leg.instrument]}", file=sys.stderr)
            return 2
        if leg.instrument not in INSTRUMENTS:
            print(
                f"ERROR: the cluster families fit --instrument {' / '.join(INSTRUMENTS)}, "
                f"not {leg.instrument!r}",
                file=sys.stderr,
            )
            return 2
        al = leg.al
        auto_simulate_if_missing(
            leg.dataset_path,
            dataset_type=leg.dataset_class,
            instrument=leg.instrument,
            workspace_root=leg.root,
        )
        context = cluster_cell(al, leg.instrument, leg.dataset_path)
        context.solver_settings = SOLVERS[leg.instrument]
        context.solver = build_solver(al, context.solver_settings)
        context.fit_positions_cls = getattr(al, fit_positions_cls)
        _, context.truths = cluster_model(leg.af, al, context)
        return context

    return load


def _box(af, truth: float, box: float, truth_by_id: dict):
    prior = af.UniformPrior(lower_limit=truth / box, upper_limit=truth * box)
    truth_by_id[prior.id] = truth
    return prior


def _gaussian(af, mean: float, sigma: float, truth: float, truth_by_id: dict):
    prior = af.GaussianPrior(mean=mean, sigma=sigma)
    truth_by_id[prior.id] = truth
    return prior


def cluster_model(af, al, context):
    """``(model, truths)``: the profiled cluster model under the search's priors, and the truth
    (Simple) or reference value (Pandora) of every free parameter keyed as the row's posterior
    is (:func:`slam._core.posterior_keys`), so ``truth_delta_sigma`` is a key intersection.

    The galaxies, their order and every fixed value are profiling's ``simple_cluster.lens_model``
    / ``pandora_cluster.lens_model``; only the priors of the 11 free parameters differ."""
    truth_by_id: dict[int, float] = {}
    box = PRIOR_BOX[context.instrument]
    galaxies = {}
    for i, (galaxy, light_centre) in enumerate(zip(context.main, context.main_centres)):
        truth = galaxy.mass
        mass = af.Model(al.mp.dPIEMassSph)
        mass.redshift_object = truth.redshift_object
        mass.redshift_source = truth.redshift_source
        mass.H0, mass.Om0 = truth.H0, truth.Om0
        mass.r_core = truth.r_core
        mass.centre.centre_0 = _gaussian(
            af, light_centre[0], MAIN_CENTRE_SIGMA, float(truth.centre[0]), truth_by_id
        )
        mass.centre.centre_1 = _gaussian(
            af, light_centre[1], MAIN_CENTRE_SIGMA, float(truth.centre[1]), truth_by_id
        )
        mass.r_cut = _box(af, float(truth.r_cut), box, truth_by_id)
        mass.sigma = _box(af, float(truth.sigma), box, truth_by_id)
        galaxies[f"main_{i}"] = af.Model(al.Galaxy, redshift=galaxy.redshift, mass=mass)

    # One shared normalisation; each member's sigma follows it by its fixed scale.
    sigma_ref = _box(af, context.sigma_ref, box, truth_by_id)
    for i, member in enumerate(context.members):
        mass = af.Model(al.mp.dPIEMassSph)
        mass.redshift_object = member["redshift_object"]
        mass.redshift_source = member["redshift_source"]
        mass.H0, mass.Om0 = member["H0"], member["Om0"]
        mass.r_core = member["r_core"]
        mass.centre = member["centre"]
        mass.r_cut = member["r_cut"]
        mass.sigma = sigma_ref * member["sigma_scale"]
        galaxies[f"scaling_{i}"] = af.Model(al.Galaxy, redshift=context.member_redshift, mass=mass)

    truth = context.host.dark
    dark = af.Model(
        al.mp.NFWMCRLudlowSph,
        mass_at_200=truth.mass_at_200,
        redshift_object=truth.redshift_object,
        redshift_source=truth.redshift_source,
    )
    host_0, host_1 = context.host_centre
    dark.centre.centre_0 = _gaussian(
        af, host_0, HOST_CENTRE_SIGMA, float(truth.centre[0]), truth_by_id
    )
    dark.centre.centre_1 = _gaussian(
        af, host_1, HOST_CENTRE_SIGMA, float(truth.centre[1]), truth_by_id
    )
    galaxies["host_halo"] = af.Model(al.Galaxy, redshift=context.host.redshift, dark=dark)

    # The source galaxy carries its point under the dataset's name, which pairs it with
    # that dataset's analysis.
    for i, dataset in enumerate(context.dataset_list):
        galaxies[f"source_{i}"] = af.Model(
            al.Galaxy,
            redshift=float(dataset.redshift),
            **{dataset.name: af.Model(al.ps.PointSolved)},
        )

    model = af.Collection(galaxies=af.Collection(**galaxies))
    keys = posterior_keys(list(model.all_names))
    truths = {key: truth_by_id[prior.id] for key, prior in zip(keys, model.priors_ordered_by_id)}
    return model, truths


def truth_vector(model, truths: dict) -> list[float]:
    """The free-parameter vector of the truth (reference) instance, in ``model``'s prior order."""
    keys = posterior_keys(list(model.all_names))
    return [truths[key] for key in keys]


def analyses(leg, context) -> list:
    """One ``AnalysisPoint`` per family, built by ``AnalysisPoint.list_from`` so under JAX they
    share one trace of the lens model (the profiled cell's ``FAMILY_TRACING = "shared"``)."""
    return leg.al.AnalysisPoint.list_from(
        dataset_list=context.dataset_list,
        solver=context.solver,
        fit_positions_cls=context.fit_positions_cls,
        use_jax=leg.use_jax,
        cosmology=context.cosmology,
    )


def build_modeling(leg, context, results):
    """``modeling.py``'s one search: one ``AnalysisPoint`` per source, each an
    ``AnalysisFactor`` of the shared model, summed by a ``FactorGraphModel``."""
    af, al = leg.af, leg.al
    model, _ = cluster_model(af, al, context)
    factors = [
        af.AnalysisFactor(prior_model=model, analysis=analysis)
        for analysis in analyses(leg, context)
    ]
    factor_graph = af.FactorGraphModel(*factors, use_jax=leg.use_jax)
    return factor_graph.global_prior_model, factor_graph, leg.nautilus(MODELING)


#: Nautilus at ``autolens_workspace/scripts/cluster/modeling.py``'s settings.
MODELING = Stage(STAGE_KEY, SEARCH_NAME, 100, 50, build_modeling)


def solver_record(solver, settings: dict) -> dict:
    """The row's ``point_solver`` block: the certified solver's own settings (profiling
    ``point_solvers.record`` for ``certified``) and the grid its field box came from."""
    return {
        "kind": "certified",
        "class": "CertifiedPointSolver",
        "settings": {
            "field_box": {
                "y_min": float(solver.y_min),
                "y_max": float(solver.y_max),
                "x_min": float(solver.x_min),
                "x_max": float(solver.x_max),
            },
            "field_box_source": "CertifiedPointSolver.for_grid on the standard cell's grid",
            "grid_shape_native": list(settings["shape_native"]),
            "grid_pixel_scales": settings["pixel_scales"],
            "scale": solver.scale,
            "start_scale": solver.start_scale,
            "stop_scale": solver.stop_scale,
            "magnification_threshold": solver.magnification_threshold,
            "slot_rule": solver.slot_rule,
            "repair": solver.repair,
            "defaults": "library defaults except the field box and magnification_threshold",
        },
    }


def _model_fields(fit_positions_cls: str, uses_solver: bool):
    def model_fields(leg, context) -> dict:
        record = solver_record(context.solver, context.solver_settings)
        record["used_by_fit"] = uses_solver
        if not uses_solver:
            record["note"] = (
                "carried by the analyses as the workspace's are; the fit solves nothing"
            )
        return {
            "fit_positions_cls": fit_positions_cls,
            "point_solver": record,
            "point_datasets": len(context.dataset_list),
            "point_images": sum(len(d.positions) for d in context.dataset_list),
            "scaling_members": len(context.members),
            "gallery_revision": context.gallery_revision,
            "truth_kind": TRUTH_KIND[context.instrument],
            "family_tracing": "shared (AnalysisPoint.list_from)",
        }

    return model_fields


def _family(variant: str, fit_positions_cls: str, uses_solver: bool) -> Family:
    return Family(
        dataset_type="cluster",
        likelihood_variant=variant,
        stages=(MODELING,),
        load=_load(fit_positions_cls),
        pipeline="modeling",
        inversions=("na",),
        model_fields=_model_fields(fit_positions_cls, uses_solver),
        title="Cluster modeling run",
    )


SOURCE_PLANE = _family("source_plane", "FitPositionsSourceSolved", False)
IMAGE_PLANE = _family("image_plane", "FitPositionsImagePairRepeatSolved", True)
