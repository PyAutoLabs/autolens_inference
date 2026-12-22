"""The joint multi_dataset family: the Euclid four-exposure SLaM chain of
``multi_dataset/delaunay_joint``.

Joint-inversion 4c (autolens_inference#91). The profiled cell
(``autolens_profiling/scripts/misc/likelihood_breakdown/multi_dataset_joint_standard.py``, design
D12) is one ``al.AnalysisImagingJoint`` of four Euclid exposures of one lens
(``simulators/multi_dataset_joint.py``: the euclid imaging dataset, then three with a sub-pixel
dither, a roll, a PSF and noise of their own). Their lens light and one Delaunay source are solved
together, where ``multi_dataset/delaunay`` (``_multi_dataset.py``) solves for a source per dataset.

The chain is ``_multi_dataset.py``'s: ``source_lp[1]`` -> ``source_pix[1]`` -> ``source_pix[2]`` ->
``light[1]`` -> ``mass_total[1]``, at the same ``n_live`` / ``n_batch`` and with the same profiled
mesh (``al.mesh.Delaunay``, 1250 Hilbert vertices + 30 zeroed edge points, a free ``AdaptSplit``).
The four mesh stages evaluate the profiled likelihood; ``source_lp[1]`` (an MGE source) declares
``null``. What differs:

- Every stage fits one model, copied per exposure so every prior is shared (:func:`joint_model`),
  including the regularization.
- Each exposure's ``DatasetModel`` is fixed at the transform it was simulated with, as in the
  profiled cell. ``_multi_dataset.py`` frees the second dataset's offset.
- A stage's result is one ``ResultImagingJoint``. The next stage reads its reference exposure
  through :class:`ReferenceResult`, whose adapt images give the mesh and the regularization weights
  of every exposure.

As in ``_multi_dataset.py``, all four mesh stages have a positions likelihood, the pixelization
over-sampling is the dataset's uniform default (the profiled cell's is adaptive), and
``mass_total[1]`` is fitted once per lens-light mode (``Family.light_fixed``).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
for _path in (str(_ROOT), str(_ROOT / "scripts" / "misc")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from _inference_cli import MESH_PIXELS_STANDARD, auto_simulate_if_missing  # noqa: E402
from slam._core import Family, Stage, truth_dict  # noqa: E402
from slam._group import lens_light_galaxies  # noqa: E402
from slam._multi_dataset import MASK_RADIUS, MESH, REDSHIFT_LENS, REDSHIFT_SOURCE  # noqa: E402
from slam._runner import (  # noqa: E402
    OVER_SAMPLE_RADIAL_LIST,
    OVER_SAMPLE_SUB_SIZE_LIST,
    POSITIONS_MINIMUM_THRESHOLD,
    TEST_MODE_POSITIONS_THRESHOLD,
    _adapt_images,
    _apply_inversion,
    mesh_fields,
    mesh_models,
)

INSTRUMENT = "euclid"


@dataclass
class JointContext:
    """The masked exposures, their fixed transforms, the fallback positions, truth and mesh."""

    datasets: list
    dataset_models: list
    positions: object
    truths: dict
    settings: object
    meshes: object
    cli: object
    stages: dict = field(default_factory=dict)


class ReferenceResult:
    """The reference exposure of a ``ResultImagingJoint``, as the result of a fit to one dataset.

    The chaining, adapt-image and fixed-light helpers read a result whose model and instance hold
    the galaxies directly; a joint result holds them per exposure, under ``datasets``. Every
    exposure shares the lens and source, so the reference's are the chain's.
    """

    def __init__(self, result):
        index = result.analysis.reference_index
        self.joint = result
        self.instance = list(result.instance.datasets)[index]
        self.model = list(result.model.datasets)[index]
        dataset = result.analysis.dataset_list[index]
        self.mask = dataset.mask
        # The adapt images take their row order and sky frame from the fitted dataset.
        self.analysis = SimpleNamespace(dataset=dataset)

    @cached_property
    def max_log_likelihood_fit(self):
        """The reference exposure's fit, with the joint solution."""
        return self.joint.max_log_likelihood_fit.reference_fit

    @property
    def path_galaxy_tuples(self) -> list:
        galaxies = self.instance.galaxies
        return [(f"('galaxies', '{n}')", getattr(galaxies, n)) for n in ("lens", "source")]

    @property
    def subtracted_signal_to_noise_map_galaxy_dict(self) -> dict:
        images = self.max_log_likelihood_fit.subtracted_signal_to_noise_maps_of_galaxies_dict
        return {path: images[galaxy] for path, galaxy in self.path_galaxy_tuples}


def load(leg, stages: tuple = ()):
    """The four exposures: masked at 3.5", light-profile over-sampled about the lens (4 / 2 / 2 at
    0.3" / 0.6"), each with this run's inversion path."""
    al, cli = leg.al, leg.cli
    from simulators.multi_dataset_joint import EXPOSURES, dataset_model

    from instruments.imaging import INSTRUMENTS

    if leg.instrument != INSTRUMENT:
        print(
            f"ERROR: multi_dataset/delaunay_joint is profiled at {INSTRUMENT} only; got "
            f"--instrument {leg.instrument}",
            file=sys.stderr,
        )
        return 2
    if cli.mesh != MESH or cli.mesh_pixels != MESH_PIXELS_STANDARD[MESH]:
        print(
            f"ERROR: this leaf runs the profiled cell's mesh, --mesh {MESH} at --mesh-pixels "
            f"{MESH_PIXELS_STANDARD[MESH]}; got --mesh {cli.mesh} --mesh-pixels {cli.mesh_pixels}",
            file=sys.stderr,
        )
        return 2

    reference_path = leg.root / "dataset" / "imaging" / INSTRUMENT
    joint_path = leg.root / "dataset" / "multi_dataset_joint" / INSTRUMENT
    for path in (reference_path, joint_path):
        auto_simulate_if_missing(
            path, dataset_type=path.parent.name, instrument=INSTRUMENT, workspace_root=leg.root
        )

    datasets = []
    for index in range(len(EXPOSURES)):
        folder, suffix = (joint_path, f"_{index}") if index else (reference_path, "")
        dataset = al.Imaging.from_fits(
            data_path=folder / f"data{suffix}.fits",
            noise_map_path=folder / f"noise_map{suffix}.fits",
            psf_path=folder / f"psf{suffix}.fits",
            pixel_scales=INSTRUMENTS[INSTRUMENT]["pixel_scale"],
        )
        dataset = dataset.apply_mask(
            mask=al.Mask2D.circular(
                shape_native=dataset.shape_native,
                pixel_scales=dataset.pixel_scales,
                radius=MASK_RADIUS,
            )
        )
        dataset = dataset.apply_over_sampling(
            over_sample_size_lp=al.util.over_sample.over_sample_size_via_radial_bins_from(
                grid=dataset.grid,
                sub_size_list=OVER_SAMPLE_SUB_SIZE_LIST,
                radial_list=OVER_SAMPLE_RADIAL_LIST,
                centre_list=[(0.0, 0.0)],
            )
        )
        datasets.append(_apply_inversion(dataset, cli.backend, cli.inversion))

    return JointContext(
        datasets=datasets,
        dataset_models=[dataset_model(index) for index in range(len(EXPOSURES))],
        positions=al.Grid2DIrregular(
            al.from_json(file_path=str(reference_path / "positions.json"))
        ),
        truths=truth_dict(al.from_json(file_path=str(reference_path / "tracer.json"))),
        settings=al.Settings(
            use_mixed_precision=cli.use_mixed_precision,
            nnls_warm_start_memo=cli.memo == "on",
        ),
        meshes=mesh_models(leg.af, al, cli),
        cli=cli,
        stages={stage.key: stage for stage in stages},
    )


def model_fields(leg, context) -> dict:
    from simulators.multi_dataset_joint import EXPOSURES

    return {
        **mesh_fields(context.cli, context.meshes),
        "n_datasets": len(EXPOSURES),
        "exposures": [
            {k: list(v) if isinstance(v, tuple) else v for k, v in exposure.items()}
            for exposure in EXPOSURES
        ],
    }


# ---------------------------------------------------------------------------
# Stage helpers
# ---------------------------------------------------------------------------


def joint_model(af, context, *, galaxies, fields):
    """One copy of the model per exposure: the priors are the same objects in every copy, and only
    the fixed ``DatasetModel`` differs."""
    return af.Collection(
        datasets=af.Collection(
            *[
                af.Collection(galaxies=galaxies.copy(), fields=fields, dataset_model=dataset_model)
                for dataset_model in context.dataset_models
            ]
        )
    )


def built(leg, context, key, model, *, results=None, adapt_from=None, positions_from=None):
    """``(model, AnalysisImagingJoint, search)`` of stage ``key``: the adapt images of
    ``adapt_from``'s reference exposure, and a positions likelihood solved from
    ``positions_from``'s result."""
    al = leg.al
    kwargs = {}
    if adapt_from is not None:
        adapt_images = _adapt_images(
            al,
            ReferenceResult(results[adapt_from]),
            meshes=context.meshes,
            dataset=context.datasets[0],
            mask_radius=MASK_RADIUS,
        )
        kwargs["adapt_images_list"] = [adapt_images] + [None] * (len(context.datasets) - 1)
    if positions_from is not None:
        if leg.test_mode:
            print(
                "  NOTE: PYAUTO_TEST_MODE — positions likelihood on the simulator's positions.json "
                f"at threshold {TEST_MODE_POSITIONS_THRESHOLD}, not solved from a near-random result."
            )
            positions = al.PositionsLH(
                positions=context.positions, threshold=TEST_MODE_POSITIONS_THRESHOLD
            )
        else:
            positions = results[positions_from].positions_likelihood_from(
                factor=3.0, minimum_threshold=POSITIONS_MINIMUM_THRESHOLD
            )
        kwargs["positions_likelihood_list"] = [positions]
    analysis = al.AnalysisImagingJoint(
        dataset_list=context.datasets,
        settings=context.settings,
        use_jax=leg.use_jax,
        **kwargs,
    )
    return model, analysis, leg.nautilus(context.stages[key])


def lens_bulge(al, context):
    """The MGE 20 x 2 lens light of ``source_lp[1]`` and ``light[1]``."""
    return al.model_util.mge_model_from(
        mask_radius=MASK_RADIUS,
        total_gaussians=20,
        gaussian_per_basis=2,
        centre_prior_is_uniform=True,
        sigma_min=context.datasets[0].pixel_scales[0] / 10.0,
    )


# ---------------------------------------------------------------------------
# The chain
# ---------------------------------------------------------------------------


def build_source_lp(leg, context, results):
    """MGE lens light, ``Isothermal`` at the fixed centre (0, 0), shear, MGE source."""
    af, al = leg.af, leg.al
    mass = af.Model(al.mp.Isothermal)
    mass.centre = (0.0, 0.0)
    model = joint_model(
        af,
        context,
        galaxies=af.Collection(
            lens=af.Model(
                al.Galaxy,
                redshift=REDSHIFT_LENS,
                bulge=lens_bulge(al, context),
                disk=None,
                mass=mass,
            ),
            source=af.Model(
                al.Galaxy,
                redshift=REDSHIFT_SOURCE,
                bulge=al.model_util.mge_model_from(
                    mask_radius=MASK_RADIUS, total_gaussians=20, centre_prior_is_uniform=False
                ),
            ),
        ),
        fields=af.Model(al.MassField, redshift=REDSHIFT_LENS, shear=af.Model(al.mp.ExternalShear)),
    )
    return built(leg, context, "source_lp", model)


def build_source_pix_1(leg, context, results):
    """The one pixelized source on the ``source_lp[1]`` light; the mass chained with its centre
    freed."""
    af, al = leg.af, leg.al
    lp = ReferenceResult(results["source_lp"])
    lens = lp.instance.galaxies.lens
    model = joint_model(
        af,
        context,
        galaxies=af.Collection(
            lens=af.Model(
                al.Galaxy,
                redshift=lens.redshift,
                bulge=lens.bulge,
                disk=lens.disk,
                mass=al.util.chaining.mass_from(
                    mass=lp.model.galaxies.lens.mass,
                    mass_result=lp.model.galaxies.lens.mass,
                    unfix_mass_centre=True,
                ),
            ),
            source=af.Model(
                al.Galaxy,
                redshift=lp.instance.galaxies.source.redshift,
                pixelization=af.Model(
                    al.Pixelization,
                    mesh=context.meshes.mesh_init,
                    regularization=context.meshes.regularization,
                ),
            ),
        ),
        fields=lp.model.fields,
    )
    return built(
        leg,
        context,
        "source_pix_1",
        model,
        results=results,
        adapt_from="source_lp",
        positions_from="source_lp",
    )


def build_source_pix_2(leg, context, results):
    """The final pixelized source on ``source_pix[1]``'s adapt images, the lens fixed."""
    af, al = leg.af, leg.al
    lp, pix1 = ReferenceResult(results["source_lp"]), ReferenceResult(results["source_pix_1"])
    lens = lp.instance.galaxies.lens
    model = joint_model(
        af,
        context,
        galaxies=af.Collection(
            lens=af.Model(
                al.Galaxy,
                redshift=lens.redshift,
                bulge=lens.bulge,
                disk=lens.disk,
                mass=pix1.instance.galaxies.lens.mass,
            ),
            source=af.Model(
                al.Galaxy,
                redshift=lp.instance.galaxies.source.redshift,
                pixelization=af.Model(
                    al.Pixelization,
                    mesh=context.meshes.mesh,
                    regularization=context.meshes.regularization,
                ),
            ),
        ),
        fields=pix1.instance.fields,
    )
    return built(
        leg,
        context,
        "source_pix_2",
        model,
        results=results,
        adapt_from="source_pix_1",
        positions_from="source_pix_1",
    )


def build_light(leg, context, results):
    """A fresh MGE lens light; mass and source fixed."""
    af, al = leg.af, leg.al
    pix1, pix2 = ReferenceResult(results["source_pix_1"]), ReferenceResult(results["source_pix_2"])
    model = joint_model(
        af,
        context,
        galaxies=af.Collection(
            lens=af.Model(
                al.Galaxy,
                redshift=pix1.instance.galaxies.lens.redshift,
                bulge=lens_bulge(al, context),
                disk=None,
                mass=pix1.instance.galaxies.lens.mass,
            ),
            source=al.util.chaining.source_custom_model_from(result=pix2, source_is_model=False),
        ),
        fields=pix1.instance.fields,
    )
    return built(
        leg,
        context,
        "light",
        model,
        results=results,
        adapt_from="source_pix_1",
        positions_from="source_pix_2",
    )


def build_mass_total(leg, context, results):
    """A ``PowerLaw`` chained from ``source_pix[1]``, the light fixed from ``light[1]``, the source
    from ``source_pix[2]``."""
    af, al = leg.af, leg.al
    pix1, pix2 = ReferenceResult(results["source_pix_1"]), ReferenceResult(results["source_pix_2"])
    ((lens,), _) = lens_light_galaxies(leg, ReferenceResult(results["light"]), ["lens"])
    model = joint_model(
        af,
        context,
        galaxies=af.Collection(
            lens=af.Model(
                al.Galaxy,
                redshift=pix1.instance.galaxies.lens.redshift,
                bulge=lens.bulge,
                disk=lens.disk,
                mass=al.util.chaining.mass_from(
                    mass=af.Model(al.mp.PowerLaw),
                    mass_result=pix1.model.galaxies.lens.mass,
                    unfix_mass_centre=True,
                ),
            ),
            source=al.util.chaining.source_from(result=pix2),
        ),
        fields=pix1.model.fields,
    )
    return built(
        leg,
        context,
        "mass_total",
        model,
        results=results,
        adapt_from="source_pix_1",
        positions_from="source_pix_2",
    )


#: ``(n_live, n_batch)`` per stage, as ``_multi_dataset.STAGES``.
STAGES = (
    Stage("source_lp", "source_lp[1]", 200, 50, build_source_lp, evaluates_likelihood=False),
    Stage("source_pix_1", "source_pix[1]", 150, 20, build_source_pix_1, inversion_applies=True),
    Stage("source_pix_2", "source_pix[2]", 75, 20, build_source_pix_2, inversion_applies=True),
    Stage("light", "light[1]", 250, 20, build_light, inversion_applies=True),
    Stage("mass_total", "mass_total[1]", 150, 20, build_mass_total, inversion_applies=True),
)

FAMILY_DELAUNAY_JOINT = Family(
    dataset_type="multi_dataset",
    likelihood_variant="delaunay_joint",
    stages=STAGES,
    load=lambda leg: load(leg, STAGES),
    model_fields=model_fields,
    title="Multi-dataset joint-inversion SLaM run",
    light_fixed=True,
)
