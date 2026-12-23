"""The multi-wavelength joint family: the HST F814W + F160W SLaM chain of
``multi_dataset/delaunay_joint_colour``.

Joint-inversion 8c (autolens_inference#93). The profiled cell
(``autolens_profiling/scripts/misc/likelihood_breakdown/multi_dataset_joint_colour_standard.py``,
design D12) is one ``al.AnalysisImagingJoint`` of one lens in two bands
(``simulators/multi_dataset_joint_colour.py``). Each band has its own light and its own source on
one Delaunay mesh, and an ``al.reg.ColourDifference`` draws the sources towards the same colour.

The stages are ``_multi_dataset_joint.py``'s, with a band per dataset:

- The mass, shear and MGE shapes are shared by the bands. Each band has its own intensities and its
  own ``AdaptSplit``, whose weights come from that band's adapt image.
- The colour regularization's coefficient and F160W's flux scale are free in ``source_pix[1]`` and
  ``source_pix[2]``, and fixed at ``source_pix[2]``'s in ``light[1]`` and ``mass_total[1]``, as in
  ``autolens_workspace/scripts/multi_dataset/features/slam/joint.py``.
- F160W's ``DatasetModel`` is fixed at the transform it was simulated with, as in the profiled cell.

``source_lp[1]`` has MGE sources and no colour regularization, so it declares ``null``.

The bands are solved as one system, so a call costs several times that of independent bands. Read
the cell's profiled run time before choosing a backend.
"""

from __future__ import annotations

import sys

from _inference_cli import MESH_PIXELS_STANDARD, auto_simulate_if_missing
from slam._core import Family
from slam._multi_dataset import MESH
from slam._multi_dataset_joint import STAGES, context_from, load_exposure
from slam._runner import mesh_fields

INSTRUMENT = "hst_f160w"
#: One exposure per band, the profiled cell of record.
N_DATASETS = 2


def load(leg, stages: tuple = ()):
    from simulators.multi_dataset_joint import transform_from
    from simulators.multi_dataset_joint_colour import BAND_INSTRUMENTS, EXPOSURES, exposure_file

    from instruments.imaging import INSTRUMENTS

    cli = leg.cli
    if leg.instrument != INSTRUMENT:
        print(
            f"ERROR: multi_dataset/delaunay_joint_colour is profiled at {INSTRUMENT} only; got "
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

    exposures = EXPOSURES[:N_DATASETS]
    reference_instrument = BAND_INSTRUMENTS[exposures[0]["band"]]
    reference_path = leg.root / "dataset" / "imaging" / reference_instrument
    joint_path = leg.root / "dataset" / "multi_dataset_joint_colour" / INSTRUMENT
    for path in (reference_path, joint_path):
        auto_simulate_if_missing(
            path, dataset_type=path.parent.name, instrument=path.name, workspace_root=leg.root
        )

    datasets = []
    for index in range(N_DATASETS):
        band, suffix = exposure_file(index)
        folder = joint_path / band if index else reference_path
        pixel_scale = INSTRUMENTS[BAND_INSTRUMENTS[band]]["pixel_scale"]
        datasets.append(load_exposure(leg, folder, pixel_scale, suffix))

    return context_from(
        leg,
        stages,
        datasets=datasets,
        dataset_models=[transform_from(exposure) for exposure in exposures],
        reference_path=reference_path,
        band_list=[exposure["band"] for exposure in exposures],
    )


def model_fields(leg, context) -> dict:
    from simulators.multi_dataset_joint_colour import EXPOSURES

    return {
        **mesh_fields(context.cli, context.meshes),
        "n_datasets": N_DATASETS,
        "band_list": context.band_list,
        "colour_regularization": "ColourDifference",
        "exposures": [
            {k: list(v) if isinstance(v, tuple) else v for k, v in exposure.items()}
            for exposure in EXPOSURES[:N_DATASETS]
        ],
    }


FAMILY_DELAUNAY_JOINT_COLOUR = Family(
    dataset_type="multi_dataset",
    likelihood_variant="delaunay_joint_colour",
    stages=STAGES,
    load=lambda leg: load(leg, STAGES),
    model_fields=model_fields,
    title="Multi-wavelength joint-inversion SLaM run",
    light_fixed=True,
)
