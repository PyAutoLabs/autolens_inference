"""Joint-inversion 8c (autolens_inference#93): the ``multi_dataset/delaunay_joint_colour`` chain.

No test here imports autolens: the models are stand-ins which record how they are composed.
"""

from __future__ import annotations

import runpy
import sys
from types import SimpleNamespace

import pytest

from .test_inference_summary import ROOT

for _path in (
    str(ROOT),
    str(ROOT / "scripts" / "misc"),
    str(ROOT / "scripts" / "misc" / "tooling"),
):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import inference_catalogue  # noqa: E402
from simulators import multi_dataset_joint_colour as simulator  # noqa: E402
from slam import _core  # noqa: E402
from slam import _multi_dataset_joint as joint  # noqa: E402
from slam import _multi_dataset_joint_colour as colour  # noqa: E402

from _inference_cli import MESH_PIXELS_STANDARD  # noqa: E402
from instruments.imaging import INSTRUMENTS  # noqa: E402

FAMILY = colour.FAMILY_DELAUNAY_JOINT_COLOUR


def test_the_family_runs_the_joint_chain_under_its_own_likelihood():
    assert FAMILY.likelihood == {
        "dataset_type": "multi_dataset",
        "variant": "delaunay_joint_colour",
    }
    assert FAMILY.stages == joint.FAMILY_DELAUNAY_JOINT.stages and FAMILY.light_fixed


def test_the_leaf_runs_the_family_at_the_profiled_mesh(monkeypatch):
    seen = {}

    def fake(family, default_instrument, default_mesh, default_mesh_pixels):
        seen.update(run=(family, default_instrument, default_mesh, default_mesh_pixels))
        return 0

    monkeypatch.setattr(_core, "run_family", fake)
    leaf = ROOT / "scripts/multi_dataset/delaunay_joint_colour/validation/hst_f160w_slam.py"
    with pytest.raises(SystemExit) as exit_:
        runpy.run_path(str(leaf), run_name="__main__")
    assert exit_.value.code == 0
    assert seen["run"] == (FAMILY, "hst_f160w", "delaunay", MESH_PIXELS_STANDARD["delaunay"])


@pytest.mark.parametrize(
    ("instrument", "mesh", "pixels"),
    [("hst", "delaunay", 1250), ("hst_f160w", "rect", 35), ("hst_f160w", "delaunay", 1500)],
)
def test_load_refuses_anything_but_the_profiled_cell(instrument, mesh, pixels):
    leg = SimpleNamespace(instrument=instrument, cli=SimpleNamespace(mesh=mesh, mesh_pixels=pixels))
    assert colour.load(leg) == 2


def test_the_exposures_are_the_profiled_ones():
    """The numbers of autolens_profiling's simulators/multi_dataset_joint_colour.py."""
    assert [
        (e["band"], e["grid_offset"], e["grid_rotation_angle"], e["psf_scale"])
        for e in simulator.EXPOSURES
    ] == [
        ("F814W", (0.0, 0.0), 0.0, 1.0),
        ("F160W", (0.03, 0.05), 0.2, 1.0),
        ("F814W", (0.02, -0.03), 0.1, 1.1),
        ("F160W", (-0.04, 0.02), 0.3, 1.1),
    ]
    assert (
        simulator.LENS_INTENSITY_RATIO,
        simulator.SOURCE_INTENSITY_RATIO,
        simulator.SOURCE_RADIUS_RATIO,
    ) == (2.5, 2.0, 0.8)
    f160w = INSTRUMENTS[simulator.BAND_INSTRUMENTS["F160W"]]
    assert (f160w["pixel_scale"], f160w["psf_sigma"], f160w["seed"]) == (0.13, 0.08, 11)


def test_the_colour_regularization_has_a_flux_scale_per_other_band():
    af = SimpleNamespace(
        LogUniformPrior=lambda lower_limit, upper_limit: (lower_limit, upper_limit),
        Model=lambda cls, **kwargs: (cls, kwargs),
    )
    al = SimpleNamespace(reg=SimpleNamespace(ColourDifference="ColourDifference"))

    def model(band_list):
        return joint.colour_model(af, al, SimpleNamespace(band_list=band_list))

    assert model(None) is None
    assert model(["g", "r", "g", "i"]) == (
        "ColourDifference",
        {"flux_scale_list": [1.0, (0.01, 100.0), (0.01, 100.0)]},
    )


def test_every_band_has_adapt_images_and_only_the_reference_a_mesh(monkeypatch):
    monkeypatch.setattr(
        joint,
        "_adapt_images",
        lambda al, result, *, meshes, dataset, mask_radius: (result, meshes.image_mesh, dataset),
    )
    monkeypatch.setattr(joint, "ReferenceResult", lambda result, index: f"{result} {index}")

    class Meshes(SimpleNamespace):
        def _replace(self, **kwargs):
            return SimpleNamespace(**kwargs)

    context = SimpleNamespace(
        band_list=["g", "r", "g"], datasets=["d0", "d1", "d2"], meshes=Meshes(image_mesh="hilbert")
    )
    assert joint.adapt_images_list(None, context, "result") == [
        ("result 0", "hilbert", "d0"),
        ("result 1", None, "d1"),
        None,
    ]


def test_the_setup_is_catalogued():
    row = {
        "likelihood": FAMILY.likelihood,
        "dataset": {"instrument": "hst_f160w"},
        "pipeline": "slam",
    }
    assert inference_catalogue.setup_id(row) == "multi_dataset/delaunay_joint_colour/hst_f160w"
