"""Joint-inversion 4c (autolens_inference#91): the ``multi_dataset/delaunay_joint`` chain.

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
from simulators import multi_dataset_joint as simulator  # noqa: E402
from slam import _core, _multi_dataset  # noqa: E402
from slam import _multi_dataset_joint as joint  # noqa: E402

from _inference_cli import MESH_PIXELS_STANDARD  # noqa: E402

FAMILY = joint.FAMILY_DELAUNAY_JOINT


def test_the_family_runs_the_factor_graph_chain_under_its_own_likelihood():
    assert FAMILY.likelihood == {"dataset_type": "multi_dataset", "variant": "delaunay_joint"}
    assert FAMILY.light_fixed and FAMILY.inversions == ("dense", "sparse")

    def settings(family):
        return [
            (s.key, s.search_name, s.n_live, s.n_batch, s.inversion_applies, s.evaluates_likelihood)
            for s in family.stages
        ]

    assert settings(FAMILY) == settings(_multi_dataset.FAMILY_DELAUNAY)


def test_the_leaf_runs_the_family_at_the_profiled_mesh(monkeypatch):
    seen = {}

    def fake(family, default_instrument, default_mesh, default_mesh_pixels):
        seen.update(run=(family, default_instrument, default_mesh, default_mesh_pixels))
        return 0

    monkeypatch.setattr(_core, "run_family", fake)
    leaf = ROOT / "scripts/multi_dataset/delaunay_joint/validation/euclid_slam.py"
    with pytest.raises(SystemExit) as exit_:
        runpy.run_path(str(leaf), run_name="__main__")
    assert exit_.value.code == 0
    assert seen["run"] == (FAMILY, "euclid", "delaunay", MESH_PIXELS_STANDARD["delaunay"])


@pytest.mark.parametrize(
    ("instrument", "mesh", "pixels"),
    [("hst", "delaunay", 1250), ("euclid", "rect", 35), ("euclid", "delaunay", 1500)],
)
def test_load_refuses_anything_but_the_profiled_cell(instrument, mesh, pixels):
    leg = SimpleNamespace(
        al=None, instrument=instrument, cli=SimpleNamespace(mesh=mesh, mesh_pixels=pixels)
    )
    assert joint.load(leg) == 2


def test_the_exposures_are_the_profiled_ones():
    """The numbers of autolens_profiling's simulators/multi_dataset_joint.py (design D12)."""
    assert [
        (e["grid_offset"], e["grid_rotation_angle"], e["psf_scale"]) for e in simulator.EXPOSURES
    ] == [
        ((0.0, 0.0), 0.0, 1.0),
        ((0.05, -0.025), 0.17, 1.1),
        ((-0.025, 0.05), 0.33, 0.9),
        ((0.025, 0.075), 0.5, 1.2),
    ]


class Collection:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


class Galaxies:
    """Galaxies whose copies know which band they were made for."""

    def __init__(self, index):
        self.index = index

    def copy(self):
        return Galaxies(self.index)


@pytest.mark.parametrize(
    ("band_list", "expected"), [(None, [0, 0, 0]), (["g", "r", "g"], [0, 1, 0])]
)
def test_a_joint_model_has_one_model_per_band_and_fixes_each_transform(band_list, expected):
    calls = []
    fields = object()
    context = SimpleNamespace(dataset_models=["a", "b", "c"], band_list=band_list)
    model = joint.joint_model(
        SimpleNamespace(Collection=Collection),
        context,
        galaxies_from=lambda index: calls.append(index) or Galaxies(index),
        fields=fields,
    )
    per_dataset = [m.kwargs for m in model.kwargs["datasets"].args]
    assert [m["dataset_model"] for m in per_dataset] == ["a", "b", "c"]
    assert [m["galaxies"].index for m in per_dataset] == expected
    assert calls == sorted(set(expected))
    assert len({id(m["galaxies"]) for m in per_dataset}) == 3
    assert all(m["fields"] is fields for m in per_dataset)
    assert not hasattr(model, "cross_regularization")


def _joint_result(reference_index):
    def instance(name):
        return SimpleNamespace(
            galaxies=SimpleNamespace(lens=f"lens {name}", source=f"source {name}")
        )

    def fit(name):
        return SimpleNamespace(
            subtracted_signal_to_noise_maps_of_galaxies_dict={
                f"lens {name}": f"lens S/N {name}",
                f"source {name}": f"source S/N {name}",
            }
        )

    return SimpleNamespace(
        analysis=SimpleNamespace(
            reference_index=reference_index,
            dataset_list=[SimpleNamespace(mask=f"mask {i}") for i in range(2)],
        ),
        instance=SimpleNamespace(datasets=[instance(0), instance(1)]),
        model=SimpleNamespace(datasets=["model 0", "model 1"]),
        max_log_likelihood_fit=SimpleNamespace(fit_list=[fit(0), fit(1)]),
    )


@pytest.mark.parametrize(("reference", "index"), [(0, None), (1, None), (0, 1), (1, 0)])
def test_a_result_reads_one_exposure_the_reference_by_default(reference, index):
    result = joint.ReferenceResult(_joint_result(reference), index)
    index = reference if index is None else index
    assert result.model == f"model {index}" and result.mask == f"mask {index}"
    assert result.analysis.dataset.mask == result.mask
    assert result.subtracted_signal_to_noise_map_galaxy_dict == {
        "('galaxies', 'lens')": f"lens S/N {index}",
        "('galaxies', 'source')": f"source S/N {index}",
    }


def test_the_setup_is_catalogued():
    row = {
        "likelihood": FAMILY.likelihood,
        "dataset": {"instrument": "euclid"},
        "pipeline": "slam",
    }
    assert inference_catalogue.setup_id(row) == "multi_dataset/delaunay_joint/euclid"
