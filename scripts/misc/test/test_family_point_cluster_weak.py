"""Likelihood-lifecycle 4c-3 (autolens_inference#54): the point-source, cluster and weak
single-search families — each is one ``modeling[1]`` stage that declares its likelihood, its
leaf refuses every setup profiling did not measure, its row resolves to the likelihood's
Optimal profiling record, and validation_p4 emits its two Optimal legs (seeds 0 and 1) as
submits that pass the wall gate.

Nothing here fits: the modelling stack is imported only by the cluster-model test, which
builds a model and no analysis.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from .test_inference_summary import ROOT, put, summary
from .test_walltime_validation import _walltime

_MISC = str(ROOT / "scripts" / "misc")
for _path in (str(ROOT), _MISC, str(ROOT / "scripts" / "misc" / "tooling")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from campaigns import validation_p4 as p4  # noqa: E402
from slam import _cluster, _core, _point, _weak  # noqa: E402
from wall import check_submits  # noqa: E402

from _inference_cli import config_name_for, split_config_name  # noqa: E402

PULSE = json.loads((ROOT / summary.PULSE_REFERENCE).read_text())["records"]

#: family -> (leaf, the Optimal setups of autolens_profiling/catalogue/runtime_estimates.yaml
#: with their record ids, the workspace's n_live / n_batch).
FAMILIES = {
    _point.SOURCE_PLANE: (
        "point_source_source/source_plane",
        {
            "jax_cpu_na_fp64": "lifecycle/61082dc032d7280b3bd1",
            "jax_gpu_na_fp64": "lifecycle/fcb319f0f24b8cc9fd37",
        },
        (100, 50),
    ),
    _point.IMAGE_PLANE: (
        "point_source_image/image_plane",
        {
            "jax_cpu_na_fp64": "lifecycle/6cbf08c848ae6cdb820f",
            "jax_gpu_na_fp64": "lifecycle/6282556b81be530f7bce",
        },
        (100, 50),
    ),
    _cluster.SOURCE_PLANE: (
        "cluster/source_plane",
        {
            "jax_cpu_na_fp64": "lifecycle/004001caf29a727421e0",
            "jax_gpu_na_fp64": "lifecycle/02df871c3e8378b505ca",
        },
        (100, 50),
    ),
    _cluster.IMAGE_PLANE: (
        "cluster/image_plane",
        {
            "jax_cpu_na_fp64": "lifecycle/86d6277f36e3c8ec1d2f",
            "jax_gpu_na_fp64": "lifecycle/d92190013ae10eaa21f6",
        },
        (100, 50),
    ),
    _weak.ISOTHERMAL: (
        "weak/isothermal",
        {
            "jax_cpu_dense_fp64": "lifecycle/03601d3a29aca4f5c389",
            "jax_gpu_dense_fp64": "lifecycle/fbd315b1a0e03f308c76",
        },
        (100, 100),
    ),
}
IDS = [f"{f.dataset_type}/{f.likelihood_variant}" for f in FAMILIES]
# 4c-3's own searches.
LEGS = [leg for leg in p4.planned_legs() if leg.key in p4._4C3_SEARCHES]
RENDERED = p4.submits()


def _host(setup_id: str) -> str:
    return "hpc_a100" if "_gpu_" in setup_id else "hpc_ral"


# ---------------------------------------------------------------------------
# The families
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", FAMILIES, ids=IDS)
def test_a_family_is_one_modeling_search_of_its_likelihood(family):
    leaf, setups, (n_live, n_batch) = FAMILIES[family]
    assert f"{family.dataset_type}/{family.likelihood_variant}" == leaf
    (stage,) = family.stages
    assert (stage.key, stage.search_name) == ("modeling", "modeling[1]")
    assert stage.evaluates_likelihood and not stage.inversion_applies
    assert (stage.n_live, stage.n_batch) == (n_live, n_batch)
    assert family.inversions == tuple({s.split("_")[2] for s in setups})
    assert family.variant_of(None) == f"modeling_{family.likelihood_variant}"
    assert (ROOT / "scripts" / leaf / "validation" / "modeling.py").is_file()


@pytest.mark.parametrize("family", FAMILIES, ids=IDS)
def test_the_leaf_refuses_an_inversion_its_likelihood_has_not(monkeypatch, family):
    wrong = "dense" if family.inversions == ("na",) else "na"
    monkeypatch.setattr(_core, "set_backend_env", lambda *a: pytest.fail("env before refusal"))
    monkeypatch.setattr(
        sys,
        "argv",
        ["leaf", "--inversion", wrong, "--config-name", f"local_jax_cpu_{wrong}_fp64"],
    )
    assert _core.run_family(family, default_instrument="simple") == 2


@pytest.mark.parametrize("family", FAMILIES, ids=IDS)
def test_the_loader_refuses_every_setup_profiling_did_not_measure(family):
    _, setups, _ = FAMILIES[family]
    inversion = family.inversions[0]
    for setup_id in setups:
        leg = type("Leg", (), {"config_name": config_name_for(_host(setup_id), setup_id)})
        assert _point.refuse_unprofiled_setup(leg, tuple(setups)) is None
    for setup_id in (f"numba_cpu_{inversion}_fp64", f"jax_cpu_{inversion}_mp"):
        leg = type("Leg", (), {"config_name": f"hpc_ral_{setup_id}"})
        # The loader refuses before it touches the dataset or the modelling stack.
        assert family.load(leg) == 2


@pytest.mark.parametrize("family", FAMILIES, ids=IDS)
def test_a_family_row_pairs_with_its_optimal_profiling_record(tmp_path, family):
    """The row shape the leaf writes (a PYAUTO_TEST_MODE witness of each leaf did the same on
    a scratch copy) resolves to the family's likelihood and setup id and pairs its one stage
    with the Optimal runtime record of runtime_estimates.yaml."""
    _, setups, _ = FAMILIES[family]
    for setup_id, record_id in setups.items():
        config_name = config_name_for(_host(setup_id), setup_id)
        variant = family.variant_of(None)
        row = {
            "schema_version": _core.SCHEMA_VERSION,
            "target": family.target("simple", variant, 0),
            "variant": variant,
            "likelihood": family.likelihood,
            "model_variant": family.model_variant,
            "transformer": None,
            "config_name": config_name,
            "instrument": "simple",
            "dataset_class": family.data_class,
            "seed": 0,
            "sampler": "nautilus",
            "cores": 8,
            "status": "complete",
            "stages": [
                {
                    "name": "modeling[1]",
                    "completed": True,
                    "wall_s": 60.0,
                    "likelihood_evals": 5000,
                    "inversion_applies": False,
                    "likelihood_evaluated": family.likelihood,
                }
            ],
        }
        json_path, _ = _core.validation_row_paths(
            tmp_path,
            family.dataset_type,
            family.likelihood_variant,
            "simple",
            family.model_variant,
            config_name,
            0,
        )
        assert split_config_name(config_name)[0] == setup_id
        put(tmp_path, row, json_path.relative_to(tmp_path / "results").as_posix())
        (record,) = [r for r in _walltime(tmp_path, PULSE)["records"] if r["setup_id"] == setup_id]
        assert record["likelihood"] == family.likelihood
        assert record["stage"] == "modeling[1]"
        assert record["profiling_record_id"] == record_id, record["profiling_unmatched_reason"]


def _cluster_dataset(tmp_path, instrument):
    """``dataset/cluster/<instrument>`` as the simulator writes it: the pinned fixture files plus
    the main-lens and host centres (Simple: the gallery tracer's; Pandora: ``mass.csv``'s)."""
    import shutil

    import autolens as al
    from simulators import pandora_cluster, simple_cluster

    fixture = simple_cluster if instrument == "simple" else pandora_cluster
    path = tmp_path / instrument
    path.mkdir()
    for filename in fixture.INPUTS:
        shutil.copyfile(fixture.DIRECTORY / filename, path / filename)
    if instrument == "simple":
        lens_plane = al.from_json(file_path=path / "tracer.json").planes[0]
        main, host = [g.mass.centre for g in lens_plane[:2]], lens_plane[-1].dark.centre
    else:
        *pair, halo = pandora_cluster.main_galaxies(path)
        main, host = [g.mass.centre for g in pair], halo.dark.centre
    al.output_to_json(obj=al.Grid2DIrregular(main), file_path=path / "main_lens_centres.json")
    al.output_to_json(obj=al.Grid2DIrregular([host]), file_path=path / "host_halo_centre.json")
    return path


@pytest.mark.parametrize("instrument", _cluster.INSTRUMENTS)
def test_the_cluster_model_is_the_profiled_one_and_every_parameter_has_a_truth(
    tmp_path, instrument
):
    """The profiled cell's 11-parameter model (autolens_inference#84; the 13-parameter
    ``dPIEMassB0Sph`` model is retired) under the search's priors: every free parameter has a
    truth (reference value for Pandora) inside its prior, and the truth instance is the fixture
    lens, member for member."""
    import autofit as af
    import autolens as al

    context = _cluster.cluster_cell(al, instrument, _cluster_dataset(tmp_path, instrument))
    model, truths = _cluster.cluster_model(af, al, context)
    # 2 main galaxies x (centre, r_cut, sigma) + one member sigma_ref + the host centre.
    assert model.prior_count == 11
    assert len(truths) == 11
    expected_members = 10 if instrument == "simple" else 188
    assert len(context.members) == expected_members
    assert len(context.dataset_list) == (2 if instrument == "simple" else 7)
    sigma_ref = 85.0 if instrument == "simple" else 150.0
    # The shared member normalisation (posterior key `sigma_ref`).
    assert truths["sigma_ref"] == sigma_ref
    if instrument == "simple":
        assert truths["galaxies.main_0.mass.sigma"] == 330.0
        assert truths["galaxies.main_1.mass.r_cut"] == 12.0
    else:
        assert truths["galaxies.main_0.mass.sigma"] == 290.0
        assert "reference model, not a truth" in _cluster.TRUTH_KIND[instrument]
    for prior, value in zip(
        model.priors_ordered_by_id, _cluster.truth_vector(model, truths), strict=True
    ):
        if isinstance(prior, af.UniformPrior):
            assert prior.lower_limit == value / _cluster.PRIOR_BOX[instrument]
            assert prior.upper_limit == value * _cluster.PRIOR_BOX[instrument]

    instance = model.instance_from_vector(vector=_cluster.truth_vector(model, truths))
    members = [g for name, g in instance.galaxies.items() if name.startswith("scaling_")]
    if instrument == "simple":
        reference = al.from_json(file_path=tmp_path / "simple" / "tracer.json").planes[0][2:-1]
        for got, want in zip(members, reference, strict=True):
            assert got.mass.sigma == pytest.approx(want.mass.sigma, rel=1e-12)
            assert got.mass.r_cut == want.mass.r_cut
            assert tuple(got.mass.centre) == tuple(want.mass.centre)
    else:
        # The gallery's member relation: sigma = 150 L^0.25 km/s, r_cut = 5 L^0.7 arcsec.
        table = al.galaxy_table_from_csv(file_path=tmp_path / "pandora" / "scaling_galaxies.csv")
        for got, lum in zip(members, table.luminosities, strict=True):
            assert got.mass.sigma == pytest.approx(150.0 * lum**0.25, rel=1e-12)
            assert got.mass.r_cut == pytest.approx(5.0 * lum**0.7, rel=1e-12)


def test_the_image_plane_solver_is_the_certified_one_on_the_profiled_field():
    """Profiling's ``build_solver(..., point_solver="certified")``: the field box is the standard
    grid's extent (Simple +-50", Pandora +-60")."""
    import autolens as al

    for instrument, half in (("simple", 50.0), ("pandora", 60.0)):
        solver = _cluster.build_solver(al, _cluster.SOLVERS[instrument])
        assert isinstance(solver, al.CertifiedPointSolver)
        assert (solver.y_min, solver.y_max) == (-half, half)
        assert (solver.x_min, solver.x_max) == (-half, half)
        assert solver.magnification_threshold == 0.1


def test_macs_j0416_is_refused_with_its_todo(capsys):
    leg = type("Leg", (), {"instrument": "macs_j0416", "config_name": "hpc_ral_jax_cpu_na_fp64"})
    assert _cluster.IMAGE_PLANE.load(leg) == 2
    assert "autolens_inference#84" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# validation_p4: the Optimal legs and their submits
# ---------------------------------------------------------------------------


def test_every_family_gets_its_two_optimal_legs_over_seeds_0_and_1():
    got = {(leg.key, leg.setup_id, leg.host_class, leg.seeds, leg.instrument) for leg in LEGS}
    expected = {
        (
            (family.dataset_type, family.likelihood_variant),
            setup_id,
            "hpc_a100" if "_gpu_" in setup_id else "hpc_ral_cpu",
            (0, 1),
            "simple",
        )
        for family, (_, setups, _) in FAMILIES.items()
        for setup_id in setups
    }
    assert got == expected
    assert all(leg.role in ("Optimal CPU", "Optimal GPU") for leg in LEGS)
    assert len({leg.name for leg in LEGS}) == len(LEGS)


def test_the_modelled_source_plane_evaluations_match_the_committed_search_rows():
    rows = sorted(
        (ROOT / "results/point_source_source/source_plane/simple/samplers/default/nautilus").rglob(
            "search.json"
        )
    )
    most = max(json.loads(p.read_text())["likelihood_evals"] for p in rows)
    # The wall model's count (fitted to the phase-4 validation rows) against the committed
    # sampler rows of the same model, sampler and n_live, which it never saw.
    leg = next(leg for leg in LEGS if leg.key == ("point_source_source", "source_plane"))
    (wall,) = p4.stage_walls(leg, p4.adopted_records(), p4.references())
    assert 0.5 <= most / wall.evals <= 2.0


@pytest.mark.parametrize("leg", LEGS, ids=lambda leg: leg.name)
def test_a_family_submit_runs_one_search_and_passes_the_wall_gate(leg):
    text = RENDERED[leg.path]
    assert check_submits.check_text(text, leg.name) == []
    (row,) = check_submits.parse_basis_rows(text)
    assert row["source"] == "unmeasured" and row["probe-first"] == "yes"
    assert row["cell"] == f"{leg.dataset_type}/search/simple_{leg.likelihood}"
    assert leg.family
    cells, instruments = check_submits.cells_run(text)
    assert cells == {row["cell"]} and instruments == {"simple"}
    run = check_submits.strip_comments(text)
    script = f"scripts/{leg.dataset_type}/{leg.likelihood}/validation/modeling.py"
    assert f"python3 {script} " in run and (ROOT / script).is_file()
    assert f"--inversion {leg.inversion} " in run
    for flag in ("--stages-from", "--lens-light", "--export-prepared", "--stages "):
        assert flag not in run
    assert leg.fitted_stages("default") == ("modeling[1]",)
