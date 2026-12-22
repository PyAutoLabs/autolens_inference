"""The fixed single-search comparison problems (autolens_inference#81, Insight phase 2a).

Pins what the problems promise without running a fit: one problem per non-pixelized lens
setup, each catalogued; rows of the two samplers land in the mirrored search layout without
colliding; the exporter binds every row to its setup (imaging included, which binds only SLaM
chains otherwise) and attaches the ``fit.png`` beside a row as a ``figures`` entry; and the
models have the free-parameter counts of the ``mass_total[1]`` / ``modeling[1]`` rows they fix.
"""

from __future__ import annotations

import hashlib
import sys

import pytest

from .test_inference_summary import ROOT, feed, put, summary

for _path in (str(ROOT), str(ROOT / "scripts" / "misc")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import inference_catalogue  # noqa: E402
from searches import _fixed_problem as fp  # noqa: E402
from wall.check_submits import cells_run  # noqa: E402

SETUPS = (
    "imaging/mge/hst",
    "interferometer/mge/sma",
    "group/mge/euclid",
    "multi_galaxy/mge/hst",
    "point_source_image/image_plane/simple",
    "cluster/source_plane/simple",
    "cluster/image_plane/simple",
    "weak/isothermal/simple",
)


def test_one_problem_per_non_pixelized_setup_each_catalogued():
    assert tuple(fp.PROBLEMS) == SETUPS
    catalogued = {f"{d}/{v}/{i}" for d, v, i, _ in inference_catalogue.REFERENCE_SETUPS}
    assert set(SETUPS) <= catalogued


def test_every_problem_has_a_leaf_and_both_submits_run_all_of_them():
    for setup in SETUPS:
        d, v, _ = setup.split("/")
        assert (ROOT / "scripts" / d / v / "samplers" / "fixed_search.py").is_file()
    cells = {f"{s.split('/')[0]}/{s.split('/')[1]}/samplers/fixed_search" for s in SETUPS}
    for sampler in fp.SAMPLERS:
        text = (ROOT / f"hpc/batch_gpu/submit_fixed_problems_{sampler}_jax_gpu").read_text()
        assert cells_run(text)[0] == cells
        assert f"--sampler {sampler}" in text
        assert "--array=0-23%1" in text
        assert "JAX_PLATFORMS=cuda,cpu" in text and "JAX_ENABLE_X64=True" in text
        assert "NPROC=$SLURM_CPUS_PER_TASK" in text


def test_config_names_are_the_profiled_setups():
    expected = {
        "imaging/mge/hst": "hpc_a100_jax_gpu_dense_fp64",
        "interferometer/mge/sma": "hpc_a100_jax_gpu_dense_fp64_nufft",
        "point_source_image/image_plane/simple": "hpc_a100_jax_gpu_na_fp64",
        "weak/isothermal/simple": "hpc_a100_jax_gpu_dense_fp64",
    }
    for setup, name in expected.items():
        assert fp.PROBLEMS[setup].config_name(local=False) == name
    assert fp.PROBLEMS["imaging/mge/hst"].config_name(local=True) == "local_jax_cpu_dense_fp64"


def test_rows_of_both_samplers_and_every_seed_never_collide(tmp_path):
    paths = set()
    for setup, problem in fp.PROBLEMS.items():
        for sampler in fp.SAMPLERS:
            for seed in fp.SEEDS:
                path = fp.results_path(
                    tmp_path, problem, sampler, problem.config_name(local=False), seed
                )
                parts = path.relative_to(tmp_path).parts
                assert parts[:6] == ("results", *setup.split("/"), "samplers", "fixed")
                assert path.name == "search.json"
                paths.add(path)
    assert len(paths) == len(SETUPS) * len(fp.SAMPLERS) * len(fp.SEEDS)


def _row(problem, sampler):
    config = problem.config_name(local=False)
    data_class = "point_source" if problem.dataset_type == "point_source_image" else None
    return {
        "schema_version": 2,
        "target": fp.target_id(problem, 0),
        "dataset_class": data_class or problem.dataset_type,
        "instrument": problem.instrument,
        "variant": problem.variant,
        "likelihood": {"dataset_type": problem.dataset_type, "variant": problem.variant},
        "model_variant": fp.MODEL_VARIANT,
        "dataset_id": "sha256:" + "0" * 64,
        "model": "sha256:" + "1" * 64,
        "pipeline": "search",
        "sampler": sampler,
        "config_name": config,
        "backend": "jax_gpu",
        "precision": "fp64",
        "seed": 0,
        "experiment_protocol": fp.EXPERIMENT_PROTOCOL,
        "measured_at": "2026-12-09T00:00:00Z",
        "completed": True,
        "status": "complete",
        "wall_s": 10.0,
        "total_wall_s": 12.0,
        "log_evidence": 1.0,
        "truth_delta_sigma": {"einstein_radius": 0.5},
    }


def test_every_row_binds_to_its_setup_with_its_figure(tmp_path):
    for problem in fp.PROBLEMS.values():
        for sampler in fp.SAMPLERS:
            path = fp.results_path(tmp_path, problem, sampler, problem.config_name(local=False), 0)
            put(tmp_path, _row(problem, sampler), path.relative_to(tmp_path / "results").as_posix())
            if sampler == "nautilus":
                (path.parent / fp.FIT_PNG).write_bytes(b"png")
    doc = summary.build_catalogue(feed(tmp_path), tmp_path)
    setups = {s["id"]: s for s in doc["setups"]}
    assert len(doc["records"]) == 2 * len(SETUPS)
    assert doc["coverage"]["excluded"] == []
    for record in doc["records"]:
        setup = record["setup_id"]
        assert setup in SETUPS
        assert record["dataset"]["class"] == setups[setup]["dataset_family"]
        assert record["diagnostics"]["values"]["truth_delta_sigma"] == {"einstein_radius": 0.5}
        figures = record.get("figures")
        if record["sampler"] == "nautilus":
            png = record["id"].rsplit("/", 1)[0] + "/fit.png"
            assert figures == [
                {"kind": "fit", "path": png, "sha256": hashlib.sha256(b"png").hexdigest()}
            ]
        else:
            assert figures is None


def test_an_imaging_search_row_that_is_not_a_fixed_problem_stays_unbound():
    row = {
        "likelihood": {"dataset_type": "imaging", "variant": "mge"},
        "dataset": {"instrument": "hst"},
        "pipeline": "search",
        "model_variant": "default",
    }
    assert inference_catalogue.setup_id(row) is None
    assert inference_catalogue.setup_id({**row, "model_variant": "fixed"}) == "imaging/mge/hst"
    assert inference_catalogue.setup_id({**row, "pipeline": "slam"}) == "imaging/mge/hst"


def test_truth_from_reads_mass_light_shear_and_dpie():
    from types import SimpleNamespace as NS

    galaxies = {
        "lens_0": NS(
            mass=NS(centre=(0.3, 0.28), ell_comps=(0.05, 0.0), einstein_radius=1.0, slope=2.0)
        ),
        "extra_galaxies.1": NS(mass=NS(centre=(-4.4, -5.0), sigma=239.0)),
        "source": NS(bulge=NS(centre=(0.0, 0.03), ell_comps=(0.09, -0.05))),
    }
    shear = NS(gamma_1=0.05, gamma_2=-0.03)
    assert fp.truth_from("galaxies.lens_0.mass.centre.centre_1", galaxies, shear) == 0.28
    assert fp.truth_from("galaxies.lens_0.mass.slope", galaxies, shear) == 2.0
    assert fp.truth_from("extra_galaxies.1.mass.sigma", galaxies, shear) == 239.0
    path = "galaxies.source.bulge.profile_list.0.ell_comps.ell_comps_1"
    assert fp.truth_from(path, galaxies, shear) == -0.05
    assert fp.truth_from("fields.shear.gamma_2", galaxies, shear) == -0.03
    assert fp.truth_from("fields.shear.gamma_2", galaxies, None) == 0.0


@pytest.mark.parametrize(
    ("setup", "free"),
    [("imaging/mge/hst", 12), ("group/mge/euclid", 14), ("multi_galaxy/mge/hst", 18)],
)
def test_mge_models_have_the_mass_total_free_parameter_counts(setup, free):
    pytest.importorskip("autolens")
    import autofit as af
    import autolens as al
    from simulators._galaxy_group import SPECS

    problem = fp.PROBLEMS[setup]
    leg = fp.open_shim_leg(problem, af, al, problem.config_name(local=True), 0, use_jax=False)
    if setup == "imaging/mge/hst":
        (lens,), _, _ = fp._split_truth(*_imaging_truth(al))
        bulge = fp.fixed_mge(
            al, 3.5, total_gaussians=20, gaussian_per_basis=1, sigma_min=0.005, light=lens.bulge
        )
        assert bulge.prior_count == 0
        return
    context = NS_context(SPECS[setup.split("/")[0]])
    model, _ = _build_without_analysis(problem, leg, context)
    assert model.prior_count == free
    assert fp.model_id(model) == fp.model_id(_build_without_analysis(problem, leg, context)[0])


def _imaging_truth(al):
    lens = al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(centre=(0.0, 0.0), ell_comps=(0.05, 0.0)),
        mass=al.mp.Isothermal(),
    )
    return [lens, al.Galaxy(redshift=1.0)], []


def NS_context(spec):
    from types import SimpleNamespace

    return SimpleNamespace(spec=spec, dataset=None, settings=None)


def _build_without_analysis(problem, leg, context):
    """The model alone: the builders' analysis needs a dataset, which a unit test has not."""
    import slam._group as group

    original = group.analysis
    group.analysis = lambda leg, context, **kwargs: None
    try:
        return problem.build(leg, context)
    finally:
        group.analysis = original


def test_only_the_interferometer_problem_chunks_its_nss_vmap():
    """NSS settings are the library defaults everywhere; chunking (batching only) is the one
    exception, for the visibility-heavy interferometer likelihood."""
    chunked = {s: p.nss_chunk_size for s, p in fp.PROBLEMS.items() if p.nss_chunk_size}
    assert chunked == {"interferometer/mge/sma": 20}
