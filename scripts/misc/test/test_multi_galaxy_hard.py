"""The multi_galaxy_hard (N = 40) sampler setup (autolens_profiling#540, phase 3).

Pins what the setup promises without running a fit: the four base legs carry the N = 15
comparison's sampler settings, the dataset spec and truth are the profiling cell's, rows land
in the mirrored search layout without colliding, and the exporter binds them to the catalogue
setup ``multi_galaxy_hard/mge/hst`` (PyAutoInsight's dataset-family rule included).
"""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import os
import sys

import pytest

from .test_inference_summary import ROOT, feed, put, summary

for _path in (str(ROOT), str(ROOT / "scripts" / "misc")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import inference_catalogue  # noqa: E402
from searches import _multi_galaxy_hard as mgh  # noqa: E402
from simulators import _galaxy_group as gg  # noqa: E402
from wall import model as wall_model  # noqa: E402

SETUP = "multi_galaxy_hard/mge/hst"


# ---------------------------------------------------------------------------
# The legs: only the model and the dataset differ from the N = 15 comparison
# ---------------------------------------------------------------------------


BASE_LEGS = (
    "a100_nautilus_live150",
    "a100_nautilus_live500",
    "a100_nss_live500",
    "ral_cpu_nautilus_live500",
)


def test_the_four_legs():
    base = [mgh.LEGS[name] for name in BASE_LEGS]
    assert {(leg.sampler, leg.n_live, leg.config_name) for leg in base} == {
        ("nautilus", 150, "hpc_a100_jax_gpu_dense_fp64"),
        ("nautilus", 500, "hpc_a100_jax_gpu_dense_fp64"),
        ("nss", 500, "hpc_a100_jax_gpu_dense_fp64"),
        ("nautilus", 500, "hpc_ral_numba_cpu_dense_fp64"),
    }
    assert set(mgh.VARIANT_LEGS["mge"]) == set(BASE_LEGS) | {leg.name for leg in mgh.NSS_SCAN_LEGS}
    # The pixelized variants' log Z reference legs (autolens_profiling#544) are the only others.
    reference = {leg.name for leg in mgh.PIXELIZED_REFERENCE_LEGS.values()}
    assert set(mgh.LEGS) == set(mgh.VARIANT_LEGS["mge"]) | reference


def test_sampler_settings_are_the_n15_runs():
    """``galilean_ns_mge.py``: Nautilus n_batch 100; NSS num_delete 50, 5 slice steps,
    checkpoint every 20; seed 1 for both; default termination / f_live / n_eff."""
    assert mgh.NAUTILUS_SETTINGS == {"n_batch": 100}
    assert mgh.NSS_SETTINGS == {"num_delete": 50, "num_mcmc_steps": 5, "checkpoint_interval": 20}
    assert mgh.SEED == 1


def test_a100_legs_vmap_on_one_core_and_the_cpu_leg_forks_eight_workers():
    for leg in mgh.LEGS.values():
        if leg.backend == "jax_gpu":
            assert leg.number_of_cores == 1
        else:
            assert (leg.backend, leg.number_of_cores, leg.sampler) == ("numba_cpu", 8, "nautilus")
            assert leg.config_name.startswith("hpc_ral_")


def test_numba_workers_are_pinned_to_one_thread(monkeypatch):
    # A private copy of the environment, so nothing set here leaks into later tests.
    monkeypatch.setattr(os, "environ", dict(os.environ))
    env = mgh.set_environment("numba_cpu", 8)
    for key in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert env[key] == "1"
    assert env["PYAUTO_DISABLE_JAX"] == "1"


@pytest.mark.parametrize("name", sorted(mgh.VARIANT_LEGS["mge"]))
def test_every_leg_has_its_own_row(name):
    leg = mgh.LEGS[name]
    path = mgh.results_path(ROOT, leg, leg.config_name, 1)
    rel = path.relative_to(ROOT).as_posix()
    assert rel.startswith("results/multi_galaxy_hard/mge/hst/samplers/default/")
    assert rel.endswith("/seed_1/search.json")
    others = {
        mgh.results_path(ROOT, mgh.LEGS[n], mgh.LEGS[n].config_name, 1)
        for n in mgh.VARIANT_LEGS["mge"]
        if n != name
    }
    assert path not in others


# ---------------------------------------------------------------------------
# The af.NSS settings scan (autolens_profiling#540): legs A-E, H, I; G = baseline --seed 2
# ---------------------------------------------------------------------------

#: The approved grid: leg -> (n_live, num_delete, num_mcmc_steps, folder).
SCAN = {
    "a100_nss_live500_del100_mcmc5": (500, 100, 5, "nss_live500_del100_mcmc5"),
    "a100_nss_live500_del250_mcmc5": (500, 250, 5, "nss_live500_del250_mcmc5"),
    "a100_nss_live250": (250, 50, 5, "nss_live250"),
    "a100_nss_live250_del125_mcmc5": (250, 125, 5, "nss_live250_del125_mcmc5"),
    "a100_nss_live150_del75_mcmc5": (150, 75, 5, "nss_live150_del75_mcmc5"),
    "a100_nss_live250_del125_mcmc40": (250, 125, 40, "nss_live250_del125_mcmc40"),
    "a100_nss_live500_del100_mcmc20": (500, 100, 20, "nss_live500_del100_mcmc20"),
}


class _RecordingAF:
    """Stands in for ``autofit``: each search class returns the kwargs it was given."""

    def __getattr__(self, name):
        return lambda **kwargs: (name, kwargs)


def _search_kwargs(leg, seed=1, pilot_max_calls=None):
    name, kwargs = mgh.make_search(
        _RecordingAF(), leg, path_prefix="p", seed=seed, pilot_max_calls=pilot_max_calls
    )
    return name, kwargs


def test_the_scan_legs_are_the_approved_grid():
    assert {leg.name for leg in mgh.NSS_SCAN_LEGS} == set(SCAN)
    for name, (n_live, num_delete, num_mcmc_steps, folder) in SCAN.items():
        leg = mgh.LEGS[name]
        assert (leg.sampler, leg.n_live, leg.num_delete, leg.num_mcmc_steps) == (
            "nss",
            n_live,
            num_delete,
            num_mcmc_steps,
        )
        assert leg.directory == folder
        base = mgh.LEGS["a100_nss_live500"]
        assert (leg.config_name, leg.number_of_cores, leg.hardware_id) == (
            base.config_name,
            base.number_of_cores,
            base.hardware_id,
        )


@pytest.mark.parametrize("name", sorted(SCAN))
def test_a_scan_legs_settings_reach_af_nss(name):
    n_live, num_delete, num_mcmc_steps, _ = SCAN[name]
    sampler, kwargs = _search_kwargs(mgh.LEGS[name])
    assert sampler == "NSS"
    assert kwargs == {
        "name": "nss",
        "path_prefix": "p",
        "number_of_cores": 1,
        "seed": 1,
        "n_live": n_live,
        "num_delete": num_delete,
        "num_mcmc_steps": num_mcmc_steps,
        "checkpoint_interval": 20,
    }
    # A pilot only adds the one-iteration termination.
    _, pilot = _search_kwargs(mgh.LEGS[name], pilot_max_calls=10)
    assert pilot == {**kwargs, "termination": mgh.PILOT_NSS_TERMINATION}


def test_the_baseline_nss_leg_is_unchanged():
    """Folder, row path and af.NSS kwargs of a100_nss_live500 as committed at 1108b6b."""
    leg = mgh.LEGS["a100_nss_live500"]
    assert (leg.num_delete, leg.num_mcmc_steps) == (50, 5)
    assert leg.directory == "nss_live500"
    assert leg.nss_settings == mgh.NSS_SETTINGS
    rel = mgh.results_path(ROOT, leg, leg.config_name, 1).relative_to(ROOT).as_posix()
    assert rel == (
        "results/multi_galaxy_hard/mge/hst/samplers/default/nss_live500/explicit/"
        "jax_gpu_dense_fp64/seed_1/search.json"
    )
    _, kwargs = _search_kwargs(leg)
    assert kwargs == {
        "name": "nss",
        "path_prefix": "p",
        "number_of_cores": 1,
        "seed": 1,
        "n_live": 500,
        **mgh.NSS_SETTINGS,
    }


def test_the_per_leg_settings_test_fails_if_the_leg_were_ignored(monkeypatch):
    """Control: a make_search that read only the global NSS_SETTINGS (the 1108b6b code) would
    hand every scan leg num_delete 50 / 5 steps, and the per-leg test would catch it."""
    real = mgh.make_search

    def global_only(af, leg, **kwargs):
        return real(af, dataclasses.replace(leg, num_delete=50, num_mcmc_steps=5), **kwargs)

    monkeypatch.setattr(mgh, "make_search", global_only)
    with pytest.raises(AssertionError):
        test_a_scan_legs_settings_reach_af_nss("a100_nss_live500_del250_mcmc5")
    with pytest.raises(AssertionError):
        test_a_scan_legs_settings_reach_af_nss("a100_nss_live250_del125_mcmc40")


def test_scan_folders_are_unique_and_never_collide_with_a_base_leg():
    folders = [
        mgh.LEGS[name].directory
        for name in mgh.VARIANT_LEGS["mge"]
        if mgh.LEGS[name].sampler == "nss"
    ]
    assert len(folders) == len(set(folders)) == 8


def test_the_seed_repeat_is_the_baseline_leg_with_seed_2():
    args = mgh.parse_args(["--leg", "a100_nss_live500", "--seed", "2"], "nss")
    leg, config_name = mgh.resolve_leg(args)
    assert leg == mgh.LEGS["a100_nss_live500"]
    path = mgh.results_path(ROOT, leg, config_name, args.seed)
    assert path.parent.name == "seed_2" and path.parent.parent.parent.parent.name == "nss_live500"
    assert mgh.target_id(args.seed) == "hst/multi_galaxy_hard_mge/seed2"
    assert _search_kwargs(leg, seed=args.seed)[1]["seed"] == 2


def test_resolving_a_scan_leg_keeps_its_settings():
    args = mgh.parse_args(
        ["--leg", "a100_nss_live250_del125_mcmc5", "--local", "--pilot-max-calls", "10"], "nss"
    )
    leg, config_name = mgh.resolve_leg(args)
    assert (leg.n_live, leg.num_delete, leg.num_mcmc_steps) == (250, 125, 5)
    assert leg.directory == "nss_live250_del125_mcmc5"
    assert (config_name, leg.hardware_id) == ("local_jax_cpu_dense_fp64", "laptop")


def test_the_scan_submit_maps_tasks_to_the_grid():
    """hpc/batch_gpu/submit_multi_galaxy_hard_mge_nss_scan_jax_gpu_dense: task i -> (leg, seed)."""
    import re

    text = (ROOT / "hpc/batch_gpu/submit_multi_galaxy_hard_mge_nss_scan_jax_gpu_dense").read_text()
    legs = re.search(r"^LEGS=\((.*?)\)", text, re.M | re.S).group(1).split()
    seeds = re.search(r"^SEEDS=\((.*?)\)", text, re.M).group(1).split()
    scan = [(name, 1) for name in SCAN]
    # Tasks A-E, then G (the baseline with seed 2), then H and I.
    assert list(zip(legs, map(int, seeds))) == [*scan[:5], ("a100_nss_live500", 2), *scan[5:]]
    assert "#SBATCH --array=0-7%3" in text
    assert "#SBATCH --time=12:00:00" in text
    assert "--leg $LEG --seed $SEED" in text


def test_a_local_pilot_is_never_a_result():
    args = mgh.parse_args(
        ["--leg", "a100_nautilus_live500", "--local", "--pilot-max-calls", "10"], "nautilus"
    )
    leg, config_name = mgh.resolve_leg(args)
    assert config_name == "local_jax_cpu_dense_fp64"
    assert mgh.results_path(ROOT, leg, config_name, 1).name == "search_local_laptop.json"
    with pytest.raises(SystemExit):
        mgh.parse_args(["--leg", "a100_nautilus_live500", "--local"], "nautilus")


def test_a_leaf_only_accepts_its_own_sampler_legs():
    with pytest.raises(SystemExit):
        mgh.parse_args(["--leg", "a100_nss_live500"], "nautilus")


# ---------------------------------------------------------------------------
# The dataset: the profiling cell's spec and truth (autolens_profiling 3423ed02)
# ---------------------------------------------------------------------------


def test_the_dataset_spec_is_the_profiling_cell():
    spec = gg.SPECS["multi_galaxy_hard"]
    assert "multi_galaxy_hard" in gg.DATASET_TYPES
    assert (spec.instrument, spec.pixel_scale, spec.shape_native, spec.mask_radius) == (
        "hst",
        0.05,
        (200, 200),
        3.0,
    )
    assert (spec.psf_shape, spec.psf_sigma, spec.exposure_time, spec.background_sky_level) == (
        (21, 21),
        0.05,
        900.0,
        0.1,
    )
    assert spec.noise_seed == 1 and spec.noise_scaled is None
    assert spec.main_lens_centres == ((0.6, 0.4), (-0.7, -0.3), (0.2, -1.1))
    truth = gg.TRUTH["multi_galaxy_hard"]
    assert [lens[1] for lens in truth["lenses"]] == [1.0, 0.7, 0.5]
    assert truth["lens_slopes"] == (2.1, 1.95, 2.0)
    assert truth["shear"] == (0.04, -0.03)
    assert len(truth["sources"]) == len(truth["source_light"]) == 2


# ---------------------------------------------------------------------------
# Catalogue, exporter and wall model
# ---------------------------------------------------------------------------


def test_the_setup_is_catalogued():
    assert ("multi_galaxy_hard", "mge", "hst") in {
        (d, v, i) for d, v, i, _ in inference_catalogue.REFERENCE_SETUPS
    }
    row = {
        "likelihood": {"dataset_type": "multi_galaxy_hard", "variant": "mge"},
        "dataset": {"instrument": "hst"},
        "pipeline": "search",
    }
    assert inference_catalogue.setup_id(row) == SETUP


def _row(leg_name="a100_nss_live500"):
    leg = mgh.LEGS[leg_name]
    return {
        "schema_version": 2,
        "target": mgh.target_id(1),
        "dataset_class": "multi_galaxy_hard",
        "instrument": "hst",
        "variant": "mge",
        "likelihood": {"dataset_type": "multi_galaxy_hard", "variant": "mge"},
        "model_variant": "default",
        "dataset_id": "sha256:" + "0" * 64,
        "model": "sha256:" + "1" * 64,
        "pipeline": "search",
        "sampler": leg.sampler,
        "config_name": leg.config_name,
        "backend": leg.backend,
        "precision": "fp64",
        "seed": 1,
        "n_live": leg.n_live,
        "experiment_protocol": mgh.EXPERIMENT_PROTOCOL,
        "initialization": {"mode": "cold", "recipe": "priors", "sources": []},
        "environment": {
            "hardware_id": leg.hardware_id,
            "compilation": "cold",
            "cache": "unknown",
            "cache_reason": "not measured",
        },
        "work": {
            "likelihood_evaluations": 1000,
            "gradient_evaluations": 0,
            "iterations": None,
            "iterations_reason": "x",
            "retained_samples": 900,
            "effective_sample_size": None,
            "effective_sample_size_reason": "x",
            "definitions": mgh.WORK_DEFINITIONS,
        },
        "timing_definitions": mgh.TIMING_DEFINITIONS,
        "measured_at": "2026-12-02T00:00:00Z",
        "completed": True,
        "status": "complete",
        "wall_s": 10.0,
        "total_wall_s": 12.0,
        "log_evidence": 1.0,
    }


def test_a_row_binds_to_the_setup_and_its_dataset_family(tmp_path):
    for name in mgh.VARIANT_LEGS["mge"]:
        leg = mgh.LEGS[name]
        path = mgh.results_path(tmp_path, leg, leg.config_name, 1)
        put(tmp_path, _row(name), path.relative_to(tmp_path / "results").as_posix())
    doc = summary.build_catalogue(feed(tmp_path), tmp_path)
    setups = {s["id"]: s for s in doc["setups"]}
    assert setups[SETUP]["dataset_family"] == "multi_galaxy_hard"
    assert setups[SETUP]["instrument"] == "hst"
    assert len(doc["records"]) == len(mgh.VARIANT_LEGS["mge"]) == 11
    folders = {record["id"].split("/")[6] for record in doc["records"]}
    assert folders >= {leg.directory for leg in mgh.NSS_SCAN_LEGS}
    for record in doc["records"]:
        assert record["setup_id"] == SETUP
        assert record["dataset"]["class"] == setups[SETUP]["dataset_family"]
        assert record["dataset"]["instrument"] == setups[SETUP]["instrument"]
        assert record["experiment_protocol"] == mgh.EXPERIMENT_PROTOCOL
        assert record["initialization"]["mode"] == "cold"
        assert record["work"]["likelihood_evaluations"] == 1000
    assert doc["coverage"]["excluded"] == []


def test_the_wall_model_knows_the_type():
    assert "multi_galaxy_hard" in wall_model.EVALS_FACTOR
    assert "multi_galaxy_hard" in wall_model.SINGLE_SEARCH
    assert wall_model.stage_evals(40, 500, "multi_galaxy_hard") > wall_model.stage_evals(
        15, 500, "imaging"
    )


def test_the_model_has_40_free_parameters_and_a_stable_id():
    pytest.importorskip("autolens")
    first, second = mgh.build_model_realistic(), mgh.build_model_realistic()
    assert first.prior_count == mgh.FREE_PARAMETERS == 40
    assert mgh.model_id(first) == mgh.model_id(second)
    assert len(mgh.truths_from(first)) == 40


def _priors():
    pytest.importorskip("autolens")
    model = mgh.build_model_realistic()
    names = [mgh.posterior_path_of(n) for n in model.all_names]
    return dict(zip(names, [p for _, p in model.prior_tuples_ordered_by_id])), model


def test_lens_centres_are_sigma_0p1_gaussians_on_the_observed_positions():
    """Human decision 2026-12-02 (#540): light and mass centres, separate, sigma 0.1"."""
    priors, _ = _priors()
    centres = gg.SPECS["multi_galaxy_hard"].main_lens_centres
    for i, centre in enumerate(centres):
        for component in ("bulge.profile_list.0", "mass"):
            for axis in (0, 1):
                prior = priors[f"galaxies.lens_{i}.{component}.centre_{axis}"]
                assert type(prior).__name__ == "GaussianPrior"
                assert (
                    (prior.mean, prior.sigma)
                    == (centre[axis], mgh.LENS_CENTRE_SIGMA)
                    == (
                        centre[axis],
                        0.1,
                    )
                )
        light = priors[f"galaxies.lens_{i}.bulge.profile_list.0.centre_0"]
        assert light is not priors[f"galaxies.lens_{i}.mass.centre_0"]


def test_every_other_prior_is_the_broad_library_default():
    priors, _ = _priors()
    broad = {k: p for k, p in priors.items() if ".centre_" not in k}
    assert len(broad) == 40 - 16  # 12 lens centres + 4 source centres are informed (#79)
    for path, prior in broad.items():
        if path.endswith(("einstein_radius",)):
            assert (prior.lower_limit, prior.upper_limit) == (0.0, 8.0), path
        elif path.endswith("slope"):
            assert (prior.lower_limit, prior.upper_limit) == (1.5, 3.0), path
        elif ".shear." in path:
            assert (prior.lower_limit, prior.upper_limit) == (-0.3, 0.3), path
        elif ".ell_comps_" in path:
            assert (prior.mean, prior.sigma) == (0.0, 0.3), path
        else:
            pytest.fail(f"unexpected free parameter {path}")


def test_source_centres_are_sigma_0p1_gaussians_that_tell_the_sources_apart():
    """autolens_inference#79: identical source centre priors let the two z = 1 sources swap."""
    priors, _ = _priors()
    sources = gg.TRUTH["multi_galaxy_hard"]["sources"]
    assert mgh.SOURCE_CENTRE_SIGMA == 0.1
    for j, (centre, _q, _phi) in enumerate(sources):
        other = sources[1 - j][0]
        offsets = []
        for axis in (0, 1):
            prior = priors[f"galaxies.source_{j}.bulge.profile_list.0.centre_{axis}"]
            assert type(prior).__name__ == "GaussianPrior"
            assert (prior.mean, prior.sigma) == (centre[axis], mgh.SOURCE_CENTRE_SIGMA)
            offsets.append((other[axis] - prior.mean) / prior.sigma)
        assert sum(o * o for o in offsets) ** 0.5 > 4.0, (j, offsets)


def test_the_truth_is_not_the_prior_median():
    """Realistic priors: the sampler is not started on the answer."""
    _, model = _priors()
    medians = model.physical_values_from_prior_medians
    truth = mgh.truth_vector(model)
    assert sum(abs(a - b) > 1e-6 for a, b in zip(medians, truth)) >= 20


def test_rows_record_the_prior_policy():
    assert mgh.PRIOR_POLICY == "realistic_source_centres"


# ---------------------------------------------------------------------------
# Source labels (autolens_inference#79)
# ---------------------------------------------------------------------------


SOURCE_PATH = "galaxies.source_{j}.bulge.profile_list.0.{leaf}"
LEAVES = ("centre_0", "centre_1", "ell_comps_0", "ell_comps_1")


def _fake_row() -> dict:
    """A row in truth order: medians and max-likelihood values sit on the truth."""
    sources = gg.TRUTH["multi_galaxy_hard"]["sources"]
    truths, posterior, ml = {"galaxies.lens_0.mass.slope": 2.0}, {}, {}
    for j, (centre, _q, _phi) in enumerate(sources):
        for leaf, value in zip(LEAVES, (*centre, 0.1 * (j + 1), -0.1 * (j + 1))):
            path = SOURCE_PATH.format(j=j, leaf=leaf)
            truths[path] = float(value)
            posterior[path] = {
                "median": float(value),
                "sigma": 0.01,
                "lower_1": 0.0,
                "upper_1": 0.0,
            }
            ml[path] = float(value) + 0.001
    posterior["galaxies.lens_0.mass.slope"] = {"median": 2.0, "sigma": 0.01}
    ml["galaxies.lens_0.mass.slope"] = 2.0
    return {"posterior": posterior, "max_likelihood_parameters": ml, "truths": truths}


def _swapped(row: dict) -> dict:
    out = copy.deepcopy(row)
    for block in ("posterior", "max_likelihood_parameters"):
        for leaf in LEAVES:
            a, b = (SOURCE_PATH.format(j=j, leaf=leaf) for j in (0, 1))
            out[block][a], out[block][b] = out[block][b], out[block][a]
    return out


def test_a_swapped_row_is_relabelled_back_into_truth_order():
    original = _fake_row()
    swapped = _swapped(original)
    assert swapped != original
    assert mgh.source_label_permutation(swapped["posterior"], swapped["truths"]) == (1, 0)
    assert mgh.relabel_sources(swapped) is True
    assert swapped == {**original, "source_labels_relabelled": True}


def test_a_truth_order_row_and_a_row_without_a_posterior_are_left_alone():
    row = _fake_row()
    assert mgh.source_label_permutation(row["posterior"], row["truths"]) == (0, 1)
    assert mgh.relabel_sources(row) is False
    assert row == _fake_row()
    failed = {"posterior": None, "truths": _fake_row()["truths"]}
    assert mgh.relabel_sources(failed) is False
    assert failed == {"posterior": None, "truths": _fake_row()["truths"]}


def test_a_row_matching_neither_labelling_is_left_alone():
    """A wrong-mode run: both sources far from either truth centre."""
    row = _fake_row()
    for j in (0, 1):
        for axis, value in zip((0, 1), (0.5, 0.2 * j)):
            row["posterior"][SOURCE_PATH.format(j=j, leaf=f"centre_{axis}")]["median"] = value
    before = copy.deepcopy(row)
    assert mgh.source_label_permutation(row["posterior"], row["truths"]) is None
    assert mgh.relabel_sources(row) is False
    assert row == before


def _committed_rows():
    root = ROOT / "results" / "multi_galaxy_hard" / "mge" / "hst" / "samplers"
    return [(p, json.loads(p.read_text())) for p in sorted(root.rglob("search.json"))]


def test_every_converged_committed_row_is_in_truth_source_order():
    """Control: fails on the two rows that landed on the swapped labelling before #79's pass."""
    converged = [
        (p, r)
        for p, r in _committed_rows()
        if r.get("posterior") and (r.get("max_log_likelihood") or 0) > 0
    ]
    assert converged
    for path, row in converged:
        order = mgh.source_label_permutation(row["posterior"], row["truths"])
        assert order == (0, 1), path.relative_to(ROOT)


def test_the_relabel_pass_has_nothing_left_to_do():
    relabel = _load_tool("relabel_multi_galaxy_hard_sources")
    assert relabel.main(["--check"]) == 0


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "misc" / "tooling" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_dataset_is_byte_identical_to_the_profiling_cell():
    """The simulated data.fits sha256 (autolens_profiling 3423ed02), when it is on disk."""
    import hashlib

    path = gg.dataset_path("multi_galaxy_hard", ROOT) / "data.fits"
    if not path.is_file():
        pytest.skip("dataset not simulated in this checkout")
    assert hashlib.sha256(path.read_bytes()).hexdigest().startswith("e695fea94ef49bef")


# ---------------------------------------------------------------------------
# --resume: finishing a killed af.NSS leg from its checkpoint, flagged as such
# ---------------------------------------------------------------------------

LEG_I = "a100_nss_live500_del100_mcmc20"


def _leg_paths(root):
    """The row and output folder of leg I, seed 1, under ``root``."""
    leg = mgh.LEGS[LEG_I]
    row = mgh.results_path(root, leg, leg.config_name, 1)
    output_dir = root / "output" / "autolens" / "samplers" / leg.directory / "seed_1"
    return row, output_dir


def _resume_allows_an_existing_output_dir(tmp_path, monkeypatch, argv):
    monkeypatch.setattr(mgh, "ROOT", tmp_path)
    args = mgh.parse_args(argv, "nss")
    row, output_dir = _leg_paths(tmp_path)
    output_dir.mkdir(parents=True)
    mgh.refuse_existing(row, output_dir, resume=args.resume)


def test_without_resume_an_existing_output_dir_refuses_as_before(tmp_path, monkeypatch):
    monkeypatch.setattr(mgh, "ROOT", tmp_path)
    args = mgh.parse_args(["--leg", LEG_I], "nss")
    assert args.resume is False
    row, output_dir = _leg_paths(tmp_path)
    mgh.refuse_existing(row, output_dir, resume=False)  # nothing there: runs
    output_dir.mkdir(parents=True)
    with pytest.raises(SystemExit) as raised:
        mgh.refuse_existing(row, output_dir, resume=args.resume)
    assert str(raised.value) == (
        f"{row.relative_to(tmp_path)} or {output_dir.relative_to(tmp_path)} already exists: "
        "move it aside to rerun this leg fresh"
    )
    output_dir.rmdir()
    row.parent.mkdir(parents=True)
    row.write_text("{}")
    with pytest.raises(SystemExit):
        mgh.refuse_existing(row, output_dir, resume=False)


def test_resume_allows_an_existing_output_dir(tmp_path, monkeypatch):
    _resume_allows_an_existing_output_dir(tmp_path, monkeypatch, ["--leg", LEG_I, "--resume"])


def test_the_resume_test_fails_if_the_flag_were_ignored(tmp_path, monkeypatch):
    """Control: a parser that dropped --resume would refuse the existing output folder."""
    real = mgh.parse_args

    def ignoring(argv, sampler):
        args = real(argv, sampler)
        args.resume = False
        return args

    monkeypatch.setattr(mgh, "parse_args", ignoring)
    with pytest.raises(SystemExit):
        _resume_allows_an_existing_output_dir(tmp_path, monkeypatch, ["--leg", LEG_I, "--resume"])


def test_resume_still_refuses_an_existing_row_and_needs_an_output_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(mgh, "ROOT", tmp_path)
    row, output_dir = _leg_paths(tmp_path)
    with pytest.raises(SystemExit, match="nothing to resume"):
        mgh.refuse_existing(row, output_dir, resume=True)
    output_dir.mkdir(parents=True)
    row.parent.mkdir(parents=True)
    row.write_text("{}")
    with pytest.raises(SystemExit, match="never overwrites a row"):
        mgh.refuse_existing(row, output_dir, resume=True)


def test_resume_replaces_only_the_failed_row_of_its_killed_segment(tmp_path, monkeypatch):
    """SIGTERM at the time limit writes a failed row; it must not block --resume (RAL jobs
    421139 / 421140), while a completed or already resumed row still does."""
    monkeypatch.setattr(mgh, "ROOT", tmp_path)
    row, output_dir = _leg_paths(tmp_path)
    output_dir.mkdir(parents=True)
    row.parent.mkdir(parents=True)
    killed = {"completed": False, "status": "failed: SystemExit: 143"}
    row.write_text(json.dumps(killed))
    mgh.refuse_existing(row, output_dir, resume=True)
    with pytest.raises(SystemExit):
        mgh.refuse_existing(row, output_dir, resume=False)
    for kept in ({"completed": True, "status": "complete"}, killed | {"resumed": True}):
        row.write_text(json.dumps(kept))
        with pytest.raises(SystemExit, match="never overwrites a row"):
            mgh.refuse_existing(row, output_dir, resume=True)


def test_resume_is_for_timed_nss_legs_only():
    with pytest.raises(SystemExit):
        mgh.parse_args(["--leg", "a100_nautilus_live500", "--resume"], "nautilus")
    with pytest.raises(SystemExit):
        mgh.parse_args(["--leg", LEG_I, "--resume", "--pilot-max-calls", "10"], "nss")


def _fit_dir(tmp_path, *, start=1_000.0, checkpoint_at=40_000.0, status=None, checkpoint=True):
    fit_dir = tmp_path / "output" / "x" / "nss" / "f62991cd61faf3dcfacff4e5f9488def"
    internal = fit_dir / "files" / "search_internal"
    internal.mkdir(parents=True)
    if start is not None:
        (fit_dir / "files" / ".start_time").write_text(str(start))
    if checkpoint:
        path = internal / mgh.NSS_CHECKPOINT
        path.write_bytes(b"x")
        os.utime(path, (checkpoint_at, checkpoint_at))
    if status is not None:
        import json

        (fit_dir.parent / f"{fit_dir.name}.status.json").write_text(json.dumps(status))
    return fit_dir


def test_the_earlier_segment_wall_is_an_estimate_from_its_own_output(tmp_path, monkeypatch):
    monkeypatch.setattr(mgh, "ROOT", tmp_path)
    status = {"state": "running", "attempt": 1, "resources": {"wall_s": 38_000.0}}
    earlier = mgh.earlier_segment(_fit_dir(tmp_path, status=status), is_complete=False)
    assert earlier["wall_s"] == 39_000.0 and earlier["measured"] is False
    assert earlier["wall_s_basis"].startswith("estimate: last nss_checkpoint.pkl write")
    assert earlier["status"]["resources_wall_s"] == 38_000.0
    assert earlier["status"]["attempt"] == 1


def test_the_earlier_segment_falls_back_to_status_then_the_time_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(mgh, "ROOT", tmp_path)
    status = {"resources": {"wall_s": 38_000.0}}
    earlier = mgh.earlier_segment(_fit_dir(tmp_path, start=None, status=status), is_complete=False)
    assert earlier["wall_s"] == 38_000.0 and "status.json" in earlier["wall_s_basis"]
    earlier = mgh.earlier_segment(_fit_dir(tmp_path / "b", start=None), is_complete=False)
    assert earlier["wall_s"] == 43_200.0 and "ceiling" in earlier["wall_s_basis"]


def test_resume_refuses_without_a_checkpoint_or_on_a_completed_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(mgh, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="would start fresh"):
        mgh.earlier_segment(_fit_dir(tmp_path, checkpoint=False), is_complete=False)
    with pytest.raises(SystemExit, match="completed fit"):
        mgh.earlier_segment(_fit_dir(tmp_path / "b"), is_complete=True)


def test_a_resumed_row_is_flagged_and_sums_its_segments_explicitly(tmp_path, monkeypatch):
    monkeypatch.setattr(mgh, "ROOT", tmp_path)
    earlier = mgh.earlier_segment(_fit_dir(tmp_path), is_complete=False)
    environ = {"SLURM_JOB_ID": "420100", "SLURM_ARRAY_JOB_ID": "420100", "SLURM_ARRAY_TASK_ID": "7"}
    row = {"status": "incomplete"}
    row.update(mgh.resumed_fields(earlier, environ))
    assert row["resumed"] is True and row["timing_comparable"] is False
    assert "not a clean timing" in row["timing_note"]
    current = row["segments"][1]
    assert (current["slurm_job_id"], current["slurm_array_task_id"]) == ("420100", "7")
    row.update(wall_s=2_000.0, total_wall_s=2_100.0, likelihood_evals=5)
    mgh.finish_resumed_timing(row)
    assert row["segments"][1]["wall_s"] == 2_000.0
    assert row["segments"][1]["total_wall_s"] == 2_100.0
    assert row["wall_s_segment"] == 2_000.0
    assert row["wall_s"] == 39_000.0 + 2_000.0
    assert row["wall_s_estimated"] is True and "estimated" in row["wall_s_note"]


def _scan_python_line(environ):
    """The scan submit's leaf call, as bash expands it with ``environ``."""
    import subprocess

    text = (ROOT / "hpc/batch_gpu/submit_multi_galaxy_hard_mge_nss_scan_jax_gpu_dense").read_text()
    (line,) = [ln for ln in text.splitlines() if ln.startswith("python3 scripts/")]
    script = f'SAMPLER=nss LEG={LEG_I} SEED=1; set -- {line}; echo "$@"'
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **environ}
    return subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, check=True
    ).stdout.strip()


def test_the_scan_submit_passes_extra_args_and_is_unchanged_without_them():
    base = f"python3 scripts/multi_galaxy_hard/mge/samplers/nss.py --leg {LEG_I} --seed 1"
    assert _scan_python_line({}) == base
    assert _scan_python_line({"EXTRA_ARGS": ""}) == base
    assert _scan_python_line({"EXTRA_ARGS": "--resume"}) == base + " --resume"
