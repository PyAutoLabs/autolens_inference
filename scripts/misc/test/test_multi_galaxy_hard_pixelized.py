"""The multi_galaxy_hard pixelized sampler setups (autolens_profiling#544, phase 2).

Pins what the Delaunay (N = 35) and rectangular (N = 37) setups promise without running a fit:
the model is the N = 40 lenses and shear plus one pixelized source built as the profiling cell
builds it, the legs are the A100 base legs plus a ``num_mcmc_steps = d`` log Z reference, only
the vmap width is chunked, rows land in their own variant's layout and bind to their own
catalogue setup, and the submits run exactly those legs.
"""

from __future__ import annotations

import re
import subprocess
import sys

import pytest

from .test_inference_summary import ROOT, feed, put, summary
from .test_multi_galaxy_hard import _row

for _path in (str(ROOT), str(ROOT / "scripts" / "misc")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import inference_catalogue  # noqa: E402
from searches import _multi_galaxy_hard as mgh  # noqa: E402

PIXELIZED = ("delaunay", "rectangular")
N = {"delaunay": 35, "rectangular": 37}


# ---------------------------------------------------------------------------
# The legs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", PIXELIZED)
def test_a_pixelized_variant_runs_the_a100_base_legs_and_its_reference(variant):
    legs = mgh.VARIANT_LEGS[variant]
    reference = f"a100_nss_live250_del125_mcmc{N[variant]}"
    assert legs == ("a100_nautilus_live150", "a100_nautilus_live500", "a100_nss_live500", reference)
    leg = mgh.LEGS[reference]
    assert (leg.sampler, leg.n_live, leg.num_delete, leg.num_mcmc_steps) == (
        "nss",
        250,
        125,
        N[variant],
    )
    # GPU only (human 2026-12-04): no CPU leg.
    assert all(mgh.LEGS[name].backend == "jax_gpu" for name in legs)


def test_the_mge_legs_are_unchanged_and_never_take_a_reference_leg():
    assert len(mgh.VARIANT_LEGS["mge"]) == 11
    assert not {leg.name for leg in mgh.PIXELIZED_REFERENCE_LEGS.values()} & set(
        mgh.VARIANT_LEGS["mge"]
    )
    with pytest.raises(SystemExit):
        mgh.parse_args(["--leg", "a100_nss_live250_del125_mcmc35"], "nss")


def test_a_leaf_only_accepts_its_own_variants_legs():
    with pytest.raises(SystemExit):
        mgh.parse_args(["--leg", "a100_nss_live250_del125_mcmc35"], "nss", "rectangular")
    with pytest.raises(SystemExit):
        mgh.parse_args(["--leg", "ral_cpu_nautilus_live500"], "nautilus", "delaunay")
    args = mgh.parse_args(["--leg", "a100_nss_live250_del125_mcmc37"], "nss", "rectangular")
    assert args.leg == "a100_nss_live250_del125_mcmc37"


@pytest.mark.parametrize("variant", PIXELIZED)
def test_every_pixelized_leg_has_its_own_row_in_its_variants_layout(variant):
    paths = set()
    for name in mgh.VARIANT_LEGS[variant]:
        leg = mgh.LEGS[name]
        path = mgh.results_path(ROOT, leg, leg.config_name, 1, variant)
        rel = path.relative_to(ROOT).as_posix()
        assert rel.startswith(f"results/multi_galaxy_hard/{variant}/hst/samplers/default/")
        paths.add(path)
    assert len(paths) == 4
    assert mgh.target_id(1, variant) == f"hst/multi_galaxy_hard_{variant}/seed1"


# ---------------------------------------------------------------------------
# The vmap chunk: memory only, the sampler settings unchanged
# ---------------------------------------------------------------------------


class _RecordingAF:
    def __getattr__(self, name):
        return lambda **kwargs: (name, kwargs)


@pytest.mark.parametrize("variant", PIXELIZED)
def test_pixelized_nss_runs_chunked_with_the_legs_settings(variant):
    leg = mgh.LEGS[mgh.PIXELIZED_REFERENCE_LEGS[variant].name]
    name, kwargs = mgh.make_search(
        _RecordingAF(), leg, path_prefix="p", seed=1, pilot_max_calls=None, variant=variant
    )
    assert name == "NSS"
    assert kwargs == {
        "name": "nss",
        "path_prefix": "p",
        "number_of_cores": 1,
        "seed": 1,
        "n_live": 250,
        "num_delete": 125,
        "num_mcmc_steps": N[variant],
        "checkpoint_interval": 20,
        "chunk_size": mgh.PIXELIZED_VMAP_CHUNK,
    }


def test_the_mge_nss_leg_is_never_chunked():
    _, kwargs = mgh.make_search(
        _RecordingAF(), mgh.LEGS["a100_nss_live500"], path_prefix="p", seed=1, pilot_max_calls=None
    )
    assert "chunk_size" not in kwargs


@pytest.mark.parametrize("variant", PIXELIZED)
def test_pixelized_nautilus_proposes_batches_of_the_vmap_chunk(variant):
    """A JAX Nautilus fit vmaps each whole n_batch: 100 asked for 59 GB on the rectangular
    likelihood (laptop pilot), so the pixelized legs run n_batch 20."""
    name, kwargs = mgh.make_search(
        _RecordingAF(),
        mgh.LEGS["a100_nautilus_live500"],
        path_prefix="p",
        seed=1,
        pilot_max_calls=None,
        variant=variant,
    )
    assert name == "Nautilus"
    assert kwargs == {
        "name": "nautilus",
        "path_prefix": "p",
        "number_of_cores": 1,
        "seed": 1,
        "n_live": 500,
        "n_batch": mgh.PIXELIZED_VMAP_CHUNK,
    }
    assert mgh.nautilus_settings(variant) == {"n_batch": 20}


def test_the_mge_nautilus_legs_keep_n_batch_100():
    """Control: the N = 40 legs are unchanged (the chunk test above would fail for them)."""
    _, kwargs = mgh.make_search(
        _RecordingAF(),
        mgh.LEGS["a100_nautilus_live500"],
        path_prefix="p",
        seed=1,
        pilot_max_calls=None,
    )
    assert kwargs["n_batch"] == 100 == mgh.nautilus_settings("mge")["n_batch"]
    assert mgh.NAUTILUS_SETTINGS == {"n_batch": 100}


# ---------------------------------------------------------------------------
# The model: the N = 40 lenses and shear, one pixelized source
# ---------------------------------------------------------------------------


def _model(variant):
    pytest.importorskip("autolens")
    return mgh.build_model_realistic(variant)


def _priors(model):
    names = [mgh.posterior_path_of(n) for n in model.all_names]
    return dict(zip(names, [p for _, p in model.prior_tuples_ordered_by_id]))


@pytest.mark.parametrize("variant", PIXELIZED)
def test_the_pixelized_model_has_the_profiled_prior_count_and_one_source(variant):
    model = _model(variant)
    assert model.prior_count == mgh.FREE_PARAMETERS_BY_VARIANT[variant] == N[variant]
    assert hasattr(model.galaxies, "source")
    assert not hasattr(model.galaxies, "source_0") and not hasattr(model.galaxies, "source_1")
    assert mgh.model_id(model) == mgh.model_id(mgh.build_model_realistic(variant))
    assert mgh.model_id(model) != mgh.model_id(mgh.build_model_realistic("mge"))


@pytest.mark.parametrize("variant", PIXELIZED)
def test_the_lens_and_shear_priors_are_the_n40_models(variant):
    """build_model_realistic priors unchanged (human decision on #544)."""
    mge = {k: v for k, v in _priors(_model("mge")).items() if ".source_" not in k}
    pix = {k: v for k, v in _priors(_model(variant)).items() if ".pixelization." not in k}
    assert set(mge) == set(pix) and len(pix) == 32

    def describe(prior):
        return (type(prior).__name__,) + tuple(
            getattr(prior, f, None) for f in ("mean", "sigma", "lower_limit", "upper_limit")
        )

    assert {k: describe(v) for k, v in mge.items()} == {k: describe(v) for k, v in pix.items()}


def test_the_hyperparameter_priors_are_the_production_priors():
    delaunay = _priors(_model("delaunay"))
    reg = "galaxies.source.pixelization.regularization."
    for name, (kind, lower, upper) in mgh.ADAPT_SPLIT_PRIORS.items():
        prior = delaunay[reg + name]
        assert type(prior).__name__ == f"{kind}Prior"
        assert (prior.lower_limit, prior.upper_limit) == (lower, upper)
    rectangular = _priors(_model("rectangular"))
    mesh = "galaxies.source.pixelization.mesh."
    for name, (kind, lower, upper) in mgh.RECT_WEIGHT_PRIORS.items():
        prior = rectangular[mesh + name]
        assert type(prior).__name__ == f"{kind}Prior"
        assert (prior.lower_limit, prior.upper_limit) == (lower, upper)
    assert {k for k in rectangular if ".pixelization." in k} == {
        mesh + "weight_power",
        mesh + "weight_floor",
        reg + "inner_coefficient",
        reg + "outer_coefficient",
        reg + "signal_scale",
    }


def test_the_meshes_are_the_profiled_presets():
    al = pytest.importorskip("autolens")
    delaunay = mgh.pixelization_model("delaunay")
    assert isinstance(delaunay.mesh, al.mesh.Delaunay)
    assert (delaunay.mesh.pixels, delaunay.mesh.zeroed_pixels) == (1280, 30)
    rectangular = mgh.pixelization_model("rectangular")
    assert rectangular.mesh.cls is al.mesh.RectangularBilinearAdaptImage
    assert tuple(rectangular.mesh.shape) == (35, 35)


# ---------------------------------------------------------------------------
# rectangular_rtu: the rectangular setup with the smooth kernel-CDF mesh (human 2026-12-07)
# ---------------------------------------------------------------------------


def test_rectangular_rtu_is_the_rectangular_model_with_only_the_mesh_class_swapped():
    al = pytest.importorskip("autolens")
    rect, rtu = _model("rectangular"), _model("rectangular_rtu")
    assert rtu.prior_count == mgh.FREE_PARAMETERS_BY_VARIANT["rectangular_rtu"] == 37
    assert rect.prior_count == rtu.prior_count

    def describe(prior):
        return (type(prior).__name__,) + tuple(
            getattr(prior, f, None) for f in ("mean", "sigma", "lower_limit", "upper_limit")
        )

    assert {k: describe(v) for k, v in _priors(rect).items()} == {
        k: describe(v) for k, v in _priors(rtu).items()
    }
    mesh = mgh.pixelization_model("rectangular_rtu").mesh
    assert mesh.cls is al.mesh.RectangularRTUAdaptImage
    assert tuple(mesh.shape) == (35, 35)
    # The kernel stays at its defaults and is not free.
    assert mesh.bandwidth is None and mesh.n_knots is None
    assert mgh.model_id(rtu) != mgh.model_id(rect)


def test_rectangular_rtu_takes_the_rectangular_draw_0_and_has_no_sampler_legs():
    assert (
        mgh.REFERENCE_HYPERPARAMETERS["rectangular_rtu"]
        == (mgh.REFERENCE_HYPERPARAMETERS["rectangular"])
    )
    assert mgh.VARIANT_LEGS["rectangular_rtu"] == ()
    assert "rectangular_rtu" not in mgh.PIXELIZED_REFERENCE_LEGS
    assert mgh.PIXELIZED == mgh.SAMPLED_PIXELIZED + ("rectangular_rtu",)
    with pytest.raises(SystemExit):
        mgh.parse_args(["--leg", "a100_nss_live500"], "nss", "rectangular_rtu")
    assert not (ROOT / "scripts/multi_galaxy_hard/rectangular_rtu").exists()


def test_the_probe_accepts_rectangular_rtu_and_defaults_to_the_sampled_pair():
    text = (ROOT / "scripts/multi_galaxy_hard/probes/gradient_fd.py").read_text()
    assert "choices=mgh.PIXELIZED" in text
    assert "args.variant or list(mgh.SAMPLED_PIXELIZED)" in text
    submit = (SUBMITS / "submit_multi_galaxy_hard_pixelized_grad_probe_jax_gpu_dense").read_text()
    assert '${PROBE_VARIANT:+--variant "$PROBE_VARIANT"}' in submit


@pytest.mark.parametrize("variant", PIXELIZED)
def test_the_hyperparameter_truth_is_the_profiled_draw_0(variant):
    model = _model(variant)
    truths = mgh.truths_from(model, variant)
    for path, value in mgh.REFERENCE_HYPERPARAMETERS[variant].items():
        assert truths[path] == value
    assert len(truths) == N[variant]


def test_the_hyperparameter_truth_is_per_variant():
    """Control: the two variants share regularization paths with different reference values."""
    path = "galaxies.source.pixelization.regularization.inner_coefficient"
    assert mgh.truth_value(path, "delaunay") != mgh.truth_value(path, "rectangular")


# ---------------------------------------------------------------------------
# Catalogue and exporter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", PIXELIZED)
def test_a_pixelized_row_binds_to_its_own_setup(tmp_path, variant):
    assert ("multi_galaxy_hard", variant, "hst") in {
        (d, v, i) for d, v, i, _ in inference_catalogue.REFERENCE_SETUPS
    }
    for name in mgh.VARIANT_LEGS[variant]:
        leg = mgh.LEGS[name]
        row = _row(name)
        row.update(
            target=mgh.target_id(1, variant),
            variant=variant,
            likelihood={"dataset_type": "multi_galaxy_hard", "variant": variant},
        )
        path = mgh.results_path(tmp_path, leg, leg.config_name, 1, variant)
        put(tmp_path, row, path.relative_to(tmp_path / "results").as_posix())
    doc = summary.build_catalogue(feed(tmp_path), tmp_path)
    setup = f"multi_galaxy_hard/{variant}/hst"
    assert {r["setup_id"] for r in doc["records"]} == {setup}
    assert len(doc["records"]) == 4
    assert doc["coverage"]["excluded"] == []


# ---------------------------------------------------------------------------
# The submits and the leaves
# ---------------------------------------------------------------------------

SUBMITS = ROOT / "hpc" / "batch_gpu"


def _array(text, name):
    return re.search(rf"^{name}=\((.*?)\)", text, re.M | re.S).group(1).split()


@pytest.mark.parametrize(
    "submit, sampler, throttle",
    [
        ("submit_multi_galaxy_hard_pixelized_nautilus_jax_gpu_dense", "nautilus", "0-3%1"),
        ("submit_multi_galaxy_hard_pixelized_nss_jax_gpu_dense", "nss", "0-3%2"),
    ],
)
def test_the_sampler_submits_run_every_pixelized_leg_once_on_the_a100(submit, sampler, throttle):
    text = (SUBMITS / submit).read_text()
    tasks = list(zip(_array(text, "VARIANTS"), _array(text, "LEGS")))
    expected = {
        (variant, name)
        for variant in PIXELIZED
        for name in mgh.VARIANT_LEGS[variant]
        if mgh.LEGS[name].sampler == sampler
    }
    assert len(tasks) == len(set(tasks)) == 4 and set(tasks) == expected
    for line in (
        "#SBATCH --partition=gpu",
        "#SBATCH --gres=gpu:1",
        "#SBATCH --mem=64gb",
        "#SBATCH --time=16:00:00",
        f"#SBATCH --array={throttle}",
    ):
        assert line in text, line
    for variant in PIXELIZED:
        assert f"scripts/multi_galaxy_hard/{variant}/samplers/{sampler}.py --leg $LEG" in text


def test_the_throttles_hold_at_most_three_a100s():
    """%1 Nautilus + %2 af.NSS; the probe runs before Nautilus (afterany)."""
    throttles = []
    for submit in ("nautilus", "nss"):
        text = (SUBMITS / f"submit_multi_galaxy_hard_pixelized_{submit}_jax_gpu_dense").read_text()
        throttles.append(int(re.search(r"^#SBATCH --array=0-3%(\d)", text, re.M).group(1)))
    assert sum(throttles) <= 3


def _nss_python_line(environ, variant="delaunay"):
    text = (SUBMITS / "submit_multi_galaxy_hard_pixelized_nss_jax_gpu_dense").read_text()
    (line,) = [
        ln.split(") ", 1)[1].rstrip(" ;")
        for ln in text.splitlines()
        if ln.strip().startswith(f"{variant}) python3 scripts/")
    ]
    script = f'LEG=a100_nss_live500; set -- {line}; echo "$@"'
    env = {"PATH": "/usr/bin:/bin", **environ}
    return subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, check=True
    ).stdout.strip()


def test_the_nss_submit_passes_resume_through_extra_args():
    base = "python3 scripts/multi_galaxy_hard/delaunay/samplers/nss.py --leg a100_nss_live500"
    assert _nss_python_line({}) == base
    assert _nss_python_line({"EXTRA_ARGS": "--resume"}) == base + " --resume"


def test_the_probe_submit_is_one_short_a100_job():
    text = (SUBMITS / "submit_multi_galaxy_hard_pixelized_grad_probe_jax_gpu_dense").read_text()
    assert "#SBATCH --gres=gpu:1" in text and "#SBATCH --time=1:00:00" in text
    assert "--array" not in text
    assert "scripts/multi_galaxy_hard/probes/gradient_fd.py" in text


@pytest.mark.parametrize("variant", PIXELIZED)
@pytest.mark.parametrize("sampler", ("nautilus", "nss"))
def test_the_leaf_runs_its_variant_and_sampler(variant, sampler):
    text = (ROOT / f"scripts/multi_galaxy_hard/{variant}/samplers/{sampler}.py").read_text()
    assert f'run_search(sampler="{sampler}", variant="{variant}")' in text


# ---------------------------------------------------------------------------
# The gradient probe's verdict logic
# ---------------------------------------------------------------------------


def _probe_module():
    import importlib.util

    path = ROOT / "scripts/multi_galaxy_hard/probes/gradient_fd.py"
    spec = importlib.util.spec_from_file_location("gradient_fd", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_probe_sweeps_1e_8_to_1e_6():
    probe = _probe_module()
    assert probe.REL_STEPS[0] == 1e-8 and probe.REL_STEPS[-1] == 1e-6
    assert list(probe.REL_STEPS) == sorted(probe.REL_STEPS)


def test_a_smooth_surface_has_a_plateau_that_agrees_with_autodiff():
    probe = _probe_module()
    verdict = probe.judge(2.0, [2.0 + 1e-9, 2.0, 2.0 - 1e-9, 2.0, 2.0])
    assert verdict["plateau"] and verdict["agrees"]


def test_branch_flips_give_no_plateau_and_a_wrong_gradient_never_agrees():
    """Controls: step-dependent FD (branch flips) has no plateau; a plateau away from the
    autodiff value is a wrong gradient, not agreement."""
    probe = _probe_module()
    flips = probe.judge(2.0, [37.0, -12.0, 5.0, 0.3, 2.9])
    assert not flips["plateau"] and not flips["agrees"]
    wrong = probe.judge(2.0, [3.0, 3.0, 3.0, 3.0, 3.0])
    assert wrong["plateau"] and not wrong["agrees"]
