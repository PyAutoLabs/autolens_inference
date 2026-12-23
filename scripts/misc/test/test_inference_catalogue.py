"""Catalogue migration witnesses without scientific execution."""

from .test_inference_summary import ROOT, feed, put, summary


def test_real_migration_preserves_records_and_archive():
    old = feed(ROOT)
    new = summary.build_catalogue(old, ROOT)
    assert new["version"] == 2
    assert [
        (r["id"], r["parent_run_id"], r["archived"], r["evidence_paths"]) for r in new["records"]
    ] == [(r["id"], r["parent_run_id"], r["archived"], r["evidence_paths"]) for r in old["records"]]
    # Every committed likelihood: the 2026.10.17.1 imaging rows, the point-source searches,
    # the phase-4 validation rows of each family (likelihood-lifecycle 4e) and the N = 40
    # multi_galaxy_hard sampler rows (autolens_profiling#540) with its pixelized pair (#544).
    assert {r["setup_id"] for r in new["records"] if r["setup_id"]} == {
        "cluster/image_plane/simple",
        "cluster/source_plane/simple",
        "group/delaunay/euclid",
        "group/mge/euclid",
        "group/rectangular/euclid",
        "imaging/delaunay/hst",
        "imaging/delaunay_nn/hst",
        "imaging/mge/hst",
        "imaging/rectangular/hst",
        "interferometer/delaunay/sma",
        "interferometer/mge/sma",
        "interferometer/rectangular/sma",
        "multi_dataset/delaunay/hst",
        "multi_galaxy/delaunay/hst",
        "multi_galaxy/mge/hst",
        "multi_galaxy/rectangular/hst",
        "multi_galaxy_hard/delaunay/hst",
        "multi_galaxy_hard/mge/hst",
        "multi_galaxy_hard/rectangular/hst",
        "point_source/simple/simple",
        "point_source_image/image_plane/simple",
        "weak/isothermal/simple",
    }
    # The committed prepared/ manifests either resolve to a known setup or are
    # listed as excluded; none is silently dropped.
    known = {s["id"] for s in new["setups"]}
    assert all(m["setup_id"] in known for m in new["prepared_problems"])
    excluded = {e["path"] for e in new["coverage"]["excluded"]}
    manifests = {m.relative_to(ROOT).as_posix() for m in (ROOT / "prepared").rglob("manifest.json")}
    assert len(new["prepared_problems"]) + len(manifests & excluded) == len(manifests)
    # Initialization is "unknown" unless the row itself declares it.
    assert all(r["initialization"]["mode"] in ("unknown", "cold") for r in new["records"])
    assert all(s["reference_record_id"] is None for s in new["setups"])


def test_unmapped_history_has_no_fabricated_problem(tmp_path):
    put(
        tmp_path,
        {
            "schema_version": 1,
            "dataset_class": "imaging",
            "instrument": "hst",
            "variant": "unidentified",
        },
    )
    new = summary.build_catalogue(feed(tmp_path), tmp_path)
    row = new["records"][0]
    assert row["setup_id"] is None and row["setup_id_reason"]
    assert row["problem_id"] is None and row["problem_id_reason"]
    assert row["timings"]["preparation_s"] is None
    assert row["work"]["gradient_evaluations"] is None


def test_bad_manifest_visible(tmp_path):
    import json

    p = tmp_path / "prepared/problem/manifest.json"
    p.parent.mkdir(parents=True)
    p.write_text(
        json.dumps(
            {"schema": "prepared-inference-problem", "version": 1, "dataset_id": "fabricated"}
        )
    )
    new = summary.build_catalogue(feed(tmp_path), tmp_path)
    assert not new["prepared_problems"]
    assert new["coverage"]["excluded"][0]["path"] == "prepared/problem/manifest.json"


def test_prepared_baseline_binds_exact_identity(tmp_path):
    import hashlib
    import json

    name = "slam/imaging/hst/slam_base/local/stages_seed0.json"
    put(
        tmp_path,
        {
            "schema_version": 2,
            "dataset_class": "imaging",
            "instrument": "hst",
            "variant": "slam_base",
            "stages": [{"name": "mass_total[1]", "completed": True}],
        },
        name,
    )
    rid = "results/" + name + "#stage-" + hashlib.sha256(b"mass_total[1]").hexdigest()[:16]
    manifest = dict(
        schema="prepared-inference-problem",
        version=1,
        id="prepared-" + "c" * 64,
        setup_id="imaging/rectangular/hst",
        dataset_id="sha256:" + "a" * 64,
        model_id="sha256:" + "b" * 64,
        priors_id="sha256:" + "c" * 64,
        stage="mass_total[1]",
        baseline_record_id=rid,
        artifacts=[],
        baseline_evidence={"max_log_likelihood": 12.0, "max_likelihood_parameters": {"x": 1.0}},
    )
    path = tmp_path / "prepared/example/manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest))
    doc = summary.build_catalogue(feed(tmp_path), tmp_path)
    assert len(doc["prepared_problems"]) == 1
    stage = next(r for r in doc["records"] if r["id"] == rid)
    assert stage["dataset"]["id"] == manifest["dataset_id"]
    assert stage["problem_id"] == manifest["id"]
    assert stage["scientific"]["acceptance"] == "not_assessed"
    assert stage["initialization"]["mode"] == "unknown"
    assert stage["diagnostics"]["values"]["max_log_likelihood"] == 12.0


def test_new_clock_labels_do_not_rewrite_historical_records(tmp_path):
    put(tmp_path, {"schema_version": 2, "total_wall_s": 1}, "searches/a.json")
    put(
        tmp_path,
        {
            "schema_version": 2,
            "total_wall_s": 2,
            "timing_definitions": {"total_s": "Experiment segment fit only"},
        },
        "searches/b.json",
    )
    old = feed(tmp_path)
    original = old["records"][0]["timings"]["definitions"]["total_s"]
    new = summary.build_catalogue(old, tmp_path)
    assert new["records"][0]["timings"]["definitions"]["total_s"] == original
    assert new["records"][1]["timings"]["definitions"]["total_s"] == "Experiment segment fit only"
    assert old["records"][1]["timings"]["definitions"]["total_s"] == original
    assert summary.DEFINITIONS["total_s"] == original


def test_portable_export_survives_missing_local_output(tmp_path, monkeypatch):
    import hashlib
    import shutil
    from pathlib import Path
    from types import SimpleNamespace

    from experiments import prepared

    from .test_prepared import Model

    monkeypatch.setattr(prepared, "revision", lambda _: "a" * 40)
    name = "slam/imaging/hst/slam_base/local/stages_seed0.json"
    rid = "results/" + name + "#stage-" + hashlib.sha256(b"mass_total[1]").hexdigest()[:16]
    put(
        tmp_path,
        {
            "schema_version": 2,
            "dataset_class": "imaging",
            "instrument": "hst",
            "variant": "slam_base",
            "stages": [{"name": "mass_total[1]", "completed": True}],
        },
        name,
    )
    local = prepared.export_problem(
        tmp_path,
        Path("output/autolens/prepared/test"),
        Model(),
        SimpleNamespace(dataset={"data": [1]}),
        setup_id="imaging/rectangular/hst",
        baseline_record_id=rid,
        controls={"backend": "numba_cpu"},
        preparation_s=1,
        dependency_revisions={"PyAutoFit": "a" * 40},
    )
    identity = prepared.verify_manifest(tmp_path, local)["id"]
    with_local = summary.build_catalogue(feed(tmp_path), tmp_path)
    assert len(with_local["prepared_problems"]) == 1
    assert not with_local["coverage"]["excluded"]
    shutil.rmtree(tmp_path / "output")
    portable = summary.build_catalogue(feed(tmp_path), tmp_path)
    assert portable["prepared_problems"][0]["id"] == identity
    assert next(r for r in portable["records"] if r["id"] == rid)["problem_id"] == identity
    assert not portable["coverage"]["excluded"]


def test_wave_1_experiment_rows_are_catalogued_under_their_problem_without_ranking(tmp_path):
    """Wave-1 rows (results/misc/experiments/<run id>.json) keep their problem identity."""
    import sys

    sys.path.insert(0, str(ROOT / "scripts/misc"))
    from experiments import wave

    arms = wave.arms()[:2]
    for a, status in zip(arms, ("complete", "failed: RuntimeError: x")):
        put(
            tmp_path,
            {
                "schema_version": 2,
                "dataset_class": "imaging",
                "instrument": "hst",
                "variant": a.variant,
                "pipeline": "slam",
                "sampler": a.sampler,
                "seed": a.seed,
                "setup_id": "imaging/rectangular/hst",
                "problem_id": "prepared-" + "c" * 64,
                "experiment_protocol": "frozen-mass-total-v1",
                "status": status,
                "completed": status == "complete",
                "total_wall_s": 3.0,
            },
            f"misc/experiments/{a.run_id('hpc_a100_jax_gpu_dense_fp64')}.json",
        )
    new = summary.build_catalogue(feed(tmp_path), tmp_path)
    assert not new["coverage"]["excluded"]
    rows = {r["sampler"]: r for r in new["records"]}
    assert set(rows) == {"nautilus", "emcee"}
    for r in rows.values():
        # No published manifest for the named problem: the reference is
        # withheld with a reason, never left dangling.
        assert r["problem_id"] is None
        assert "prepared-" + "c" * 64 in r["problem_id_reason"]
        assert r["setup_id"] == "imaging/rectangular/hst"
        assert r["comparison"]["group"] is None
    assert rows["emcee"]["execution"]["status"].startswith("failed")
    assert new["comparison_policy"]["ranking"] == "none" and new["comparisons"] == []


def _families():
    """Every validation ``Family`` the slam drivers define, by module attribute."""
    import importlib
    import sys

    for path in (str(ROOT), str(ROOT / "scripts" / "misc")):
        if path not in sys.path:
            sys.path.insert(0, path)
    core = importlib.import_module("slam._core")
    names = (
        "_point",
        "_cluster",
        "_weak",
        "_datacube",
        "_group",
        "_multi_galaxy",
        "_multi_dataset",
        "_multi_dataset_joint",
        "_multi_dataset_joint_colour",
        "_imaging_mge",
        "_interferometer",
    )
    found = []
    for name in names:
        module = importlib.import_module(f"slam.{name}")
        found += [v for v in vars(module).values() if isinstance(v, core.Family)]
    return found


def test_reference_setup_family_is_the_dataset_class_its_records_carry():
    """A setup's ``dataset_family`` must be the class its records are filed under.

    PyAutoInsight rejects a record whose ``dataset.class`` differs from its setup's
    ``dataset_family``; records carry ``Family.data_class`` (the dataset directory),
    which is not the likelihood's ``dataset_type`` for point-source image or datacube
    families (autolens_inference#61).
    """
    from inference_catalogue import REFERENCE_SETUPS

    built = {s["id"]: s for s in summary.build_catalogue(feed(ROOT), ROOT)["setups"]}
    families = _families()
    checked = set()
    for dataset_type, variant, instrument, _ in REFERENCE_SETUPS:
        setup = built[f"{dataset_type}/{variant}/{instrument}"]
        for family in families:
            if (family.dataset_type, family.likelihood_variant) == (dataset_type, variant):
                assert setup["dataset_family"] == family.data_class, setup["id"]
                checked.add(dataset_type)
    # Both families whose class differs from their likelihood type are covered.
    assert {"point_source_image", "datacube"} <= checked


def test_every_catalogued_record_matches_its_setup_dataset_family():
    """Insight's rule (``insight/catalogue.py``), applied to the real catalogue."""
    new = summary.build_catalogue(feed(ROOT), ROOT)
    setups = {s["id"]: s for s in new["setups"]}
    bad = [
        (r["id"], r["dataset"]["class"], setups[r["setup_id"]]["dataset_family"])
        for r in new["records"]
        if r.get("setup_id") in setups
        and isinstance(r.get("dataset"), dict)
        and r["dataset"].get("class") != setups[r["setup_id"]]["dataset_family"]
    ]
    assert bad == []
