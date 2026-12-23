"""Project-owned v2 setup bindings; historical unknowns remain explicit."""

import copy
import json
import re
from pathlib import PurePosixPath

SETUPS = (
    ("imaging/rectangular/hst", "HST rectangular SLaM", "imaging", "rectangular", "hst"),
    ("imaging/delaunay/hst", "HST Delaunay SLaM", "imaging", "delaunay", "hst"),
    ("point_source/simple/simple", "Simple point source", "point_source", "simple", "simple"),
)

#: The phase-4 reference setups (likelihood-lifecycle 4c, human ruling 2026-11-02:
#: one reference instrument per likelihood): ``(dataset_type, variant, instrument,
#: label)``. Appended after the setups above so their order, and every id already
#: published, is unchanged.
REFERENCE_SETUPS = (
    ("imaging", "mge", "hst", "HST MGE SLaM"),
    ("imaging", "delaunay_nn", "hst", "HST DelaunayNN SLaM"),
    ("interferometer", "rectangular", "sma", "SMA rectangular SLaM"),
    ("interferometer", "delaunay", "sma", "SMA Delaunay SLaM"),
    ("interferometer", "mge", "sma", "SMA MGE SLaM"),
    ("datacube", "delaunay", "sma", "SMA Delaunay datacube"),
    ("group", "rectangular", "euclid", "Euclid rectangular group SLaM"),
    ("group", "delaunay", "euclid", "Euclid Delaunay group SLaM"),
    ("group", "mge", "euclid", "Euclid MGE group SLaM"),
    ("multi_galaxy", "rectangular", "hst", "HST rectangular multi-galaxy SLaM"),
    ("multi_galaxy", "delaunay", "hst", "HST Delaunay multi-galaxy SLaM"),
    ("multi_galaxy", "mge", "hst", "HST MGE multi-galaxy SLaM"),
    ("multi_dataset", "delaunay", "hst", "HST Delaunay multi-dataset SLaM"),
    ("point_source_image", "image_plane", "simple", "Simple point source, image plane"),
    ("cluster", "source_plane", "simple", "Simple cluster, source plane"),
    ("cluster", "image_plane", "simple", "Simple cluster, image plane"),
    ("weak", "isothermal", "simple", "Simple weak lensing, isothermal"),
    # autolens_profiling#540 phase 3: the N = 40 cell as a single-search sampler setup.
    ("multi_galaxy_hard", "mge", "hst", "HST MGE multi-galaxy hard (N=40) search"),
    # autolens_profiling#544 phase 2: the pixelized pair on the same dataset.
    ("multi_galaxy_hard", "delaunay", "hst", "HST Delaunay multi-galaxy hard (N=35) search"),
    ("multi_galaxy_hard", "rectangular", "hst", "HST rectangular multi-galaxy hard (N=37) search"),
    # autolens_inference#91: one joint inversion of four exposures (joint-inversion 4c).
    ("multi_dataset", "delaunay_joint", "euclid", "Euclid Delaunay joint multi-dataset SLaM"),
    # autolens_inference#93: two bands linked by a colour regularization (joint-inversion 8c).
    (
        "multi_dataset",
        "delaunay_joint_colour",
        "hst_f160w",
        "HST F814W + F160W Delaunay joint multi-wavelength SLaM",
    ),
)
#: ``dataset_type`` -> the dataset class its records carry (``Family.data_class``: the
#: ``dataset/<class>/`` directory), where the two differ. A setup's ``dataset_family`` is
#: that class, as for the published ``point_source/simple/simple`` setup, because
#: PyAutoInsight checks every record's ``dataset.class`` against its setup's
#: ``dataset_family`` (autolens_inference#61). Setup ids keep the ``dataset_type``.
DATASET_CLASS = {
    "point_source_image": "point_source",
    "datacube": "interferometer",
}

WORK = (
    "likelihood_evaluations",
    "gradient_evaluations",
    "iterations",
    "retained_samples",
    "effective_sample_size",
)


#: ``(dataset_type, likelihood variant)`` -> the stable family id prefix. The
#: point-source family keeps the id it was published under.
#: Every other family's id is its likelihood, ``<dataset_type>/<variant>``.
FAMILIES = {
    ("imaging", "rectangular"): "imaging/rectangular",
    ("imaging", "delaunay"): "imaging/delaunay",
    ("point_source_source", "source_plane"): "point_source/simple",
    **{(d, v): f"{d}/{v}" for d, v, _, _ in REFERENCE_SETUPS},
}
IMAGING_INSTRUMENTS = ("hst", "euclid", "jwst", "jwst_lw", "ao")
#: The model variant of the fixed single-search comparison problems (autolens_inference#81).
FIXED_MODEL_VARIANT = "fixed"

#: The instruments a family's rows bind to, beyond the imaging presets: its phase-4
#: reference instrument. A row at any other instrument stays unbound (with its reason).
FAMILY_INSTRUMENTS = {
    "point_source/simple": ("simple",),
    **{f"{d}/{v}": (i,) for d, v, i, _ in REFERENCE_SETUPS if d != "imaging"},
}


def setup_id(row):
    """The stable family id, from the record's resolved ``likelihood`` and
    instrument (the exporter derives both from the config table and the run
    variant; no path or id heuristic)."""
    likelihood = row.get("likelihood") or {}
    instrument = row["dataset"]["instrument"]
    family = FAMILIES.get((likelihood.get("dataset_type"), likelihood.get("variant")))
    if family is None:
        return None
    if family.startswith("imaging/"):
        if instrument not in IMAGING_INSTRUMENTS:
            return None
        # An imaging row binds as a SLaM chain, or as a fixed single-search problem
        # (``searches._fixed_problem``, autolens_inference#81): never any other search.
        fixed = row["pipeline"] == "search" and row.get("model_variant") == FIXED_MODEL_VARIANT
        if row["pipeline"] != "slam" and not fixed:
            return None
        return f"{family}/{instrument}"
    return f"{family}/{instrument}" if instrument in FAMILY_INSTRUMENTS[family] else None


MIGRATION_MAP = "catalogue/migration_2026_10.json"


def _migrated_ids(root, records):
    """``{old record id: new record id}`` through the committed path migration map."""
    path = root / MIGRATION_MAP
    if not path.exists():
        return {}
    old_of = {new: old for old, new in json.loads(path.read_text())["moves"].items()}
    result = {}
    for record_id in records:
        new_path, sep, fragment = record_id.partition("#")
        if new_path in old_of:
            result[old_of[new_path] + sep + fragment] = record_id
    return result


def build_catalogue(summary, root):
    doc = copy.deepcopy(summary)
    doc["version"] = 2
    doc["setups"] = [
        dict(
            id=i,
            label=label,
            dataset_family=d,
            model_family=m,
            instrument=inst,
            reference_record_id=None,
            reference_record_id_reason="No explicitly accepted current baseline with frozen model/prior identities",
        )
        for i, label, d, m, inst in SETUPS
    ]
    # Instruments remain columns under stable family IDs, including empty
    # supported presets; no evidence or baseline is inferred from a preset.
    for instrument in ("euclid", "jwst", "jwst_lw", "ao"):
        for family in ("rectangular", "delaunay"):
            doc["setups"].append(
                dict(
                    id=f"imaging/{family}/{instrument}",
                    label=f"{instrument.upper()} {family} SLaM",
                    dataset_family="imaging",
                    model_family=family,
                    instrument=instrument,
                    reference_record_id=None,
                    reference_record_id_reason="No explicitly accepted current baseline with frozen model/prior identities",
                )
            )
    for dataset_type, variant, instrument, label in REFERENCE_SETUPS:
        doc["setups"].append(
            dict(
                id=f"{dataset_type}/{variant}/{instrument}",
                label=label,
                dataset_family=DATASET_CLASS.get(dataset_type, dataset_type),
                model_family=variant,
                instrument=instrument,
                reference_record_id=None,
                reference_record_id_reason="No explicitly accepted current baseline with frozen model/prior identities",
            )
        )
    doc["prepared_problems"] = []
    for row in doc["records"]:
        row["setup_id"] = setup_id(row)
        if row["setup_id"] is None:
            row["setup_id_reason"] = "Historical result does not identify a supported setup"
        for key in ("problem_id", "experiment_protocol"):
            row[key] = None
            row[key + "_reason"] = "Exact prepared scientific identity/protocol not recorded"
        row["initialization"] = dict(
            mode="unknown",
            recipe="Historical sampler initialization was not recorded",
            sources=[],
            reason="No pinned sampler start or checkpoint provenance",
        )
        row["environment"] = dict(
            hardware_id=None,
            hardware_id_reason="Resource/concurrency identity not recorded",
            compilation="unknown",
            compilation_reason="Separate compile probe does not establish fit compilation state",
            cache="unknown",
            cache_reason="Cache state not recorded",
        )
        for key in ("preparation_s", "initialization_s"):
            row["timings"][key] = None
            row["timings"][key + "_reason"] = "Not measured separately"
            row["timings"]["definitions"][key] = (
                "Not measured separately; inclusion in fit/sampling clocks and resumed segment scope unknown; never inferred or summed"
            )
        row["work"] = {
            "definitions": {
                k: "Not recorded with warmup/burn-in and aggregation scope; no conversion from sampler iterations"
                for k in WORK
            }
        }
        for key in WORK:
            row["work"][key] = None
            row["work"][key + "_reason"] = "Work count/estimator scope not recorded"
    # New measurements declare conditions explicitly. Never reconstruct them
    # from legacy flags, the presence of compile timings, or current defaults.
    for row in doc["records"]:
        source = json.loads((root / row["evidence_paths"][0]).read_text())
        if row["parent_run_id"]:
            source = {**source, **next(s for s in source["stages"] if s["name"] == row["stage"])}
        for key in (
            "setup_id",
            "problem_id",
            "experiment_protocol",
            "initialization",
            "environment",
            "work",
        ):
            if key in source:
                row[key] = copy.deepcopy(source[key])
                if source[key] is not None:
                    row.pop(key + "_reason", None)
        for key in ("preparation_s", "initialization_s"):
            if key in source:
                row["timings"][key] = source[key]
                if source[key] is not None:
                    row["timings"].pop(key + "_reason", None)
                    if key == "preparation_s":
                        row["timings"]["definitions"][key] = (
                            "Elapsed prerequisite SLaM stage fits and mass model construction after dataset setup; excludes mass fit and prepared export; shared prerequisite cost excluded from total_s; never sum across experiment rows"
                        )
                elif source.get(key + "_reason"):
                    row["timings"][key + "_reason"] = source[key + "_reason"]
        if source.get("timing_definitions"):
            row["timings"]["definitions"].update(source["timing_definitions"])
    records = {r["id"]: r for r in doc["records"]}
    # Manifests written before the 2026-10 layout move name the old row paths;
    # the committed migration map resolves them without editing the manifests.
    for old_id, new_id in _migrated_ids(root, records).items():
        records.setdefault(old_id, records[new_id])
    known = {s["id"] for s in doc["setups"]}
    seen = {}
    for directory in (root / "prepared", root / "output/autolens/prepared"):
        for path in sorted(directory.rglob("manifest.json")):
            try:
                manifest = json.loads(path.read_text())
                if (
                    manifest.get("schema") != "prepared-inference-problem"
                    or manifest.get("version") != 1
                ):
                    raise ValueError("unsupported prepared manifest")
                for key in ("dataset_id", "model_id", "priors_id"):
                    if not re.fullmatch(r"sha256:[0-9a-f]{64}", manifest.get(key, "")):
                        raise ValueError("prepared exact identity missing or invalid")
                for artifact in manifest.get("artifacts", []):
                    artifact_path = artifact.get("path", "")
                    if (
                        not artifact_path
                        or PurePosixPath(artifact_path).is_absolute()
                        or any(p in ("", ".", "..") for p in artifact_path.split("/"))
                        or "\\" in artifact_path
                        or ":" in artifact_path
                    ):
                        raise ValueError("unsafe prepared artifact path")
                    if not re.fullmatch(
                        r"[0-9a-f]{64}", artifact.get("sha256", "")
                    ) or not re.fullmatch(r"[0-9a-f]{40}", artifact.get("revision", "")):
                        raise ValueError("unpinned prepared artifact")
                    source = records.get(artifact.get("record_id"))
                    if (
                        not artifact.get("kind")
                        or source is None
                        or source["setup_id"] != manifest.get("setup_id")
                    ):
                        raise ValueError("prepared artifact source does not resolve in setup")
                baseline = records.get(manifest.get("baseline_record_id"))
                if (
                    baseline is None
                    or manifest.get("setup_id") not in known
                    or baseline["setup_id"] != manifest["setup_id"]
                    or baseline["stage"] != manifest.get("stage")
                ):
                    raise ValueError("prepared baseline/setup/stage does not resolve")
                if manifest["id"] in seen:
                    if manifest != seen[manifest["id"]]:
                        raise ValueError("conflicting prepared problem manifests")
                    continue
                problem = {
                    k: manifest[k]
                    for k in (
                        "id",
                        "setup_id",
                        "dataset_id",
                        "model_id",
                        "priors_id",
                        "stage",
                        "baseline_record_id",
                        "artifacts",
                    )
                }
                # Publish the current record ids: a manifest written before the
                # 2026-10 layout move names the old paths, which consumers cannot
                # resolve. The manifest itself stays as committed evidence.
                problem["baseline_record_id"] = baseline["id"]
                problem["artifacts"] = [
                    {**artifact, "record_id": records[artifact["record_id"]]["id"]}
                    for artifact in problem["artifacts"]
                ]
                if not problem["artifacts"]:
                    problem["artifacts_reason"] = "Manifest declares no retained artifacts"
                seen[problem["id"]] = manifest
                doc["prepared_problems"].append(problem)
                baseline["problem_id"] = problem["id"]
                baseline.pop("problem_id_reason", None)
                baseline["dataset"]["id"] = problem["dataset_id"]
                baseline["unknown_reasons"].pop("dataset.id", None)
                baseline["diagnostics"]["values"].update(manifest.get("baseline_evidence") or {})
            except (ValueError, KeyError, TypeError, OSError) as exc:
                doc["coverage"]["excluded"].append(
                    dict(path=path.relative_to(root).as_posix(), reason=str(exc), status="invalid")
                )
    # Every published reference resolves: a row whose source names a prepared
    # problem without a valid published manifest keeps the name in its reason,
    # never as a dangling ``problem_id``.
    emitted = {problem["id"] for problem in doc["prepared_problems"]}
    for row in doc["records"]:
        named = row.get("problem_id")
        if named is not None and named not in emitted:
            row["problem_id"] = None
            row["problem_id_reason"] = (
                f"Source names prepared problem {named}, whose manifest is not "
                "published (or not valid) under prepared/; reference withheld"
            )
    return doc
