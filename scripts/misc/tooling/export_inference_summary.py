"""Publish the project-owned inference-summary@1 exchange; no scientific imports.

Reads all current and archived inference result JSONs, never simulator summaries.
Git dates describe publication provenance only, never measurement freshness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
from inference_catalogue import build_catalogue  # noqa: E402

from _inference_cli import (  # noqa: E402  (stdlib-only module)
    BASE_VARIANT,
    SEARCH_LAYOUT,
    parse_config_name,
    split_config_name,
    validation_layout,
)

DEFINITIONS = {
    "setup_s": "Not measured separately; unknown, not total minus sampling",
    "sampling_s": "wall_s: sampler clock from samples_info.json; includes sampler overhead",
    "total_s": "total_wall_s: elapsed search.fit call; excludes prior compile probe and dataset/model setup",
    "compile_s": "Separate likelihood warm-up probe; not added to total_s",
}
DIAGNOSTICS = (
    "log_evidence",
    "log_evidence_err",
    "log_evidence_err_note",
    "max_log_likelihood",
    "max_likelihood_parameters",
    "posterior",
    "truth_delta_sigma",
    "likelihood_evals",
    "positions_info_present",
    "inversion_applies",
    "per_call_s",
    "likelihood_share",
    "timing",
    "truths",
    "log_likelihood_at_truth",
    "ess",
    "r_hat",
    "acceptance_fraction",
)
CONFIG = (
    "config_name",
    "variant",
    "inversion",
    "priors",
    "fit_positions_cls",
    "free_parameters",
    "n_live",
    "n_batch",
    "cores",
    "use_jax",
    "test_mode",
    "mesh",
    "mesh_pixels",
    "rect_mesh",
    "memo",
    "mesh_areas_factor",
    "mesh_zeroed_pixels",
    "image_mesh",
    "image_mesh_weight_power",
    "image_mesh_weight_floor",
    "image_mesh_edge_points",
    "regularization",
    "mesh_shape",
    "stages_requested",
    "resumed",
    "lens_light_mode",
    "results_tag",
    "release_pin",
    # --stages-from (autolens_inference#31): a stage loaded from another
    # config's completed fit names that config, and the backend that fitted it.
    "stages_from",
    "shared_from_config",
    "fitted_backend",
    # Likelihood-lifecycle 4c: the visibility-space route of the setup (nufft /
    # wtilde), and the likelihood a stage evaluates (``likelihood_evaluated``,
    # null on a stage that evaluates none — see build_walltime). Written only by
    # rows of the family drivers (slam._core); absent on every older row.
    "transformer",
    "likelihood_evaluated",
)

#: The timing definition a shared stage's record carries instead of the fitted
#: one: its clocks are another config's fit, kept for the record.
SHARED_STAGE_TIMING_NOTE = (
    "Stage loaded from shared_from_config's completed fit (--stages-from), not "
    "fitted by this run; sampling_s is that fit's clock, total_s is null"
)

#: Result schema versions this exporter reads. v3 adds ``lens_light_mode``,
#: ``results_tag``, ``library_revisions``, ``release_pin`` and ``slurm_job_id``;
#: a v1/v2 pipeline row predates the light mode and is ``linear`` by definition.
SUPPORTED_SCHEMA_VERSIONS = (1, 2, 3)

#: What a pipeline row's ``lens_light_mode`` is when the field is absent.
DEFAULT_LENS_LIGHT_MODE = "linear"


#: Hosts whose name proves a RAL CPU node. An ``hpc_a100_*`` CPU-backend row is
#: relabelled ``hpc_ral_cpu`` only when its own ``host`` field matches.
RAL_CPU_HOST = re.compile(r"^euclid-ral-compute-")

#: Instruments a SLaM imaging row may bind to (the catalogue's supported presets).
IMAGING_INSTRUMENTS = ("hst", "euclid", "jwst", "jwst_lw", "ao")

PRECISIONS = {"fp64": "fp64", "mp": "mixed"}


def declared_likelihood(value):
    """``{dataset_type, variant}`` when ``value`` is a well-formed likelihood block, else None."""
    if not isinstance(value, dict):
        return None
    dataset_type, variant = value.get("dataset_type"), value.get("variant")
    if not (
        isinstance(dataset_type, str) and dataset_type and isinstance(variant, str) and variant
    ):
        return None
    return {"dataset_type": dataset_type, "variant": variant}


def _family(row, is_pipeline):
    """``rectangular`` / ``delaunay`` / ``delaunay_nn`` for an imaging SLaM row that
    declares no likelihood, from its mesh or run variant (the rows written before
    likelihood-lifecycle 4c, whose resolution this keeps exactly)."""
    mesh = row.get("mesh")
    if mesh in ("delaunay", "delaunay_nn"):
        return mesh
    if mesh == "rect":
        return "rectangular"
    variant = row.get("variant")
    if variant is None:
        # Rows written before the variant field were the base run.
        return "rectangular" if is_pipeline else None
    if not isinstance(variant, str):
        return None
    if variant.startswith((BASE_VARIANT, "rect_")):
        return "rectangular"
    if variant.startswith(("slam_delaunay_nn", "delaunay_nn_")):
        return "delaunay_nn"
    if variant.startswith(("slam_delaunay", "delaunay_")):
        return "delaunay"
    return None


def setup_fields(row, is_pipeline):
    """The additive setup fields of one record (autolens_inference#41).

    ``setup_id`` follows the Pulse grammar ``<backend>_<device>_<operator>_<precision>``
    and ``host_class`` is provenance, both resolved from the config-name table
    (``_inference_cli.split_config_name``). Every existing row is ``explicit``: its
    setup was named by flags, never chosen automatically. A config name with a
    transformer field (``..._dense_fp64_nufft``, ``..._sparse_fp64_wtilde``) carries
    it as the setup id's suffix, as the Pulse ids do; without one it is ``na``. The
    ``na`` operator (no linear inversion) is spelled the same way.

    The likelihood is the row's own declaration when it makes one (a ``likelihood``
    block ``{dataset_type, variant}`` and a ``model_variant``, written by every
    family driver of ``slam._core``). A row without one is an imaging SLaM row, or a
    search row, written before likelihood-lifecycle 4c, and keeps its old resolution:
    the mesh or run variant (:func:`_family`) or :data:`SEARCH_LAYOUT`.
    """
    reasons = {}
    config = row.get("config_name")
    setup_id = host_class = None
    resolved = dict(
        backend=None, device=None, operator=None, precision=None, transformer="na", threads=None
    )
    fields = parse_config_name(config)
    if fields is not None:
        backend, device = fields.backend.split("_")
        resolved.update(
            backend=backend,
            device=device,
            operator=fields.inversion,
            precision=PRECISIONS[fields.precision],
            transformer=fields.transformer or "na",
        )
        setup_id = f"{backend}_{device}_{fields.inversion}_{resolved['precision']}"
        if fields.transformer:
            setup_id += f"_{fields.transformer}"
        _, host_class = split_config_name(config)
        host = row.get("host")
        if host_class == "hpc_a100" and device == "cpu":
            if isinstance(host, str) and RAL_CPU_HOST.match(host):
                host_class = "hpc_ral_cpu"
            else:
                reasons["host_class"] = (
                    "hpc_a100 config prefix on a CPU backend; no recorded host proves a "
                    "RAL CPU node, so the prefix is kept"
                )
    else:
        reasons["setup_id"] = "No config name of the setup grammar recorded"
        reasons["host_class"] = "No config name of the setup grammar recorded"
    threads = (row.get("device") or {}).get("omp_num_threads")
    if isinstance(threads, str) and threads.isdigit() and int(threads) > 0:
        resolved["threads"] = int(threads)
    dataset_class = row.get("dataset_class")
    variant = row.get("variant")
    likelihood = declared_likelihood(row.get("likelihood"))
    model_variant = "default"
    if likelihood is not None:
        declared = row.get("model_variant")
        if isinstance(declared, str) and declared:
            model_variant = declared
    elif is_pipeline or row.get("pipeline") == "slam":
        family = _family(row, is_pipeline)
        if dataset_class and family:
            likelihood = {"dataset_type": dataset_class, "variant": family}
            if isinstance(variant, str):
                model_variant = validation_layout(variant)[1]
    elif (dataset_class, variant) in SEARCH_LAYOUT:
        dataset_type, likelihood_variant = SEARCH_LAYOUT[(dataset_class, variant)]
        likelihood = {"dataset_type": dataset_type, "variant": likelihood_variant}
    if likelihood is None:
        reasons["likelihood"] = "Dataset class and variant do not resolve to a likelihood"
    return {
        "setup_mode": "explicit",
        "setup_resolved": resolved,
        "setup_id": setup_id,
        "host_class": host_class,
        "model_variant": model_variant,
        "likelihood": likelihood,
    }, reasons


def safe_path(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        return False
    p = PurePosixPath(value)
    return not p.is_absolute() and all(s not in ("", ".", "..") for s in value.split("/"))


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite metric")
    if isinstance(value, dict):
        for item in value.values():
            finite(item)
    elif isinstance(value, list):
        for item in value:
            finite(item)


#: Fixed-problem rows (model_variant ``fixed``, pipeline ``search``) of this protocol
#: are the only rows an acceptance ruling can name.
FIXED_PROTOCOL = "fixed-single-search-problem-v1"

#: Human acceptance ruling of 2026-12-10 (autolens_inference#82).
_RULING_2026_12_10 = (
    "human ruling 2026-12-10 (autolens_inference#82): accepted on fit quality; truth "
    "offsets >3σ come from degenerate dPIE core/cut radii (cluster) or the dataset noise "
    "realisation (multi_galaxy lens_0 ell_comps_0, same offset in every run of both "
    "samplers), not the search"
)

#: Human acceptance ruling of 2026-12-22 (autolens_inference#83). imaging/delaunay/hst and
#: multi_dataset/delaunay/hst are deliberately not ruled: their repeat runs settle on
#: different mass solutions (ln Z spreads of 38 and 67), so they stay ``not_assessed``.
_RULING_2026_12_22 = (
    "human ruling 2026-12-22 (autolens_inference#83): accepted on fit quality; the max "
    "log likelihood reaches the truth's and the accepted runs of both samplers agree on the fit"
)

#: Declared acceptance rulings. The exporter computes no acceptance verdict: a
#: ruled setup's run is ``accepted`` only when it completed and its max log
#: likelihood reaches the log likelihood at the truth (the fit-quality criterion of
#: the ruling); every other run keeps the ``not_assessed`` block.
#: Key: (dataset_class, variant, instrument) of a fixed-problem row; any sampler, any seed.
ACCEPTANCE_RULINGS = {
    ("cluster", "image_plane", "simple"): _RULING_2026_12_10,
    ("cluster", "source_plane", "simple"): _RULING_2026_12_10,
    ("group", "delaunay", "euclid"): _RULING_2026_12_22,
    ("group", "rectangular", "euclid"): _RULING_2026_12_22,
    ("imaging", "delaunay_nn", "hst"): _RULING_2026_12_22,
    ("imaging", "rectangular", "hst"): _RULING_2026_12_22,
    ("multi_galaxy", "delaunay", "hst"): _RULING_2026_12_22,
    ("multi_galaxy", "mge", "hst"): _RULING_2026_12_10,
    ("multi_galaxy", "rectangular", "hst"): _RULING_2026_12_22,
}


def acceptance_ruling(row, status):
    """The ruling ``reason`` that accepts this fixed-problem run, else None."""
    if (
        row.get("model_variant") != "fixed"
        or row.get("pipeline") != "search"
        or row.get("experiment_protocol") != FIXED_PROTOCOL
    ):
        return None
    basis = ACCEPTANCE_RULINGS.get(
        (row.get("dataset_class"), row.get("variant"), row.get("instrument"))
    )
    if basis is None or status != "complete" or row.get("completed") is not True:
        return None
    best, truth = row.get("max_log_likelihood"), row.get("log_likelihood_at_truth")
    numbers = all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        for v in (best, truth)
    )
    return basis if numbers and best >= truth else None


def record(payload, path, *, stage=None, parent=None, archived=False):
    row = dict(payload)
    row.pop("stages", None)
    if stage is not None:
        row.update(stage)
    stage_name = stage.get("name") if stage is not None else row.get("stage")
    identifier = (
        path
        if stage is None
        else f"{path}#stage-{hashlib.sha256(str(stage_name).encode()).hexdigest()[:16]}"
    )
    status = row.get("status")
    if stage is not None:
        status = "complete" if stage.get("completed") is True else "incomplete"
    elif not status:
        status = "complete" if row.get("completed") is True else "unknown"
    is_pipeline = "stages" in payload
    is_parent = is_pipeline and stage is None
    raw_path = row.get("output_path")
    output_path = None
    if safe_path(raw_path):
        output_path = raw_path if raw_path.startswith("output/") else f"output/{raw_path}"
    values = {k: row[k] for k in DIAGNOSTICS if k in row and row[k] is not None}
    if is_parent:
        values = {}
    result = {
        "id": identifier,
        "parent_run_id": parent,
        "stage": stage_name,
        "target": row.get("target"),
        "dataset": {
            "class": row.get("dataset_class"),
            "instrument": row.get("instrument"),
            "id": row.get("dataset_id"),
        },
        "model": row.get("model"),
        "pipeline": "slam" if is_pipeline else row.get("pipeline"),
        "sampler": row.get("sampler"),
        "configuration": {k: row[k] for k in CONFIG if k in row},
        "backend": row.get("backend"),
        "hardware": {
            k: row[k]
            for k in (
                "device",
                "host",
                "cores",
                "slurm_job_id",
                "slurm_array_job_id",
                "slurm_array_task_id",
            )
            if k in row
        },
        "precision": row.get("precision"),
        "seed": row.get("seed"),
        # A run from an installed release has no checkouts: its revisions read None.
        "dependency_revisions": {
            k: v for k, v in (row.get("library_revisions") or {}).items() if v is not None
        },
        "library_version": row.get("version"),
        "execution": {
            "status": status,
            "completed": row.get("completed") if not is_parent else None,
            "reason": status if str(status).startswith("failed") else None,
        },
        "scientific": {
            "convergence": "not_assessed",
            "acceptance": "not_assessed",
            "reason": "Exporter does not make scientific rulings; consult Cortex",
        },
        "timings": {
            "setup_s": None,
            "sampling_s": None if is_parent else row.get("wall_s"),
            "total_s": None if is_parent else row.get("total_wall_s"),
            "compile_s": None if is_parent else row.get("compile_s"),
            "definitions": (
                {
                    k: "Pipeline aggregate not measured; stage clocks may overlap and are never summed"
                    for k in DEFINITIONS
                }
                if is_parent
                else dict(DEFINITIONS)
            ),
        },
        "diagnostics": {
            "status": "available"
            if any(v not in ({}, []) for k, v in values.items() if not k.endswith("note"))
            else "missing",
            "values": values,
        },
        "comparison": {
            "group": None,
            "declared_target": row.get("target"),
            "note": "Declared target is not a verified comparison group; no ranking",
        },
        "samples": {
            "availability": "unknown",
            "path": output_path,
            "access": "project-storage-not-published",
            "note": "Committed results do not verify current archive/sample availability; unsafe absolute paths omitted",
        },
        "evidence_paths": [path],
        "measured_at": row.get("measured_at"),
        "archived": archived,
        "unknown_reasons": {},
    }
    fields, reasons = setup_fields(row, is_pipeline)
    result.update(fields)
    result["unknown_reasons"].update(reasons)
    if is_pipeline:
        result["configuration"].setdefault("lens_light_mode", DEFAULT_LENS_LIGHT_MODE)
    accepted = None if is_pipeline else acceptance_ruling(row, status)
    if accepted is not None:
        result["scientific"].update(acceptance="accepted", reason=accepted)
    if not is_parent and row.get("shared_from_config"):
        result["timings"]["definitions"] = {
            k: SHARED_STAGE_TIMING_NOTE for k in result["timings"]["definitions"]
        }
    for key in ("target", "model", "sampler", "backend", "precision", "seed", "measured_at"):
        if result[key] is None:
            result["unknown_reasons"][key] = "Not recorded in source result"
    if result["dataset"]["id"] is None:
        result["unknown_reasons"]["dataset.id"] = "Dataset content identity not recorded"
    if not result["dependency_revisions"]:
        result["unknown_reasons"]["dependency_revisions"] = (
            "Run from an installed release (no git checkouts); see library_version"
            if row.get("library_revisions")
            else "Dependency revisions not recorded"
        )
    if result["execution"]["completed"] is None:
        result["unknown_reasons"]["execution.completed"] = (
            "No pipeline-wide completion marker is recorded"
            if is_parent
            else "Completion marker not recorded"
        )
    if is_parent:
        result["unknown_reasons"]["timings"] = (
            "Pipeline aggregate not measured; stage clocks may overlap and are never summed"
        )
    return result


def _result_files(root):
    """Every result row: ``results/**`` except ``results/misc/`` (simulator
    summaries, logs) but including ``results/misc/experiments/``, plus the dated
    ``archive/YYYY/MM/<slug>/`` rows (autolens_inference#41 layout). Rows under a
    legacy ``results/archive/`` are still read as archived."""
    for path in sorted((root / "results").rglob("*.json")):
        parts = path.relative_to(root / "results").parts
        if parts[0] == "misc" and parts[1:2] != ("experiments",):
            continue
        if parts[0] == "archive" and not ("slam" in parts or "searches" in parts):
            continue
        yield path
    for path in sorted((root / "archive").rglob("*.json")):
        parts = path.relative_to(root / "archive").parts
        if "slam" in parts or "searches" in parts:
            yield path


#: The fit figure a single-search row may carry beside it (``searches._fixed_problem``).
FIT_PNG = "fit.png"


def fit_figures(root, path):
    """``[{kind: fit, path, sha256}]`` for the committed ``fit.png`` beside a single-search
    row, else ``[]``. PyAutoInsight's detail page shows it through the commit-pinned raw URL
    (``figures: [{kind: fit, path}]``); the sha256 pins the bytes the record describes."""
    png = path.parent / FIT_PNG
    if png.is_symlink() or not png.is_file():
        return []
    rel = png.relative_to(root).as_posix()
    if not safe_path(rel):
        return []
    return [{"kind": "fit", "path": rel, "sha256": hashlib.sha256(png.read_bytes()).hexdigest()}]


def build(root, revision, generated_at):
    timestamp = datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        raise ValueError("Generation timestamp must include timezone")
    generated_at = timestamp.astimezone(UTC).isoformat().replace("+00:00", "Z")
    records, excluded = [], []
    runs = 0
    for path in _result_files(root):
        rel = path.relative_to(root).as_posix()
        parts = path.relative_to(root).parts[1:]
        try:
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("unsafe result path")
            payload = json.loads(path.read_text())
            if not isinstance(payload, dict):
                raise ValueError("result must be an object")
            finite(payload)
            if payload.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
                raise ValueError("unsupported result schema_version")
            stages = payload.get("stages", [])
            if not isinstance(stages, list) or any(not isinstance(s, dict) for s in stages):
                raise ValueError("stages must be objects")
            names = [s.get("name") for s in stages]
            if len(names) != len(set(names)) or any(not isinstance(n, str) or not n for n in names):
                raise ValueError("duplicate or missing stage identity")
            kwargs = {"archived": rel.startswith("archive/") or parts[0] == "archive"}
            rows = [record(payload, rel, **kwargs)]
            rows.extend(record(payload, rel, stage=s, parent=rel, **kwargs) for s in stages)
            if not stages:
                figures = fit_figures(root, path)
                if figures:
                    rows[0]["figures"] = figures
            for row in rows:
                for key in ("setup_s", "sampling_s", "total_s", "compile_s"):
                    value = row["timings"][key]
                    if value is not None and (
                        isinstance(value, bool) or not isinstance(value, (float, int)) or value < 0
                    ):
                        raise ValueError("invalid timing")
            records.extend(rows)
            runs += 1
        except (ValueError, TypeError, OSError) as exc:
            excluded.append({"path": rel, "reason": str(exc), "status": "invalid"})
    counts = Counter(str(r["execution"]["status"]).split(":", 1)[0] for r in records)
    return {
        "schema": "inference-summary",
        "version": 1,
        "project": "autolens_inference",
        "scope": "inference",
        "source_commit": revision,
        "producer_revision": revision,
        "generated_at": generated_at,
        "generation_basis": "Source commit timestamp; not a measurement or check-in time",
        "evidence_updated_at": None,
        "evidence_updated_at_reason": "Legacy result rows do not record measurement timestamps",
        "valid_until": None,
        "records": records,
        "coverage": {
            "expected": {
                "runs": None,
                "reason": "No complete expected-run manifest; unrecorded jobs cannot be enumerated",
            },
            "observed": {
                "runs": runs,
                "records": len(records),
                "archived_records": sum(r["archived"] for r in records),
                **{f"execution_{key}": value for key, value in sorted(counts.items())},
            },
            "excluded": excluded,
        },
        "comparisons": [],
        "comparison_policy": {
            "id": "declared-target-seed-stage-v1",
            "ranking": "none",
            "note": "Targets/seeds/stages retained; no automatic parity certification or best-seed selection",
        },
        "limitations": [
            "No scientific acceptance or convergence inferred from process completion; "
            "acceptance is accepted only where a declared human ruling of record names the "
            "run and its fit-quality criterion holds (scientific.reason)",
            "Sample archives remain in project storage; current availability unknown",
            "No evidence from the retired inference programme is imported",
            "Archived rows belong to this project's September 2026 runs and are historical, not current baselines",
        ],
    }


# ---------------------------------------------------------------------------
# walltime-validation@1 (PyAutoPulse REFERENCE.md): full-fit evidence
# ---------------------------------------------------------------------------

#: The committed extract of the Pulse ``lens`` snapshot this exporter matches
#: against. Refreshed only by ``--refresh-pulse-reference``, so ``--check`` never
#: depends on a sibling checkout.
PULSE_REFERENCE = "catalogue/pulse_lens_runtime_reference.json"

#: The parity stage of the backend-parity view (build_readme.PARITY_STAGE).
PARITY_STAGE = "mass_total[1]"

#: Declared parity rulings. The exporter computes no parity verdict: a status
#: other than ``not_assessed`` exists only where a ruling of record names it.
#: Key: (dataset_type, variant, instrument, model_variant, setup_id, stage).
PARITY_RULINGS = {
    ("imaging", "rectangular", "hst", "light_fixed", "jax_gpu_sparse_fp64", PARITY_STAGE): (
        "diverged",
        "2026-10-18 backend-parity view: the jax_gpu sparse light_fixed mass_total[1] "
        "posterior sits +274 sigma (einstein_radius) from the jax_cpu dense reference and "
        "its max log likelihood is about -43,000 against about 31,650 on every other leg; "
        "the numba_cpu sparse light_fixed leg agrees (Cortex autolens_inference ledger)",
    ),
}

#: Human parity rulings of 2026-11-12 (autolens_inference#67): every listed leg
#: is ``match``. Keyed as ``PARITY_RULINGS``; the stage is ``PARITY_STAGE`` unless
#: the likelihood fits one search (``modeling[1]``).
_RULING_2026_11_12 = "human ruling 2026-11-12 (autolens_inference#67): "
_CLOSE = _RULING_2026_11_12 + "backends agree to within 1 log L at this stage"
_WTILDE = _RULING_2026_11_12 + "numba and A100 wtilde agree to within 0.2-4 log L"
_STOCHASTIC = _RULING_2026_11_12 + (
    "the tens-to-~120 log L gaps flip sign with seed: source_pix[1] settles on slightly "
    "different regularization per seed, so later stages reach different likelihoods "
    "(sampling stochasticity, likely removed by more Nautilus live points), not a backend "
    "difference"
)
_FINE = _RULING_2026_11_12 + "numba and A100 differ by 20-45 log L, ruled consistent"
_BOTH = ("default", "light_fixed")
_MATCH_GROUPS = [
    # (dataset_type, variant, instrument, model_variants, setup_ids, stage, basis)
    (
        "imaging",
        "mge",
        "hst",
        _BOTH,
        ("jax_cpu_dense_fp64", "jax_gpu_dense_fp64"),
        PARITY_STAGE,
        _CLOSE,
    ),
    (
        "group",
        "mge",
        "euclid",
        _BOTH,
        ("jax_cpu_dense_fp64", "jax_gpu_dense_fp64"),
        PARITY_STAGE,
        _CLOSE,
    ),
    (
        "interferometer",
        "mge",
        "sma",
        ("default",),
        ("jax_cpu_dense_fp64_nufft", "jax_gpu_dense_fp64_nufft"),
        PARITY_STAGE,
        _CLOSE,
    ),
    (
        "multi_galaxy",
        "mge",
        "hst",
        _BOTH,
        ("jax_cpu_dense_fp64", "jax_gpu_dense_fp64"),
        PARITY_STAGE,
        _CLOSE,
    ),
    (
        "multi_galaxy",
        "rectangular",
        "hst",
        _BOTH,
        ("jax_gpu_dense_fp64", "numba_cpu_sparse_fp64"),
        PARITY_STAGE,
        _CLOSE,
    ),
    (
        "cluster",
        "image_plane",
        "simple",
        ("default",),
        ("jax_cpu_na_fp64", "jax_gpu_na_fp64"),
        "modeling[1]",
        _CLOSE,
    ),
    (
        "cluster",
        "source_plane",
        "simple",
        ("default",),
        ("jax_cpu_na_fp64", "jax_gpu_na_fp64"),
        "modeling[1]",
        _CLOSE,
    ),
    (
        "point_source_image",
        "image_plane",
        "simple",
        ("default",),
        ("jax_cpu_na_fp64", "jax_gpu_na_fp64"),
        "modeling[1]",
        _CLOSE,
    ),
    (
        "point_source_source",
        "source_plane",
        "simple",
        ("default",),
        ("jax_cpu_na_fp64", "jax_gpu_na_fp64"),
        "modeling[1]",
        _CLOSE,
    ),
    (
        "weak",
        "isothermal",
        "simple",
        ("default",),
        ("jax_cpu_dense_fp64", "jax_gpu_dense_fp64"),
        "modeling[1]",
        _CLOSE,
    ),
    (
        "interferometer",
        "delaunay",
        "sma",
        ("default",),
        ("jax_gpu_sparse_fp64_wtilde", "numba_cpu_sparse_fp64_wtilde"),
        PARITY_STAGE,
        _WTILDE,
    ),
    (
        "interferometer",
        "rectangular",
        "sma",
        ("default",),
        ("jax_gpu_sparse_fp64_wtilde", "numba_cpu_sparse_fp64_wtilde"),
        PARITY_STAGE,
        _WTILDE,
    ),
    (
        "imaging",
        "delaunay",
        "hst",
        _BOTH,
        ("jax_gpu_dense_fp64", "numba_cpu_sparse_fp64"),
        PARITY_STAGE,
        _STOCHASTIC,
    ),
    (
        "imaging",
        "delaunay_nn",
        "hst",
        _BOTH,
        ("jax_gpu_dense_fp64", "numba_cpu_sparse_fp64"),
        PARITY_STAGE,
        _STOCHASTIC,
    ),
    (
        "multi_dataset",
        "delaunay",
        "hst",
        _BOTH,
        ("jax_gpu_dense_fp64", "numba_cpu_sparse_fp64"),
        PARITY_STAGE,
        _STOCHASTIC,
    ),
    (
        "multi_galaxy",
        "delaunay",
        "hst",
        _BOTH,
        ("jax_gpu_dense_fp64", "numba_cpu_sparse_fp64"),
        PARITY_STAGE,
        _FINE,
    ),
]
for _dt, _var, _inst, _mvs, _setups, _stage, _basis in _MATCH_GROUPS:
    for _mv in _mvs:
        for _setup in _setups:
            _key = (_dt, _var, _inst, _mv, _setup, _stage)
            assert _key not in PARITY_RULINGS, _key
            PARITY_RULINGS[_key] = ("match", _basis)


#: The fields an inference wall-time record and a profiling runtime record must
#: share exactly to be paired. ``regime`` (the profiling size bin) is not a key:
#: the size is compared separately and reported as ``size_match``.
PROFILING_MATCH_KEYS = ("likelihood", "instrument", "setup_id", "host_class", "model_variant")

#: The ``status`` a matching profiling record is preferred by: current first, then
#: the newest of any other status (``measured_at``, then ``id`` for determinism).
PROFILING_STATUS_ORDER = ("current",)

_SOURCE_PIXELS_REGIME = re.compile(r"^source_pixels_(\d+)$")


def _source_pixels_of_regime(regime, variant, standard):
    """A profiling record's source pixel count from its named size bin."""
    if regime == "standard":
        value = (standard or {}).get(variant)
        return value if isinstance(value, int) and not isinstance(value, bool) else None
    match = _SOURCE_PIXELS_REGIME.match(regime) if isinstance(regime, str) else None
    return int(match.group(1)) if match else None


def refresh_pulse_reference(snapshot_path, root=ROOT):
    """Write the runtime records of a Pulse ``lens`` snapshot to PULSE_REFERENCE.

    The snapshot must be ``profiling-summary@3``. Only the fields the wall-time
    pairing reads are kept: the match key, ``status``, ``measured_at``, the size
    bin and its source pixel count, and Pulse's own per-call time
    (``projected_node_throughput.per_call_s`` and its source, else the headline
    ``values[metric]``).
    """
    snapshot = json.loads(Path(snapshot_path).read_text())
    doc = snapshot.get("summary", snapshot)
    schema = f"{doc.get('schema')}@{doc.get('version')}"
    if schema != "profiling-summary@3":
        raise SystemExit(f"{snapshot_path} is {schema}, not profiling-summary@3")
    standard = doc.get("standard_source_pixels") or {}
    records = []
    for record in doc.get("records", []):
        if record.get("measurement") != "runtime":
            continue
        throughput = record.get("projected_node_throughput") or {}
        per_call, source = throughput.get("per_call_s"), throughput.get("per_call_source")
        if not isinstance(per_call, (int, float)) or isinstance(per_call, bool):
            per_call = (record.get("values") or {}).get(record.get("metric"))
            source = record.get("metric")
        likelihood = record.get("likelihood") or {}
        records.append(
            dict(
                id=record["id"],
                likelihood=likelihood,
                instrument=record.get("instrument"),
                setup_id=record.get("setup_id"),
                host_class=record.get("host_class"),
                model_variant=record.get("model_variant"),
                status=record.get("status"),
                superseded_by=record.get("superseded_by"),
                measured_at=record.get("measured_at"),
                metric=record.get("metric"),
                regime=record.get("regime"),
                source_pixels=_source_pixels_of_regime(
                    record.get("regime"), likelihood.get("variant"), standard
                ),
                per_call_s=per_call if isinstance(per_call, (int, float)) else None,
                per_call_source=source,
            )
        )
    out = {
        "source": "PyAutoPulse snapshots/lens.json",
        "instance": snapshot.get("instance"),
        "schema": schema,
        "commit": snapshot.get("commit"),
        "fetched_at": snapshot.get("fetched_at"),
        "standard_source_pixels": standard,
        "records": sorted(records, key=lambda r: r["id"]),
    }
    target = root / PULSE_REFERENCE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return out


#: Why a stage that solves no inversion is never paired: every profiling runtime
#: record of a pixelized likelihood times the inversion it would not run. Applies
#: only to a row that declares no per-stage likelihood (every row written before
#: likelihood-lifecycle 4c), whose ``inversion_applies: false`` stage is the
#: parametric ``source_lp[1]`` of a pixelized chain.
NO_INVERSION_REASON = "stage has no inversion (parametric); no matching profiling likelihood"

#: Why a stage that declares ``likelihood_evaluated: null`` is never paired: the
#: runner says it evaluates none of the profiled likelihoods (the parametric stage
#: of a pixelized chain, written by a family driver of ``slam._core``).
NO_LIKELIHOOD_REASON = (
    "stage declares it evaluates no profiled likelihood (likelihood_evaluated: null, a "
    "parametric stage of a pixelized chain)"
)


def stage_likelihood(record):
    """``(likelihood, reason)``: the likelihood a stage record is paired and filed under.

    The per-stage declaration wins: a family-driver row writes
    ``likelihood_evaluated`` on every stage — a ``{dataset_type, variant}`` block for
    the likelihood its evaluations are (an MGE, point, cluster or weak stage names its
    own likelihood, inversion or not), or ``null`` for a stage that evaluates none of
    them. A stage without the field keeps the rule of the rows written before it: its
    row's likelihood, unpaired (:data:`NO_INVERSION_REASON`) when
    ``inversion_applies`` is false. ``reason`` is None when the stage is to be paired.
    """
    configuration = record["configuration"]
    if "likelihood_evaluated" in configuration:
        evaluated = declared_likelihood(configuration["likelihood_evaluated"])
        if evaluated is None:
            return record["likelihood"], NO_LIKELIHOOD_REASON
        return evaluated, None
    if record["diagnostics"]["values"].get("inversion_applies") is False:
        return record["likelihood"], NO_INVERSION_REASON
    return record["likelihood"], None


def match_profiling(walltime, references, source_pixels=None):
    """``(record, reason)``: the profiling runtime record whose
    :data:`PROFILING_MATCH_KEYS` equal the wall-time record's; current first, then
    the one whose size bin equals ``source_pixels``, then the newest.
    ``(None, reason)`` names the first key no record shares."""
    candidates = list(references)
    for field in PROFILING_MATCH_KEYS:
        candidates = [ref for ref in candidates if ref.get(field) == walltime[field]]
        if not candidates:
            value = walltime[field]
            if isinstance(value, dict):
                value = "/".join(str(value.get(k)) for k in ("dataset_type", "variant"))
            return None, f"no profiling runtime record with {field} {value}"
    candidates = [ref for ref in candidates if isinstance(ref.get("per_call_s"), (int, float))]
    if not candidates:
        return None, "the matching profiling records carry no per-call time"
    best = max(
        candidates,
        key=lambda r: (
            r.get("status") in PROFILING_STATUS_ORDER,
            source_pixels is not None and r.get("source_pixels") == source_pixels,
            r.get("measured_at") or "",
            r["id"],
        ),
    )
    return best, None


def source_pixels_of(configuration):
    """The inference run's source pixel count, when its row records one.

    Rectangular: the product of ``mesh_shape``. Delaunay / DelaunayNN: ``mesh_pixels``, the
    Hilbert-drawn interior vertex count, which is how the profiling size bins count
    a Delaunay mesh (its zeroed edge ring is excluded on both sides). Else None.
    """
    shape = configuration.get("mesh_shape")
    if (
        isinstance(shape, list)
        and shape
        and all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in shape)
    ):
        return math.prod(shape)
    pixels = configuration.get("mesh_pixels")
    if (
        configuration.get("mesh") in ("delaunay", "delaunay_nn")
        and isinstance(pixels, int)
        and not isinstance(pixels, bool)
    ):
        return pixels
    return None


#: A cores-sweep row's ``--results-tag`` (likelihood-lifecycle phase 4,
#: autolens_inference#51): one leg per core count, each in its own output root.
CORES_TAG = re.compile(r"^cores_([1-9][0-9]*)$")

#: The release pin whose rows phase 4 adopts as day-zero evidence instead of
#: re-running them on the day-zero tag (human ruling, 2026-11-02).
ADOPTED_PIN = "2026.10.17.1"

#: Runs whose library was the release pin plus a declared patch, keyed by slurm array
#: job id. Their ``release_pin`` field still names the pin, so the patch is declared
#: here: each record of the job carries the note as ``library_patch`` (null on every
#: other record) and the limitations count them per job.
PATCHED_RUNS = {
    "414189": (
        "release pin 2026.10.25.1 plus PyAutoArray#677 (library commit d24c2477 = the tag "
        "with 56db9c0f cherry-picked: serial Sibson interpolation inside Nautilus "
        "workers); the rerun of 414150, which failed on a GNU OpenMP fork"
    ),
}


def cores_of_tag(results_tag):
    """The core count a ``cores_<n>`` results tag names, else None."""
    match = CORES_TAG.match(results_tag) if isinstance(results_tag, str) else None
    return int(match.group(1)) if match else None


def array_job_of(slurm_job_id):
    """The array job id of a ``<job>_<task>`` slurm id (the id itself when untasked)."""
    return slurm_job_id.split("_", 1)[0] if isinstance(slurm_job_id, str) else None


def assign_parallel_efficiency(records):
    """``parallel_efficiency = wall_1 / (n * wall_n)`` on every cores-sweep record.

    A sweep record's sampler ends ``:cores_<n>``; its group is every record
    identical in key apart from that suffix, and the 1-core record of the group is
    the reference. Without one (or without both walls) the value stays null, as it
    does on every record outside a sweep. Returns the count of records given one.
    """
    groups = {}
    for item in records:
        n = item.get("_sweep_cores")
        if n is None:
            continue
        base = item["sampler"].rsplit(":cores_", 1)[0]
        group = json.dumps(
            [
                item["likelihood"],
                item["instrument"],
                item["setup_id"],
                item["host_class"],
                item["model_variant"],
                base,
                item["seed"],
            ],
            sort_keys=True,
        )
        groups.setdefault(group, []).append((n, item))
    assigned = 0
    for members in groups.values():
        walls = {n: item["wall_s"] for n, item in members}
        wall_1 = walls.get(1)
        for n, item in members:
            wall_n = item["wall_s"]
            if isinstance(wall_1, (int, float)) and isinstance(wall_n, (int, float)) and wall_n:
                item["parallel_efficiency"] = wall_1 / (n * wall_n)
                assigned += 1
    return assigned


def build_walltime(root, summary_doc, revision, references=None):
    """``walltime-validation@1`` from the current SLaM validation rows.

    One record per (likelihood, instrument, setup_id, host_class, model_variant,
    sampler, seed) and stage. The Pulse key has no stage field, so the stage is
    folded into ``sampler`` as ``<sampler>:<stage>`` (``nautilus:source_pix[1]``) and
    repeated in a ``stage`` field, which the validator tolerates. It has no cores
    field either, so a cores-sweep row (results tag ``cores_<n>``) folds its core
    count in the same way, ``nautilus:source_pix[1]:cores_<n>``, and its
    ``parallel_efficiency`` is computed against the sweep's 1-core row
    (:func:`assign_parallel_efficiency`). Every derived number is computed here;
    Pulse computes nothing.
    """
    if references is None:
        path = root / PULSE_REFERENCE
        references = json.loads(path.read_text())["records"] if path.exists() else []
    stages = [
        r
        for r in summary_doc["records"]
        if r["pipeline"] == "slam"
        and r["parent_run_id"] is not None
        and not r["archived"]
        and "/validation/" in r["evidence_paths"][0]
    ]
    default_walls = {
        (r["parent_run_id"].replace("/light_fixed/", "/default/"), r["stage"]): r["timings"][
            "sampling_s"
        ]
        for r in stages
        if r["model_variant"] == "default"
    }
    skipped = Counter()
    unmatched = Counter()
    records = []
    for r in sorted(stages, key=lambda r: r["id"]):
        values = r["diagnostics"]["values"]
        if r["execution"]["status"] != "complete":
            skipped["incomplete"] += 1
            continue
        if r["configuration"].get("shared_from_config"):
            skipped["shared"] += 1
            continue
        wall = r["timings"]["sampling_s"]
        if (
            r["model_variant"] != "default"
            and default_walls.get(
                (r["parent_run_id"].replace(f"/{r['model_variant']}/", "/default/"), r["stage"])
            )
            == wall
        ):
            skipped["duplicate"] += 1
            continue
        if None in (r["likelihood"], r["setup_id"], r["host_class"], r["seed"]):
            skipped["unresolved"] += 1
            continue
        if str(r["host_class"]).startswith("local"):
            # Laptop rows (``*_local_laptop.json``) stay in the summary but are not wall-time
            # evidence: the reference is the RAL hosts the submits are priced for.
            skipped["local"] += 1
            continue
        evals = values.get("likelihood_evals")
        evals = evals if isinstance(evals, int) and not isinstance(evals, bool) else None
        implied = wall / evals * 1000.0 if wall is not None and evals else None
        likelihood, unpaired = stage_likelihood(r)
        sweep_cores = cores_of_tag(r["configuration"].get("results_tag"))
        sampler = f"{r['sampler']}:{r['stage']}"
        if sweep_cores is not None:
            sampler += f":cores_{sweep_cores}"
        item = {
            "likelihood": likelihood,
            "instrument": r["dataset"]["instrument"],
            "setup_id": r["setup_id"],
            "host_class": r["host_class"],
            "model_variant": r["model_variant"],
            "sampler": sampler,
            "stage": r["stage"],
            "seed": r["seed"],
        }
        if unpaired is not None:
            ref, reason, pixels = None, unpaired, None
        else:
            pixels = source_pixels_of(r["configuration"])
            ref, reason = match_profiling(item, references, pixels)
        if ref is None:
            unmatched[reason] += 1
        predicted = ref["per_call_s"] * 1000.0 if ref is not None else None
        ref_pixels = ref.get("source_pixels") if ref is not None else None
        status, basis = PARITY_RULINGS.get(
            (
                likelihood["dataset_type"],
                likelihood["variant"],
                item["instrument"],
                item["model_variant"],
                item["setup_id"],
                r["stage"],
            ),
            ("not_assessed", None),
        )
        item.update(
            id="/".join(
                [
                    likelihood["dataset_type"],
                    likelihood["variant"],
                    item["instrument"],
                    item["model_variant"],
                    item["setup_id"],
                    item["host_class"],
                    item["sampler"],
                    f"seed_{item['seed']}",
                ]
            ),
            wall_s=wall,
            likelihood_evals=evals,
            implied_ms_per_eval=implied,
            implied_s_per_eval=implied / 1000.0 if implied is not None else None,
            source_pixels=pixels,
            profiling_record_id=ref["id"] if ref is not None else None,
            profiling_per_call_s=ref["per_call_s"] if ref is not None else None,
            profiling_per_call_source=ref.get("per_call_source") if ref is not None else None,
            profiling_status=ref.get("status") if ref is not None else None,
            profiling_source_pixels=ref_pixels,
            profiling_unmatched_reason=reason,
            size_match=(
                pixels == ref_pixels if pixels is not None and ref_pixels is not None else None
            ),
            reference_runtime_record_id=ref["id"] if ref is not None else None,
            predicted_ms_per_eval=predicted,
            ratio_measured_over_predicted=implied / predicted if implied and predicted else None,
            cores=r["hardware"].get("cores"),
            parallel_efficiency=None,
            release_pin=r["configuration"].get("release_pin"),
            slurm_job_id=r["hardware"].get("slurm_job_id"),
            library_patch=PATCHED_RUNS.get(array_job_of(r["hardware"].get("slurm_job_id"))),
            max_log_likelihood=values.get("max_log_likelihood"),
            parity_status=status,
            parity_basis=basis,
            evidence_path=r["evidence_paths"][0],
            _sweep_cores=sweep_cores,
        )
        records.append(item)
    efficient = assign_parallel_efficiency(records)
    swept = sum(1 for item in records if item.pop("_sweep_cores") is not None)
    adopted = sum(1 for item in records if item["release_pin"] == ADOPTED_PIN)
    n = len(records)
    limitations = [
        "Full-fit measurements: one Nautilus stage of one SLaM chain per record, never a "
        "per-likelihood cost; the sampler is <sampler>:<stage> because the key has no stage",
        "wall_s is the sampler clock (samples_info.json). implied_s_per_eval = wall_s / "
        "likelihood_evals (implied_ms_per_eval the same in ms) is the one per-evaluation "
        "number, on every hardware: it deliberately includes the sampler's overhead "
        "(Nautilus bookkeeping, batching), so it is the cost a fit actually pays per "
        "evaluation, an upper bound on the bare likelihood call",
        f"parallel_efficiency = wall_1 / (n x wall_n) among cores-sweep records (results "
        f"tag cores_<n>, folded into sampler as <sampler>:<stage>:cores_<n>) identical in key "
        f"apart from that suffix, relative to the group's 1-core record; null without a 1-core "
        f"record and on every record outside a sweep: {efficient} of {n} records carry it "
        f"({swept} cores-sweep record(s))",
        "parity_status is not_assessed unless a declared ruling of record names the run "
        "(parity_basis); the exporter computes no parity verdict",
    ]
    matched = n - sum(unmatched.values())
    match_line = (
        f"{matched} of {n} records pair with a profiling-summary@3 runtime record of the "
        f"lens snapshot cached in {PULSE_REFERENCE} on an exact (likelihood, instrument, "
        "setup_id, host_class, model_variant) match, the current record first, then the "
        "one whose size bin equals the run's source pixels, then the newest "
        "(profiling_status says which); a stage is paired under the likelihood it "
        "evaluates: a row's likelihood_evaluated declaration when its stage makes one "
        "(null = none, never paired), else the row's likelihood, with the stages that "
        "solve no inversion never paired; "
        "profiling_per_call_s is Pulse's per-call "
        "time of that record, predicted_ms_per_eval the same in ms"
    )
    if unmatched:
        match_line += "; unmatched: " + "; ".join(
            f"{count} {reason}" for reason, count in sorted(unmatched.items())
        )
    limitations.append(match_line)
    if adopted:
        limitations.append(
            f"{adopted} record(s) at release pin {ADOPTED_PIN} are adopted as day-zero "
            'evidence by the human ruling of 2026-11-02 ("day zero may span versions where '
            'the code changes do not affect run times"), not re-run on the day-zero tag'
        )
    patched = Counter(
        array_job_of(item["slurm_job_id"]) for item in records if item["library_patch"]
    )
    for job, count in sorted(patched.items()):
        limitations.append(
            f"{count} record(s) of slurm job {job} ran on {PATCHED_RUNS[job]}; their "
            "release_pin names the pin alone, library_patch carries the patch"
        )
    sized = Counter(item["size_match"] for item in records if item["profiling_record_id"])
    if matched:
        limitations.append(
            f"size_match compares the run's source pixels (rectangular mesh_shape product, "
            f"Delaunay mesh_pixels Hilbert vertices) with the profiling record's size bin: "
            f"{sized[True]} match, {sized[False]} differ (a different-size likelihood than "
            f"the run's), {sized[None]} unknown because a side records no count"
        )
    kept_prefix = sum(
        1 for item in records if item["host_class"] == "hpc_a100" and "_cpu_" in item["setup_id"]
    )
    if kept_prefix:
        limitations.append(
            f"{kept_prefix} CPU-backend record(s) keep host_class hpc_a100 from their config "
            "prefix: the row records no host that proves a RAL CPU node"
        )
    for reason, label in (
        ("shared", "stages loaded from another config (--stages-from) are not this run's fit"),
        (
            "duplicate",
            "non-default model-variant stages identical to the default run's "
            "(one --lens-light both job, one fit) are listed once, under default",
        ),
        ("incomplete", "incomplete stages are not full-fit measurements"),
        ("unresolved", "stages without a resolved likelihood, setup or host"),
    ):
        if skipped[reason]:
            limitations.append(f"{skipped[reason]} stage(s) omitted: {label}")
    return {
        "schema": "walltime-validation",
        "version": 1,
        "project": "autolens_inference",
        "generated_at": summary_doc["generated_at"],
        "producer_revision": revision,
        "limitations": limitations,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", default="dashboard/summary.json")
    parser.add_argument("--catalogue-output", default="dashboard/catalogue.json")
    parser.add_argument("--walltime-output", default="dashboard/walltime_validation.json")
    parser.add_argument(
        "--refresh-pulse-reference",
        metavar="SNAPSHOT",
        help=f"rewrite {PULSE_REFERENCE} from a PyAutoPulse snapshots/lens.json, then exit",
    )
    args = parser.parse_args()
    if args.refresh_pulse_reference:
        out = refresh_pulse_reference(args.refresh_pulse_reference)
        print(f"wrote {PULSE_REFERENCE}: {len(out['records'])} runtime record(s)")
        return
    revision = subprocess.check_output(
        [
            "git",
            "log",
            "-1",
            "--format=%H",
            "--",
            "results",
            "archive",
            "catalogue",
            "scripts/misc/tooling/export_inference_summary.py",
            "scripts/misc/tooling/inference_catalogue.py",
            "_inference_cli.py",
            "prepared",
        ],
        cwd=ROOT,
        text=True,
    ).strip()
    date = subprocess.check_output(
        ["git", "show", "-s", "--format=%cI", revision], cwd=ROOT, text=True
    ).strip()
    target = ROOT / args.output
    summary_doc = build(ROOT, revision, date)
    content = json.dumps(summary_doc, indent=2, sort_keys=True, allow_nan=False) + "\n"
    walltime = ROOT / args.walltime_output
    walltime_content = (
        json.dumps(
            build_walltime(ROOT, summary_doc, revision), indent=2, sort_keys=True, allow_nan=False
        )
        + "\n"
    )
    if args.check and (not walltime.exists() or walltime.read_text() != walltime_content):
        raise SystemExit("walltime validation is stale; regenerate")
    if not args.check:
        walltime.parent.mkdir(parents=True, exist_ok=True)
        walltime.write_text(walltime_content)
    catalogue = ROOT / args.catalogue_output
    catalogue_content = (
        json.dumps(
            build_catalogue(build(ROOT, revision, date), ROOT),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    if args.check and (not catalogue.exists() or catalogue.read_text() != catalogue_content):
        raise SystemExit("inference catalogue is stale; regenerate")
    if not args.check:
        catalogue.parent.mkdir(parents=True, exist_ok=True)
        catalogue.write_text(catalogue_content)
    if args.check:
        if not target.exists() or target.read_text() != content:
            raise SystemExit("inference summary is stale; regenerate")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)


if __name__ == "__main__":
    main()
