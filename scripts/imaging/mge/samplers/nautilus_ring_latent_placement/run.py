"""Replay JWST posterior outputs or confirm their placement in complete GPU fits."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import autofit as af
import jax
import numpy as np
from autofit.non_linear.samples.pdf import SamplesPDF
from autofit.non_linear.samples.sample import Sample
from autofit.non_linear.samples.util import simple_model_for_kwargs
from autonerves.dictable import to_dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nautilus_ring_gpu_feed"))
from run_fit import fixture  # noqa: E402


def save(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False) + "\n")


def pack(samples):
    return dict(
        paths=samples.model.unique_prior_paths,
        vectors=samples.parameter_lists,
        likelihood=samples.log_likelihood_list,
        prior=samples.log_prior_list,
        weights=samples.weight_list,
    )


def unpack(data, model, info):
    paths = [tuple(key) for key in data["paths"]]
    if model is None:
        model = simple_model_for_kwargs(dict(zip(paths, data["vectors"][0], strict=True)))
    assert list(model.unique_prior_paths) == paths
    rows = Sample.from_lists(
        model, data["vectors"], data["likelihood"], data["prior"], data["weights"]
    )
    return SamplesPDF(model=model, sample_list=rows, samples_info=info)


def selected(data, model):
    cols = list(zip(*data["rows"], strict=True))
    names = data["columns"]
    paths = model.unique_prior_paths
    vector_cols = [cols[names.index(".".join(path))] for path in paths]
    return unpack(
        dict(
            paths=paths,
            vectors=list(zip(*vector_cols, strict=True)),
            likelihood=cols[names.index("log_likelihood")],
            prior=cols[names.index("log_prior")],
            weights=cols[names.index("weight")],
        ),
        model,
        data["samples_info"],
    )


def worker(args):
    start = perf_counter()
    assert jax.devices()[0].platform == "cpu" and jax.config.jax_enable_x64
    model, analysis, hashes = fixture(args.source)
    request = json.loads((args.directory / "request.json").read_text())
    assert request["hashes"] == hashes
    samples = unpack(request["samples"], model, request["info"])
    ready = perf_counter()
    output = analysis.compute_latent_samples(samples, batch_size=request["batch_size"])
    done = perf_counter()
    save(
        args.directory / "response.json",
        dict(
            samples=pack(output),
            device=jax.devices()[0].device_kind,
            fixture_input_s=ready - start,
            native_compute_s=done - ready,
        ),
    )


def offload(samples, batch_size, source, hashes, times):
    start = perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        request = directory / "request.json"
        save(
            request,
            dict(
                samples=pack(samples),
                info=samples.samples_info,
                hashes=hashes,
                batch_size=batch_size,
            ),
        )
        written = perf_counter()
        subprocess.run(
            [sys.executable, __file__, "worker", str(directory), "--source", str(source)],
            env={**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""},
            check=True,
        )
        returned = perf_counter()
        response = json.loads((directory / "response.json").read_text())
        output = unpack(response.pop("samples"), None, samples.samples_info)
        times.update(
            response,
            request_bytes=request.stat().st_size,
            response_bytes=(directory / "response.json").stat().st_size,
        )
    times.update(
        send_s=written - start,
        child_process_s=returned - written,
        reconstruct_s=perf_counter() - returned,
    )
    return output


def digest(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def run(args):
    assert jax.devices()[0].platform == "gpu" and jax.config.jax_enable_x64
    args.directory.mkdir(parents=True, exist_ok=False)
    af.conf.instance.output_path = args.directory.resolve() / "output"
    model, analysis, hashes = fixture(args.source)
    record = dict(
        seed=args.seed,
        arm=args.arm,
        mode=args.mode,
        device=jax.devices()[0].device_kind,
        hashes=hashes,
        calls=[],
    )
    native = analysis.compute_latent_samples

    def placed(samples, batch_size=None):
        times = {}
        start = perf_counter()
        if args.arm == "offload":
            output = offload(samples, batch_size, args.source, hashes, times)
        else:
            output = native(samples, batch_size=batch_size)
        times["placement_s"] = perf_counter() - start
        # Keep instrumentation outside reported placement time, identical in both fit arms.
        observations.append((samples, output, times))
        return output

    observations = []
    search = af.Nautilus(name="ring", n_live=200, number_of_cores=1, seed=args.seed, verbose=False)
    if args.mode == "replay":
        frozen = json.loads(args.inputs.read_text())[str(args.seed)]
        samples = selected(frozen, model)
        output = placed(samples, batch_size=search.batch_size)
        start = perf_counter()
        summary = output.summary()
        record["summary_s"] = perf_counter() - start
        record["boundary_s"] = observations[0][2]["placement_s"] + record["summary_s"]
        summary.model = None
        save(args.directory / "summary.json", to_dict(summary))
    else:
        native_draw = SamplesPDF.samples_drawn_randomly_via_pdf_from

        def draw(posterior, total_draws=100):
            state = np.random.get_state()
            try:
                np.random.seed(7500 + args.seed)
                return native_draw(posterior, total_draws=total_draws)
            finally:
                np.random.set_state(state)

        with (
            patch.object(analysis, "compute_latent_samples", placed),
            patch.object(SamplesPDF, "samples_drawn_randomly_via_pdf_from", draw),
        ):
            start = perf_counter()
            result = search.fit(model=model, analysis=analysis)
            record["fit_s"] = perf_counter() - start
        samples = result.samples
        weights = np.asarray(samples.weight_list)
        weights /= weights.sum()
        record.update(
            logz=float(samples.log_evidence),
            ess=float(1 / (weights @ weights)),
            proposals=samples.samples_info["total_samples"],
            posterior_hash=digest(pack(samples)),
        )
    assert len(observations) == 1
    for samples, output, times in observations:
        data = pack(samples)
        record["calls"].append(dict(input_digest=digest(data), **times))
        save(args.directory / "input.json", data)
        save(args.directory / "latent.json", pack(output))
    save(args.directory / "timing.json", record)


if __name__ == "__main__":
    if os.environ.get("AUTOLENS_INFERENCE_SMOKE") == "1":
        raise SystemExit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["worker", "replay", "fit"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--arm", choices=["native", "offload"])
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "worker":
        worker(args)
    else:
        run(args)
