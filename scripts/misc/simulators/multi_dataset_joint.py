"""
Simulator: Exposures of the Multi-Dataset Joint Cell
====================================================

Vendored from ``autolens_profiling/scripts/misc/simulators/multi_dataset_joint.py`` with the same
numbers: the ``multi_dataset/delaunay_joint`` chain fits the exposures its profiled cell times.
Exposure 0 is the instrument's own ``dataset/imaging/<instrument>`` dataset. This module simulates the others: the same lens and source
(``tracer.json`` of that dataset) and the same exposure settings, with a sub-pixel dither, a roll,
a PSF width and a noise seed of their own.

:data:`EXPOSURES` is the one copy of those numbers. Each exposure is simulated on a grid moved by
its ``al.DatasetModel``, the transform the fit applies, which needs a PyAutoArray whose simulators
keep a grid's roll (PyAutoArray#768).

Writes ``dataset/multi_dataset_joint/<instrument>/{data,psf,noise_map}_<i>.fits``.

Usage
-----

    python scripts/misc/simulators/multi_dataset_joint.py --instrument euclid
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "scripts" / "misc")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from instruments.imaging import INSTRUMENTS  # noqa: E402

#: Offsets are sub-pixel at Euclid's 0.1"/pix; the rolls span 0.5 degrees (design D12). The PSF
#: widths are relative to the instrument's.
EXPOSURES = (
    {"grid_offset": (0.0, 0.0), "grid_rotation_angle": 0.0, "psf_scale": 1.0},
    {"grid_offset": (0.05, -0.025), "grid_rotation_angle": 0.17, "psf_scale": 1.1},
    {"grid_offset": (-0.025, 0.05), "grid_rotation_angle": 0.33, "psf_scale": 0.9},
    {"grid_offset": (0.025, 0.075), "grid_rotation_angle": 0.5, "psf_scale": 1.2},
)


def transform_from(exposure):
    """The fixed transform of ``exposure`` into the frame of exposure 0."""
    import autolens as al

    return al.DatasetModel(
        grid_offset=exposure["grid_offset"], grid_rotation_angle=exposure["grid_rotation_angle"]
    )


def dataset_model(index: int):
    """The fixed transform of exposure ``index`` into the frame of exposure 0."""
    return transform_from(EXPOSURES[index])


def simulate_exposure(
    tracer, shape_native, config, exposure, seed, dataset_path, suffix="", background_sky_level=0.1
):
    """Simulate one exposure of ``tracer`` with the instrument settings ``config``.

    The grid is moved by the exposure's fixed transform, and every exposure of these cells has the
    imaging simulator's over-sampling and exposure time.
    """
    import autolens as al
    import autolens.plot as aplt

    pixel_scale = config["pixel_scale"]
    grid = al.Grid2D.uniform(shape_native=shape_native, pixel_scales=pixel_scale)
    grid = grid.apply_over_sampling(
        over_sample_size=al.util.over_sample.over_sample_size_via_radial_bins_from(
            grid=grid,
            sub_size_list=[32, 8, 2],
            radial_list=[0.3, 0.6],
            centre_list=[(0.0, 0.0)],
        )
    )
    simulator = al.SimulatorImaging(
        exposure_time=300.0,
        psf=al.Convolver.from_gaussian(
            shape_native=config["psf_shape"],
            sigma=config["psf_sigma"] * exposure["psf_scale"],
            pixel_scales=pixel_scale,
        ),
        background_sky_level=background_sky_level,
        add_poisson_noise_to_data=True,
        noise_seed=seed,
    )
    dataset = simulator.via_tracer_from(
        tracer=tracer, grid=transform_from(exposure).transformed_grid_from(grid=grid)
    )
    aplt.fits_imaging(
        dataset=dataset,
        data_path=dataset_path / f"data{suffix}.fits",
        psf_path=dataset_path / f"psf{suffix}.fits",
        noise_map_path=dataset_path / f"noise_map{suffix}.fits",
        overwrite=True,
    )


def simulate(instrument: str = "euclid", output_root: Path | None = None) -> Path:
    """Simulate exposures 1, 2, ... of ``instrument``. Returns their folder."""
    import autolens as al

    from _inference_cli import auto_simulate_if_missing

    root = output_root if output_root is not None else _REPO_ROOT
    imaging_path = root / "dataset" / "imaging" / instrument
    auto_simulate_if_missing(
        imaging_path, dataset_type="imaging", instrument=instrument, workspace_root=_REPO_ROOT
    )
    tracer = al.from_json(file_path=imaging_path / "tracer.json")
    config = INSTRUMENTS[instrument]
    pixel_scale = config["pixel_scale"]
    shape_native = al.Imaging.from_fits(
        data_path=imaging_path / "data.fits",
        psf_path=imaging_path / "psf.fits",
        noise_map_path=imaging_path / "noise_map.fits",
        pixel_scales=pixel_scale,
    ).shape_native

    dataset_path = root / "dataset" / "multi_dataset_joint" / instrument
    dataset_path.mkdir(parents=True, exist_ok=True)

    for index in range(1, len(EXPOSURES)):
        simulate_exposure(
            tracer,
            shape_native,
            config,
            EXPOSURES[index],
            seed=config["seed"] + index,
            dataset_path=dataset_path,
            suffix=f"_{index}",
        )
    print(f"  wrote {len(EXPOSURES) - 1} exposures to {dataset_path}")
    return dataset_path


if __name__ == "__main__":
    import argparse
    import os

    from autonerves import jax_wrapper  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--instrument", default="euclid", choices=["euclid"])
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    if os.environ.get("AUTOLENS_INFERENCE_SMOKE") == "1":
        import autolens  # noqa: F401

        print(f"[smoke] {sys.argv[0]}: imports + module setup OK; exiting.")
        sys.exit(0)
    simulate(args.instrument, output_root=args.output_root)
