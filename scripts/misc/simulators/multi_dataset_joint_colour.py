"""
Simulator: Exposures of the Multi-Wavelength Joint Cell
=======================================================

Vendored from ``autolens_profiling/scripts/misc/simulators/multi_dataset_joint_colour.py`` with the
same numbers. The ``multi_dataset/delaunay_joint_colour`` chain fits one lens in two wavebands, HST F814W and
WFC3/IR F160W, whose source reconstructions are linked by a colour regularization. Exposure 0 is
the instrument ``hst``'s own ``dataset/imaging/hst`` dataset. This module simulates the others: F160W, and a second exposure of each band.

:data:`EXPOSURES` is the one copy of those numbers. The F160W image has the same lens and source
positions and shapes, other intensities, and a more compact source, so the source's centre is
redder than its edge.

Writes ``dataset/multi_dataset_joint_colour/hst_f160w/<band>/{data,psf,noise_map}[_1].fits``, with
the ``tracer.json`` of each band.

Usage
-----

    python scripts/misc/simulators/multi_dataset_joint_colour.py --instrument hst_f160w
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "scripts" / "misc")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from simulators.multi_dataset_joint import simulate_exposure  # noqa: E402

from instruments.imaging import INSTRUMENTS  # noqa: E402

INSTRUMENT = "hst_f160w"
#: The imaging instrument of each band. The first is the reference.
BAND_INSTRUMENTS = {"F814W": "hst", "F160W": "wfc3_f160w"}
#: Offsets are sub-pixel in their own band. The PSF widths are relative to the instrument's.
EXPOSURES = (
    {"band": "F814W", "grid_offset": (0.0, 0.0), "grid_rotation_angle": 0.0, "psf_scale": 1.0},
    {"band": "F160W", "grid_offset": (0.03, 0.05), "grid_rotation_angle": 0.2, "psf_scale": 1.0},
    {"band": "F814W", "grid_offset": (0.02, -0.03), "grid_rotation_angle": 0.1, "psf_scale": 1.1},
    {"band": "F160W", "grid_offset": (-0.04, 0.02), "grid_rotation_angle": 0.3, "psf_scale": 1.1},
)
#: F160W relative to F814W.
LENS_INTENSITY_RATIO = 2.5
SOURCE_INTENSITY_RATIO = 2.0
SOURCE_RADIUS_RATIO = 0.8
BACKGROUND_SKY_LEVEL = {"F814W": 0.1, "F160W": 0.2}


def exposure_file(index: int) -> tuple[str, str]:
    """The ``(band, file suffix)`` of exposure ``index``: a band's first has no suffix."""
    band = EXPOSURES[index]["band"]
    number = sum(e["band"] == band for e in EXPOSURES[:index])
    return band, f"_{number}" if number else ""


def simulate(instrument: str = INSTRUMENT, output_root: Path | None = None) -> Path:
    """Simulate every exposure except the reference. Returns their folder."""
    import autolens as al
    import numpy as np

    from _inference_cli import auto_simulate_if_missing

    root = output_root if output_root is not None else _REPO_ROOT
    reference = BAND_INSTRUMENTS["F814W"]
    imaging_path = root / "dataset" / "imaging" / reference
    auto_simulate_if_missing(
        imaging_path, dataset_type="imaging", instrument=reference, workspace_root=_REPO_ROOT
    )

    def tracer():
        return al.from_json(file_path=imaging_path / "tracer.json")

    tracers = {"F814W": tracer(), "F160W": tracer()}
    lens, source = tracers["F160W"].galaxies
    lens.bulge.intensity *= LENS_INTENSITY_RATIO
    source.bulge.intensity *= SOURCE_INTENSITY_RATIO
    source.bulge.effective_radius *= SOURCE_RADIUS_RATIO

    dataset_path = root / "dataset" / "multi_dataset_joint_colour" / instrument
    for index in range(1, len(EXPOSURES)):
        band, suffix = exposure_file(index)
        config = INSTRUMENTS[BAND_INSTRUMENTS[band]]
        side = int(np.ceil(2 * config["mask_radius"] / config["pixel_scale"]))
        side += 1 - side % 2  # odd, as the imaging simulator's
        band_path = dataset_path / band
        band_path.mkdir(parents=True, exist_ok=True)
        simulate_exposure(
            tracers[band],
            (side, side),
            config,
            EXPOSURES[index],
            seed=config["seed"] + index,
            dataset_path=band_path,
            suffix=suffix,
            background_sky_level=BACKGROUND_SKY_LEVEL[band],
        )
        al.output_to_json(obj=tracers[band], file_path=band_path / "tracer.json")
    print(f"  wrote {len(EXPOSURES) - 1} exposures to {dataset_path}")
    return dataset_path


if __name__ == "__main__":
    import argparse
    import os

    from autonerves import jax_wrapper  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--instrument", default=INSTRUMENT, choices=[INSTRUMENT])
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    if os.environ.get("AUTOLENS_INFERENCE_SMOKE") == "1":
        import autolens  # noqa: F401

        print(f"[smoke] {sys.argv[0]}: imports + module setup OK; exiting.")
        sys.exit(0)
    simulate(args.instrument, output_root=args.output_root)
