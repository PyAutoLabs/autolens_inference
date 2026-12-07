"""
Nautilus on the multi_galaxy_hard (N = 37) rectangular setup
============================================================

One Nautilus fit of the 37-parameter multi_galaxy_hard rectangular model (three MGE + PowerLaw
lenses, an external shear, one pixelized source at z = 1.0 reconstructing both sources:
rectangular (35 x 35 RectangularBilinearAdaptImage, free weights, free Adapt)) to the profiled
HST dataset (autolens_profiling#544, phase 2). The model, the truth-derived adapt image, the
legs (``a100_nautilus_live150, a100_nautilus_live500``) and the row all live in
``scripts/misc/searches/_multi_galaxy_hard.py``; this leaf is a name, a variant and a sampler.

    python3 scripts/multi_galaxy_hard/rectangular/samplers/nautilus.py --leg a100_nautilus_live500

A laptop pilot (row under the gitignored ``output/autolens/pilot/``)::

    python3 scripts/multi_galaxy_hard/rectangular/samplers/nautilus.py --leg a100_nautilus_live500 --local --pilot-max-calls 300
"""

import sys
from pathlib import Path

# This directory holds `nautilus.py` and `nss.py`, which would shadow the sampler packages of
# the same name for every import this process makes. Python puts the script's directory first
# on sys.path, so drop it.
_HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _HERE]
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/misc")]

from searches._multi_galaxy_hard import run_search  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run_search(sampler="nautilus", variant="rectangular"))
