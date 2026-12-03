"""
Nautilus on the multi_galaxy_hard (N = 40) MGE setup
=================================================

One Nautilus fit of the 40-parameter multi_galaxy_hard model (three MGE + PowerLaw lenses, an
external shear, two MGE sources) to the profiled HST dataset, at the settings of the N = 15
Galilean NS vs Nautilus comparison (autolens_profiling#540, phase 3). The model, the legs
(``a100_nautilus_live150, a100_nautilus_live500, ral_cpu_nautilus_live500``) and the row all live in
``scripts/misc/searches/_multi_galaxy_hard.py``; this leaf is a name and a sampler.

    python3 scripts/multi_galaxy_hard/mge/samplers/nautilus.py --leg a100_nautilus_live500

A laptop pilot (row under the gitignored ``output/autolens/pilot/``)::

    python3 scripts/multi_galaxy_hard/mge/samplers/nautilus.py --leg a100_nautilus_live500 --local --pilot-max-calls 300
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
    raise SystemExit(run_search(sampler="nautilus"))
