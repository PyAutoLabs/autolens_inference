"""
Fixed single-search problem: interferometer/rectangular/sma
===========================================================

One search (Nautilus, the baseline, or af.NSS) of the fixed comparison problem of the
``interferometer/rectangular/sma`` setup: a fixed model, fixed priors, a fixed pixelized source (truth adapt image,
fixed regularization) and the setup's simulator dataset, no SLaM chaining, so every sampler fits
the same likelihood (autolens_inference#83, PyAutoInsight phase 2b). The problem, the samplers
and the row live in ``scripts/misc/searches/_fixed_problem.py``; this leaf is a name.

    python3 scripts/interferometer/rectangular/samplers/fixed_search.py --sampler nss --seed 0

A laptop pilot (row and fit.png under the gitignored ``output/autolens/pilot/``)::

    python3 scripts/interferometer/rectangular/samplers/fixed_search.py --sampler nautilus --local --pilot-max-calls 300
"""

import sys
from pathlib import Path

# This folder holds sampler leaves named after their samplers (nautilus.py): off sys.path, so
# ``import nautilus`` finds the package, not the leaf.
_HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _HERE]
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/misc")]

from searches._fixed_problem import run_problem  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run_problem("interferometer/rectangular/sma"))
