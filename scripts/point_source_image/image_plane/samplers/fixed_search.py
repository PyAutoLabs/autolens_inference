"""
Fixed single-search problem: point_source_image/image_plane/simple
==================================================================

One search (Nautilus, the baseline, or af.NSS) of the fixed comparison problem of the
``point_source_image/image_plane/simple`` setup: a fixed model, fixed priors and the setup's simulator dataset, no SLaM
chaining, so every sampler fits the same likelihood (autolens_inference#81, PyAutoInsight
phase 2a). The problem, the samplers and the row live in
``scripts/misc/searches/_fixed_problem.py``; this leaf is a name.

    python3 scripts/point_source_image/image_plane/samplers/fixed_search.py --sampler nss --seed 0

A laptop pilot (row and fit.png under the gitignored ``output/autolens/pilot/``)::

    python3 scripts/point_source_image/image_plane/samplers/fixed_search.py --sampler nautilus --local --pilot-max-calls 300
"""

import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/misc")]

from searches._fixed_problem import run_problem  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run_problem("point_source_image/image_plane/simple"))
