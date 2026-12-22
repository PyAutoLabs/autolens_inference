"""
Cluster modeling: pandora, source-plane solved chi-squared
==========================================================

``modeling.py`` of this likelihood on Pandora (Abell 2744): the same family
(``scripts/misc/slam/_cluster.py``), defaulting to ``--instrument pandora``. It is its own leaf
because the wall gate derives a submit's cell from the script it runs (AGENTS.md): Pandora's
seven families and 188 members cost more per evaluation than Simple, so a Pandora submit must not
inherit Simple's measured rate. Its cell is ``cluster/search/pandora_source_plane``
(``scripts/misc/wall/check_submits.LEGACY_CELLS``).

    python3 scripts/cluster/source_plane/validation/pandora_modeling.py \
        --backend jax_cpu --inversion na --config-name local_jax_cpu_na_fp64 --seed 0
"""

import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
for _path in (str(_ROOT), str(_ROOT / "scripts" / "misc")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from slam._cluster import SOURCE_PLANE  # noqa: E402
from slam._core import run_family  # noqa: E402

if __name__ == "__main__":
    sys.exit(run_family(SOURCE_PLANE, default_instrument="pandora"))
