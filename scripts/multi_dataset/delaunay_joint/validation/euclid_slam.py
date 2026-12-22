"""
SLaM Delaunay: Euclid multi-dataset (joint inversion)
=====================================================

The ``multi_dataset/delaunay_joint`` likelihood's validation chain (joint-inversion 4c,
autolens_inference#91): the five stages of ``multi_dataset/delaunay``, each one
``al.AnalysisImagingJoint`` over four Euclid exposures of one lens instead of an
``af.FactorGraphModel``, so all exposures share one source reconstruction. The stages, which of
them evaluate the profiled likelihood, and the exposures are in
``scripts/misc/slam/_multi_dataset_joint.py``.

    python3 scripts/multi_dataset/delaunay_joint/validation/euclid_slam.py \
        --backend numba_cpu --inversion sparse --config-name hpc_ral_numba_cpu_sparse_fp64 --seed 0

The row lands under
``results/multi_dataset/delaunay_joint/euclid/validation/default/<setup_id>/seed_<n>/``. The leaf
is named for its instrument because the wall gate reads the leaf of a cell as the instrument it
runs.
"""

import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
for _path in (str(_ROOT), str(_ROOT / "scripts" / "misc")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from slam._core import run_family  # noqa: E402
from slam._multi_dataset_joint import FAMILY_DELAUNAY_JOINT  # noqa: E402

from _inference_cli import MESH_PIXELS_STANDARD  # noqa: E402

if __name__ == "__main__":
    sys.exit(
        run_family(
            FAMILY_DELAUNAY_JOINT,
            default_instrument="euclid",
            default_mesh="delaunay",
            default_mesh_pixels=MESH_PIXELS_STANDARD["delaunay"],
        )
    )
