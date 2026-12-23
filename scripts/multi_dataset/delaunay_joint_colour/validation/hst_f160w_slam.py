"""
SLaM Delaunay: HST F814W and F160W (joint inversion, colour regularization)
===========================================================================

The ``multi_dataset/delaunay_joint_colour`` likelihood's validation chain (joint-inversion 8c,
autolens_inference#93): the five stages of ``multi_dataset/delaunay_joint``, each one
``al.AnalysisImagingJoint`` over two wavebands. Each band has its own source reconstruction on one
mesh, and a colour regularization links them. The stages and which parameters are free in each are
in ``scripts/misc/slam/_multi_dataset_joint_colour.py``.

    python3 scripts/multi_dataset/delaunay_joint_colour/validation/hst_f160w_slam.py \
        --backend jax_gpu --inversion dense --config-name hpc_a100_dense_fp64 --seed 0

The row lands under
``results/multi_dataset/delaunay_joint_colour/hst_f160w/validation/default/<setup_id>/seed_<n>/``.
"""

import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
for _path in (str(_ROOT), str(_ROOT / "scripts" / "misc")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from slam._core import run_family  # noqa: E402
from slam._multi_dataset_joint_colour import FAMILY_DELAUNAY_JOINT_COLOUR  # noqa: E402

from _inference_cli import MESH_PIXELS_STANDARD  # noqa: E402

if __name__ == "__main__":
    sys.exit(
        run_family(
            FAMILY_DELAUNAY_JOINT_COLOUR,
            default_instrument="hst_f160w",
            default_mesh="delaunay",
            default_mesh_pixels=MESH_PIXELS_STANDARD["delaunay"],
        )
    )
