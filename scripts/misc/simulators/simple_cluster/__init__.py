"""The seven-image Simple cluster fixture from the reviewed autolens_visualization gallery.

Copied unchanged from ``autolens_profiling/simple_cluster/`` (main at 99618e530; the files last
changed in 16cd0d288), which took them from the gallery's ``dataset/cluster/simple`` at
:data:`GALLERY_REVISION`. ``scripts/misc/simulators/cluster.py --instrument simple`` copies them
into ``dataset/cluster/simple``, so this repo fits byte-for-byte the dataset the profiling cluster
cells time. The files are pinned by sha256 (:data:`SHA256`); the simulator refuses an edited copy.
"""

from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
GALLERY_REVISION = "017c8673aba5a579b2cba3318a3d1bae34b9b595"
GALLERY_DATASET = "dataset/cluster/simple"
PROFILING_REVISION = "99618e530"
INPUTS = ("point_datasets.csv", "scaling_galaxies.csv", "tracer.json")
#: sha256 of each pinned input (identical to autolens_profiling's copies).
SHA256 = {
    "point_datasets.csv": "9d8b03c6bc34851c695211a10f8979d8418693c5c869ab69eee609c4399b122a",
    "scaling_galaxies.csv": "2dc654e8113e4d931e1132c052b1e65dc0e4503bc068ab338ea2e8de46476084",
    "tracer.json": "26cd35dc529dc5672c9bf4a486c24410e2690a593b1f0328d352239d29c06573",
}

#: The reference velocity dispersion the gallery scales the ten members from (km/s): each
#: member's sigma is ``sigma_ref * sigma_member / SIGMA_REF`` (``simple_cluster.lens_model``).
SIGMA_REF = 85.0
#: The family sizes of ``point_datasets.csv`` (five images at z = 1, two at z = 2).
FAMILY_SIZES = {"point_0": 5, "point_1": 2}
