"""The Pandora (Abell 2744) cluster fixture from the reviewed autolens_visualization gallery.

Copied from ``autolens_profiling/pandora_cluster/`` (main at 99618e530; the files last changed in
16cd0d288): the three CSVs unchanged, and the constants, member scaling relation and checks of
its ``__init__.py`` and ``_profile_cli.validate_pandora_cluster``. Nothing is imported across
repositories at run time.

The CSVs are the gallery's ``dataset/cluster/a2744`` inputs at :data:`GALLERY_REVISION`, pinned
by sha256 (:data:`SHA256`). The **reference model** is the gallery's fixed starting configuration
(``scripts/cluster_pandora/visualization.py`` at that revision): the dPIE pair and NFW host of
``mass.csv`` at their listed values, plus all 188 luminosity-scaled members with
sigma = 150 * L**0.25 km/s and r_cut = 5 * L**0.7 arcsec. Pandora is observed data, so this is a
starting model, not a truth.
"""

from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
GALLERY_REVISION = "017c8673aba5a579b2cba3318a3d1bae34b9b595"
GALLERY_SCRIPT = "scripts/cluster_pandora/visualization.py"
GALLERY_DATASET = "dataset/cluster/a2744"
PROFILING_REVISION = "99618e530"
INPUTS = ("point_datasets.csv", "mass.csv", "scaling_galaxies.csv")
#: sha256 of each pinned input at :data:`GALLERY_REVISION`.
SHA256 = {
    "point_datasets.csv": "3b9ac6717cd6c947935f48595cd9e85ad06b48e10eed50d76e49de668efad012",
    "mass.csv": "9de04392411dd3baca6c814444c4562e499398a6e4802ea90a28d1265fb4ba6c",
    "scaling_galaxies.csv": "520a9410962b0511d3040e295f7ba0668611bbae7e3a4c0e3b7b92144197d55c",
}

# The gallery's member scaling relation (visualization.py, copied).
SIGMA_REF = 150.0
SIGMA_EXPONENT = 0.25
R_CUT_REF = 5.0
R_CUT_EXPONENT = 0.7
LENS_REDSHIFT = 0.308
H0 = 67.66
OM0 = 0.30966

#: The family sizes of ``point_datasets.csv`` (24 positions in seven families).
FAMILY_SIZES = {
    "point_0": 3,
    "point_1": 4,
    "point_2": 4,
    "point_3": 3,
    "point_4": 3,
    "point_5": 3,
    "point_6": 4,
}


def check_inputs(directory: Path) -> None:
    """Stop with the offending path when an input is missing or not the pinned file."""
    import hashlib

    recovery = (
        f"Restore it from autolens_visualization {GALLERY_DATASET} at {GALLERY_REVISION} "
        "(scripts/misc/simulators/pandora_cluster/__init__.py)."
    )
    for filename in INPUTS:
        path = Path(directory) / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing Pandora input: {path}. {recovery}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != SHA256[filename]:
            raise ValueError(
                f"{path} does not match the reviewed Pandora gallery fixture "
                f"(sha256 {digest}). {recovery}"
            )


def main_galaxies(directory: Path = DIRECTORY) -> list:
    """The dPIE pair and NFW host of ``mass.csv``, read as the gallery reads them."""
    import autolens as al

    mass = al.galaxy_models_from_csv(file_path=Path(directory) / "mass.csv", family="mass")
    models = al.galaxy_af_models_from_csv_tables(mass)
    main = [model.instance_from_prior_medians() for model in models.values()]
    kinds = [type(getattr(g, "mass", None) or getattr(g, "dark", None)).__name__ for g in main]
    if kinds != ["dPIEMassSph", "dPIEMassSph", "NFWMCRLudlowSph"]:
        raise ValueError(f"{directory}/mass.csv: expected a dPIE pair then an NFW host, {kinds}")
    return main


def load(directory: Path = DIRECTORY) -> dict:
    """The checked fixture: ``dataset_list`` (seven families), ``members`` (the member table) and
    ``main`` (dPIE pair + NFW host)."""
    import autolens as al

    check_inputs(directory)
    members = al.galaxy_table_from_csv(file_path=Path(directory) / "scaling_galaxies.csv")
    dataset_list = al.list_from_csv(file_path=Path(directory) / "point_datasets.csv")
    sizes = {d.name: len(d.positions) for d in dataset_list}
    if sizes != FAMILY_SIZES:
        raise ValueError(f"{directory}: family sizes {sizes} != {FAMILY_SIZES}")
    return {"dataset_list": dataset_list, "members": members, "main": main_galaxies(directory)}
