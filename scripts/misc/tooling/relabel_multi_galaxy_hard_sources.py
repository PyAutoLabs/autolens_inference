"""Put committed multi_galaxy_hard rows that swapped their two sources back into truth order.

autolens_inference#79. Rows run before the source-centre priors gave both z = 1.0 sources the
same broad centre prior, so a run could land on either labelling. This one-off pass applies
``_multi_galaxy_hard.relabel_sources`` to every committed ``multi_galaxy_hard/mge/hst`` sampler
row: a row whose posterior is clearly in the swapped labelling has its ``source_0`` /
``source_1`` posterior and max-likelihood entries swapped and ``source_labels_relabelled`` set;
every other row (truth order, wrong mode, no posterior) is left as it is.

    python scripts/misc/tooling/relabel_multi_galaxy_hard_sources.py --check   # exit 1 if a row would change
    python scripts/misc/tooling/relabel_multi_galaxy_hard_sources.py --write
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())
sys.path.insert(0, str(ROOT / "scripts" / "misc"))

from searches import _multi_galaxy_hard as mgh  # noqa: E402

ROWS = ROOT / "results" / "multi_galaxy_hard" / "mge" / "hst" / "samplers"


def rows_to_relabel() -> list[tuple[Path, dict]]:
    """Every committed row that :func:`relabel_sources` would change, relabelled."""
    changed = []
    for path in sorted(ROWS.rglob("search.json")):
        row = json.loads(path.read_text())
        if mgh.relabel_sources(row):
            changed.append((path, row))
    return changed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="exit 1 if any row would change")
    mode.add_argument("--write", action="store_true", help="relabel the rows in place")
    args = parser.parse_args(argv)

    changed = rows_to_relabel()
    for path, row in changed:
        print(f"{'relabelled' if args.write else 'would relabel'}: {path.relative_to(ROOT)}")
        if args.write:
            mgh.write_row(path, row)
    if args.check and changed:
        return 1
    if not changed:
        print("every multi_galaxy_hard/mge row is in truth source order")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
