"""
Rename MGL Datasets to Astronomical Coordinate Names
====================================================

The `euclid_dr1` systems are named after the Euclid tile and the decimal sky coordinates they
were extracted with, e.g. `Tile102011963RA0225548842467DECNEG0591651448092`. This script converts
each of those into the compact source name astronomers (and papers) use,

    JHHMMSS.sss±DDMMSS.ss

e.g. `J013013.172-590954.52`, renaming both the dataset directory and the `<name>.fits` file
inside it. That is the convention `dataset/euclid_q1/` already follows
(`J041152.445-481706.95`), so this brings the two samples in line.

The rename is a **dry run by default** — it prints the mapping and stops. Pass `--apply` to
perform it. Every rename is recorded in `dataset/<sample>/coordinate_name_map.csv`, because the
new name drops the Euclid tile ID and that provenance is otherwise unrecoverable.

    python3 scripts/mgl/data_preparation/rename_to_coordinate_names.py
    python3 scripts/mgl/data_preparation/rename_to_coordinate_names.py --apply

__Contents__

**Imports:** Standard library only; this script touches paths, not lens models.
**Coordinate Names:** `coordinate_name_from()` — the decimal-degrees → sexagesimal conversion.
**Discovery:** Walking `dataset/<sample>/` for dataset directories, categorised or not.
**Rename Plan:** Building the old → new mapping and refusing to proceed on a collision.
**Apply:** Performing the renames and recording the mapping.
**CLI:** Argument parsing and the dry-run / apply switch.
"""

"""
__Imports__

Annotations are spelled with `typing` rather than `from __future__ import annotations`, which
Python only accepts directly after the module docstring — ahead of the section headings below.
"""
import argparse
import csv
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

"""
__Coordinate Names__

The dataset name ends in decimal degrees split across a fixed 3-digit whole part and a variable
fractional part, with `NEG` marking a southern declination:

    Tile102011963 RA 022 5548842467 DEC NEG 059 1651448092
                     └ 22.5548842467 deg    └ -59.1651448092 deg

Right ascension is expressed in hours in a source name (15 deg = 1 hour), declination in degrees,
arcminutes and arcseconds. Both conversions go through integers first — milliseconds of time and
hundredths of an arcsecond — and **truncate** rather than round, the convention the official
ECLIPSE catalogue (`euclj_name` in `ECLIPSE_object_catalogue.csv`) follows; truncation reproduces
every one of its 26,662 names from `RA_obj`/`DEC_obj`.

The name is only as official as the coordinates fed in: a cut-out centred away from the
catalogue's `RA_obj`/`DEC_obj` gives a different name. For a DR1 system, take `euclj_name` from
the catalogue (matched on `id_str_for_cutout`) in preference to this conversion.
"""

COORDINATE_PATTERN = re.compile(
    r"RA(?P<ra_deg>\d{3})(?P<ra_frac>\d+)"
    r"DEC(?P<negative>NEG)?(?P<dec_deg>\d{3})(?P<dec_frac>\d+)$"
)


def coordinate_name_from(dataset_name: str, latex_minus: bool = False) -> str:
    """
    Convert a Euclid dataset name carrying decimal sky coordinates into a compact source name.

    Parameters
    ----------
    dataset_name
        A name ending in `RA<ddd><frac>DEC[NEG]<ddd><frac>`, e.g.
        `Tile102011963RA0225548842467DECNEG0591651448092`.
    latex_minus
        If `True`, a southern declination is signed with the LaTeX minus `$-$` for use in a paper
        table. Leave `False` for anything that becomes a path — `$` in a directory name is legal
        but needs quoting in every shell command that touches it.

    Returns
    -------
    str
        The source name, e.g. `J013013.172-590954.52`.

    Raises
    ------
    ValueError
        If `dataset_name` carries no `RA...DEC...` coordinates.
    """
    match = COORDINATE_PATTERN.search(dataset_name)

    if match is None:
        raise ValueError(
            f"No RA/DEC coordinates found at the end of '{dataset_name}'; expected a name like "
            f"'Tile102011963RA0225548842467DECNEG0591651448092'."
        )

    ra_degrees = float(f"{match.group('ra_deg')}.{match.group('ra_frac')}")
    dec_degrees = float(f"{match.group('dec_deg')}.{match.group('dec_frac')}")

    ra_milliseconds = math.floor(ra_degrees / 15.0 * 3600.0 * 1000.0)
    ra_milliseconds %= 24 * 3600 * 1000

    ra_hours, remainder = divmod(ra_milliseconds, 3600 * 1000)
    ra_minutes, remainder = divmod(remainder, 60 * 1000)
    ra_seconds = remainder / 1000.0

    dec_centiarcseconds = math.floor(dec_degrees * 3600.0 * 100.0)

    dec_whole_degrees, remainder = divmod(dec_centiarcseconds, 3600 * 100)
    dec_arcminutes, remainder = divmod(remainder, 60 * 100)
    dec_arcseconds = remainder / 100.0

    if match.group("negative"):
        dec_sign = "$-$" if latex_minus else "-"
    else:
        dec_sign = "+"

    return (
        f"J{ra_hours:02d}{ra_minutes:02d}{ra_seconds:06.3f}"
        f"{dec_sign}{dec_whole_degrees:02d}{dec_arcminutes:02d}{dec_arcseconds:05.2f}"
    )


"""
__Discovery__

A sample holds dataset directories either inside a classification subdirectory
(`dataset/euclid_dr1/C1/<dataset>/`) or directly beneath it, and `euclid_dr1` currently holds
both. A leaf dataset directory carries its own `<name>.fits` plus `info.json`; a classification
directory carries neither, which is the same test `hpc/batch_gpu/submit_mgl_batch.sh` uses to
walk the sample.
"""


def is_dataset_dir(path: Path) -> bool:
    """Whether `path` is a dataset directory rather than a classification directory."""
    return (path / f"{path.name}.fits").is_file() or (path / "info.json").is_file()


def dataset_dirs_in(sample_root: Path) -> List[Path]:
    """Every dataset directory in `sample_root`, categorised or not, in sorted path order."""
    dataset_dirs = []

    for path in sorted(p for p in sample_root.iterdir() if p.is_dir()):
        if is_dataset_dir(path):
            dataset_dirs.append(path)
        else:
            dataset_dirs.extend(
                sorted(p for p in path.iterdir() if p.is_dir() and is_dataset_dir(p))
            )

    return dataset_dirs


"""
__Rename Plan__

The plan is built in full and validated before a single directory moves, so a collision cannot
leave the sample half-renamed. Two systems closer than the ~15 mas / 10 mas printed precision
would map to the same source name; that is astrophysically unlikely but silently destructive, so
it aborts rather than merges. A directory already carrying a coordinate name is left alone,
making the script safe to re-run.
"""


def rename_plan_for(dataset_dirs: List[Path]) -> Tuple[List[Tuple[Path, str]], List[Path]]:
    """
    Build the (directory, new_name) plan.

    Returns
    -------
    tuple
        (plan, skipped) — `skipped` holds directories whose names carry no coordinates, i.e.
        those already renamed by an earlier run.
    """
    plan: List[Tuple[Path, str]] = []
    skipped: List[Path] = []

    for path in dataset_dirs:
        try:
            new_name = coordinate_name_from(path.name)
        except ValueError:
            skipped.append(path)
            continue

        if new_name != path.name:
            plan.append((path, new_name))

    return plan, skipped


def collisions_in(plan: List[Tuple[Path, str]]) -> List[str]:
    """Return a message per new name that is claimed twice, or that already exists on disk."""
    claimed: Dict[Path, Path] = {}
    messages: List[str] = []

    for path, new_name in plan:
        target = path.parent / new_name

        if target in claimed:
            messages.append(
                f"{claimed[target].name} and {path.name} both map to {new_name} in {path.parent}"
            )
        elif target.exists():
            messages.append(f"{path.name} maps to {new_name}, which already exists in {path.parent}")

        claimed[target] = path

    return messages


"""
__Apply__

Each dataset directory holds exactly one name-bearing file, `<name>.fits` — everything else
(`info.json`, `positions.json`, `rgb_0.jpg`, …) has a fixed name. The loop still renames any
entry whose name starts with the old dataset name, so a future `<name>_something` file follows
along. The contents of the directory are renamed before the directory itself, so an interrupted
run leaves the old directory name pointing at consistent contents.
"""


def apply_rename(path: Path, new_name: str) -> Path:
    """Rename the `<name>`-bearing files inside `path`, then `path` itself. Returns the new path."""
    old_name = path.name

    for entry in sorted(path.iterdir()):
        if entry.name.startswith(old_name):
            entry.rename(path / f"{new_name}{entry.name[len(old_name):]}")

    new_path = path.parent / new_name
    path.rename(new_path)

    return new_path


def write_name_map(map_path: Path, sample_root: Path, plan: List[Tuple[Path, str]]) -> None:
    """
    Record the old → new mapping, merging with any mapping from an earlier run.

    The coordinate name drops the Euclid tile ID the old name carried, so this file is the only
    remaining link between a dataset and the tile it was extracted from.
    """
    rows: Dict[str, Tuple[str, str]] = {}

    if map_path.is_file():
        with open(map_path, "r", newline="") as f:
            for row in csv.DictReader(f):
                rows[row["old_name"]] = (row["category"], row["new_name"])

    for path, new_name in plan:
        category = "" if path.parent == sample_root else path.parent.name
        rows[path.name] = (category, new_name)

    with open(map_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "old_name", "new_name"])
        for old_name in sorted(rows):
            category, new_name = rows[old_name]
            writer.writerow([category, old_name, new_name])


"""
__CLI__
"""


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rename MGL dataset folders and their .fits files to coordinate source names."
    )
    parser.add_argument(
        "--sample",
        metavar="name",
        default="euclid_dr1",
        help="Sample subdirectory inside dataset/ to rename (default: euclid_dr1).",
    )
    parser.add_argument(
        "--dataset-root",
        metavar="path",
        default=None,
        help="Path to dataset/ (default: the dataset/ directory of this checkout).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Perform the renames. Without it the mapping is printed and nothing changes.",
    )

    args = parser.parse_args(argv)

    dataset_root = (
        Path(args.dataset_root)
        if args.dataset_root is not None
        else Path(__file__).resolve().parents[3] / "dataset"
    )
    sample_root = dataset_root / args.sample

    if not sample_root.is_dir():
        print(f"Sample directory not found: {sample_root}")
        return 1

    plan, skipped = rename_plan_for(dataset_dirs_in(sample_root))

    if skipped:
        print(f"{len(skipped)} dataset(s) carry no RA/DEC coordinates and are left alone:")
        for path in skipped:
            print(f"  {path.relative_to(sample_root)}")

    if not plan:
        print(f"Nothing to rename in {sample_root}.")
        return 0

    print(f"{len(plan)} dataset(s) to rename in {sample_root}:")
    for path, new_name in plan:
        prefix = "" if path.parent == sample_root else f"{path.parent.name}/"
        print(f"  {prefix}{path.name}")
        print(f"    -> {prefix}{new_name}   (and {new_name}.fits)")

    messages = collisions_in(plan)

    if messages:
        print(f"\nRefusing to rename — {len(messages)} name collision(s):")
        for message in messages:
            print(f"  {message}")
        return 1

    if not args.apply:
        print("\nDry run — nothing changed. Re-run with --apply to perform the renames.")
        return 0

    map_path = sample_root / "coordinate_name_map.csv"
    write_name_map(map_path, sample_root, plan)

    for path, new_name in plan:
        apply_rename(path, new_name)

    print(f"\nRenamed {len(plan)} dataset(s). Mapping written to {map_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
