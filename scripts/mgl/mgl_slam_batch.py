"""
SLaM (Source, Light and Mass): Multi-Galaxy Lens (MGL) — Batch Entry Point
=========================================================================

Fit one multi-galaxy strong lens named on the command line, using the SLaM pipeline in
`mgl_slam_pipeline.py`. This is the HPC counterpart of `mgl_slam.py`, which hardcodes its dataset
for interactive use.

Driven one dataset per array task by `hpc/batch_gpu/mgl_batch.sh`:

    python3 scripts/mgl/mgl_slam_batch.py --sample=<sample> --category=<category> --dataset=<dataset>

The science lives entirely in `mgl_slam_pipeline.py` — the pipeline stages, the extra- and
scaling-galaxy treatment and the model definitions are documented there. This file only parses
which dataset to fit.

__Contents__

**Imports:** The shared pipeline module, imported from this script's own directory.
**HPC Interface:** `parse_fit_args()` and `__main__` — the batch scripts in `hpc/batch_gpu/` depend
on this interface.
"""

"""
__Imports__

`mgl_slam_pipeline` sits alongside this file. Running `python3 scripts/mgl/mgl_slam_batch.py`
already puts that directory on `sys.path`, but the insert below keeps the import working under an
isolated-mode interpreter (`python3 -P`, `PYTHONSAFEPATH`) as well — and the batch scripts invoke
this file by absolute path from a shared HPC checkout.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mgl_slam_pipeline as pipeline


"""
__HPC Interface__

`parse_fit_args()` reads the `--sample` / `--category` / `--dataset` triple the batch scripts
pass. Each keeps a default so the script still
runs with no arguments during local debugging.

`--category` is the classification subdirectory (`C1`, `C2`, `C3`, `dspl`, `no_lens`) the lens was
sorted into; it locates the data as `dataset/<sample>/<category>/<dataset>/` and prefixes the
output as `output/<category>/<dataset>/`. It is optional: omitting it (or passing `""`) means a
lens sitting directly under `dataset/<sample>/`, whose output goes to `output/mgl/<dataset>/`.
"""


def parse_fit_args():
    """
    Parse the sample, category and dataset names from the command line.

    Returns
    -------
    tuple
        (sample_name, category, dataset_name)
    """
    parser = argparse.ArgumentParser(description="PyAutoLens MGL SLaM Pipeline")

    parser.add_argument(
        "--sample",
        metavar="name",
        required=False,
        default="euclid_dr1",
        help="Sample subdirectory inside dataset/ containing the dataset.",
    )
    parser.add_argument(
        "--category",
        metavar="name",
        required=False,
        default="",
        help=(
            "Classification subdirectory inside dataset/<sample>/ holding the dataset, e.g. C1. "
            "Also prefixes the output path. Omit for a dataset directly under dataset/<sample>/."
        ),
    )
    parser.add_argument(
        "--dataset",
        metavar="name",
        required=False,
        default="J035606.398-470920.45",
        help="Name of the dataset subdirectory inside dataset/<sample>/<category>/.",
    )

    args = parser.parse_args()

    return args.sample, args.category, args.dataset


if __name__ == "__main__":
    sample_name, category, dataset_name = parse_fit_args()

    mass_result = pipeline.run(
        sample_name=sample_name,
        category=category,
        dataset_name=dataset_name,
    )
