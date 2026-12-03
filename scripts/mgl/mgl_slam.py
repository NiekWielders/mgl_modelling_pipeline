"""
SLaM (Source, Light and Mass): Multi-Galaxy Lens (MGL) — Local Entry Point
=========================================================================

Fit one multi-galaxy strong lens, named below, using the SLaM pipeline in
`mgl_slam_pipeline.py`. This is the interactive / local counterpart of `mgl_slam_batch.py`,
which takes its dataset from the command line for HPC array runs.

The science lives entirely in `mgl_slam_pipeline.py` — the pipeline stages, the extra- and
scaling-galaxy treatment and the model definitions are documented there. This file only chooses
which dataset to fit.

__Contents__

**Imports:** The shared pipeline module, imported from this script's own directory.
**Dataset:** The sample, category and dataset to fit; `pixel_scale`, `mask_radius` and
`mask_centre` are read from that dataset's `info.json`.
**Run:** Execute every SLaM stage in order.
"""

"""
__Imports__

`mgl_slam_pipeline` sits alongside this file. Running `python3 scripts/mgl/mgl_slam.py` already
puts that directory on `sys.path`, but the insert below keeps the import working under an
isolated-mode interpreter (`python3 -P`, `PYTHONSAFEPATH`) as well.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mgl_slam_pipeline as pipeline

"""
__Dataset__

The lens to fit, as `dataset/<sample_name>/<category>/<dataset_name>/`. Everything else about the
dataset — `pixel_scale`, `mask_radius` and `mask_centre` — is read from that directory's
`info.json`, so switching lens means changing only the names below.

`category` is the classification the lens was sorted into (`C1`, `C2`, `C3`, `dspl`, `no_lens`).
It also prefixes the output, so results land in `output/<category>/<dataset_name>/`. Set it to
`""` for a lens sitting directly under `dataset/<sample_name>/`, which then writes to
`output/mgl/<dataset_name>/`.
"""
sample_name = "euclid_dr1"
category = "C1"
dataset_name = "J050941.300-444409.18"

"""
__Run__

Execute the full SLaM pipeline: `lens_light[1]` → `lens_light[2]` → `source_lp[1]` →
`source_pix[1]` → `source_pix[2]` → `light[1]` → `mass_total[1]`.
"""
if __name__ == "__main__":
    mass_result = pipeline.run(
        sample_name=sample_name,
        category=category,
        dataset_name=dataset_name,
    )
