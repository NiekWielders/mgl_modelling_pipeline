# MGL modelling pipeline

A semi-automated [PyAutoLens](https://github.com/PyAutoLabs/PyAutoLens) pipeline for modelling
**multi-galaxy lenses (MGLs)**: strong gravitational lenses with two or more lens galaxies within the
Einstein radius. It models the light and mass of every lens galaxy individually and reconstructs the
lensed source on a pixelised grid. It was used to model the 186 MGL candidates of Euclid DR1 and Q1
in *Euclid Data Release 1 (DR1): Multi-galaxy lensing* (Euclid Collaboration: Wielders et al., in prep.).

**The modelling results of all 186 systems can be browsed and downloaded at
<https://niekwielders.github.io/euclid_mgl_lenses/>.**

## Contents

```
scripts/mgl/
    mgl_slam_pipeline.py      the pipeline: every stage, model and the extra / scaling-galaxy treatment
    mgl_slam.py               fit one lens locally
    mgl_slam_batch.py         fit one lens from the command line (used by the HPC array jobs)
    data_preparation/
        gui_preprocessing.py  GUI to mark lens-galaxy centres, source positions and extra masks
        scribbler.py          the spray-paint masking tool used by the GUI
        start_here.py         the standards a dataset must meet before modelling
        azulero_rgb.py        RGB previews for the larger (30" x 30") cut-outs
        mgl_selection.py      selection of the MGL candidates from the visual-inspection votes
        rename_to_coordinate_names.py  renames datasets to JHHMMSS.sss+DDMMSS.ss names
hpc/batch_gpu/                SLURM scripts to fit a whole sample as a GPU array job
config/                       PyAutoFit / PyAutoLens configuration
dataset/
    euclid_dr1/C1, C2, C3/    the 179 DR1 systems, prepared and ready to model
    euclid_q1/C1, C2, C3/     the 7 Q1 systems
activate.sh                   activates the Python environment (edit it to point at yours)
```

The categories are set by the number of main lens galaxies: **C1** one, **C2** two, **C3** more
than two.

## Installation

The pipeline runs on the JAX implementation of PyAutoLens, preferably on a GPU:

```bash
python -m venv .venv
source .venv/bin/activate
pip install "autolens[jax]" numba
```

`activate.sh` activates `.venv` in this folder by default; edit it, or set `PYAUTO_HPC_BASE`, if your
environment lives elsewhere. `azulero_rgb.py` calls azulero (`azul`, CNES), which needs numpy >= 2 and so runs from a
separate environment.

## Datasets

Each system is a folder `dataset/<sample>/<category>/<name>/`:

| File | Content |
|---|---|
| `<name>.fits` | the multi-band cut-out: image (`_BGSUB` or `_FLUX`), noise map (`_RMS`) and PSF (`_PSF`) for VIS, NISP Y/J/H and, for 146 of the 179 DR1 systems, ground-based bands (DECam, or HSC with MegaCam and Pan-STARRS). Only VIS is modelled. |
| `info.json` | pixel scale, mask radius and mask centre |
| `main_lens_centres.json` | centres of the main lens galaxies (required) |
| `positions.json` | positions of the lensed source images (required) |
| `extra_galaxies_centres.json` | centres of the extra galaxies (optional) |
| `scaling_galaxies_centres.json` | centres of the scaling-relation galaxies (optional) |
| `extra_masking.fits` | regions masked out of the fit (optional) |
| `rgb_0.*`, `rgb_1.*` | RGB previews used by the GUI |
| `gui_preprocessing_summary.png` | summary of the selected centres, positions and masks |

`dataset/euclid_dr1/coordinate_name_map.csv` maps the coordinate names to the original Euclid tile
names of the ECLIPSE catalogue.

## Usage

### 1. Prepare a dataset

Set `dataset_name` and `dataset_path` at the top of `gui_preprocessing.py`, then run it from its own
folder (the dataset path is relative to it):

```bash
cd scripts/mgl/data_preparation
python gui_preprocessing.py
```

The GUI asks for the main lens centres, extra galaxy centres, scaling-relation galaxy centres and
source positions (double-click to mark each), then opens the spray-paint tool for extra masking
(Esc to finish). The datasets in `dataset/` have all been through this step already.

### 2. Fit one lens

Set `sample_name`, `category` and `dataset_name` in `scripts/mgl/mgl_slam.py`, then:

```bash
source activate.sh
python scripts/mgl/mgl_slam.py
```

The pipeline runs the stages `lens_light[1]` → `lens_light[2]` → `source_lp[1]` → `source_pix[1]` →
`source_pix[2]` → `light[1]` → `mass_total[1]`, and writes the results to
`output/<category>/<name>/`. The final model is the `mass_total[1]` stage.

### 3. Fit a whole sample on a SLURM cluster

```bash
export PROJECT_DIR=/path/to/mgl_modelling_pipeline
cd hpc/batch_gpu
sbatch submit_mgl_batch.sh euclid_dr1          # every category
sbatch submit_mgl_batch.sh euclid_dr1 C1 C2    # only C1 and C2
```

`submit_mgl_batch.sh` lists every dataset that has both `main_lens_centres.json` and
`positions.json`, then submits `mgl_batch.sh` as an array job with one GPU task per lens. Adjust the
`#SBATCH` lines (partition, memory, time, email) and `MAX_CONCURRENT` to your cluster.

## Citation

If you use this pipeline or its results, please cite the MGL paper (Euclid Collaboration: Wielders et
al., in prep.) and the PyAutoLens papers listed in the
[PyAutoLens repository](https://github.com/PyAutoLabs/PyAutoLens). The imaging data are from Euclid
DR1 and Q1; please acknowledge the Euclid Consortium as described in the Euclid data release policy.

## Licence

MIT; see [LICENSE](LICENSE).
