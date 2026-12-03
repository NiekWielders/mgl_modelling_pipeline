"""
RGB Previews For The Larger Cut-Outs
====================================

Render `rgb_0.jpg` and `rgb_1.jpg` colour previews for systems whose FITS cut-out is larger than
the 10" x 10" JPEGs that ship with the ECLIPSE sample, so the RGB panel of the GUI
(`gui_preprocessing.py`) covers the same field as the data beside it.

The ECLIPSE previews come in two colour schemes: `rgb_0`, a hard stretch that brings out faint
emission at the cost of a noisy background, and `rgb_1`, a gentler stretch with a dark background
and saturated colours. Their recipe is not documented, so they are reproduced with azulero
(`azul process`, Basset, CNES) using settings fitted to the existing JPEGs (see __Settings__).

A third preview, `rgb_2`, is azul's own rendering with its white point auto-tuned (`-w 0`) and
every other setting at its default. It does not imitate ECLIPSE: its background stays close to
black, where the two fitted schemes lift it to match the ECLIPSE JPEGs.

Each system needs its bands split into `bands/<name>_<BAND>_BGSUB.fits` first. The original
10" JPEGs are kept, renamed to `rgb_0_10arcsec.jpg` / `rgb_1_10arcsec.jpg`. Systems are found by
name anywhere under `dataset/euclid_dr1/`, so they can sit in a category folder or not.

    ~/venvs/azulero/bin/python scripts/mgl/data_preparation/azulero_rgb.py <name> [<name> ...]
    ~/venvs/azulero/bin/python scripts/mgl/data_preparation/azulero_rgb.py <name> [<name> ...] --schemes rgb_2

azulero needs numpy >= 2, so it runs from its own venv (`~/venvs/azulero`).

__Contents__

**Imports:** azulero is called as a command; this script only handles files.
**Settings:** The azul settings fitted to each ECLIPSE colour scheme, and the auto-tuned `rgb_2`.
**Orientation:** Why each render is flipped before it is saved.
**Render:** Rendering, converting and writing the previews of one system.
"""

"""
__Imports__
"""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

"""
__Settings__

Fitted to six DR1 systems whose FITS cut-out and ECLIPSE JPEGs cover the same 10" field: each
system was rendered with candidate settings and compared pixel by pixel with its `rgb_0.jpg` and
`rgb_1.jpg`, minimising the root-mean-square difference on the 0-255 scale. A coarse grid was
followed by a local search that steps each setting up and down until no step improves the match.
All other azul options keep their defaults (zero points, band scaling, sharpening, hue, curves).

The match is close but not exact: the residual difference is quoted beside each scheme, against
49 (`rgb_0`) and 26 (`rgb_1`) for azul's default settings.
"""
AZUL = Path.home() / "venvs" / "azulero" / "bin" / "azul"

SCHEMES = {
    # Residual 15.3 (default settings: 49).
    "rgb_0": dict(white=23.812, stretch=29.5, offset=29.25, saturation=0.4),
    # Residual 13.6 (default settings: 26).
    "rgb_1": dict(white=22.688, stretch=26.75, offset=25.688, saturation=0.8),
    # Not fitted: azul's defaults with the white point auto-tuned. For the seven larger DR1
    # cut-outs it chose 23.8-24.5 (24.50 for five of them, which may be an internal limit).
    "rgb_2": dict(white=0),
}

"""
__Orientation__

azul writes its TIFF north up, with the first row at the top. The ECLIPSE JPEGs keep the FITS row
order instead (first row south, hence "south-up"), and `gui_preprocessing.py` flips JPEGs on
loading to undo exactly that. Each render is therefore flipped vertically before it is saved, so
these previews behave like every other system's.
"""

DATASET_ROOT = Path(__file__).resolve().parents[3] / "dataset" / "euclid_dr1"


def render(bands_dir: Path, settings: dict) -> np.ndarray:
    """Render one colour scheme with azul and return it as a south-up 8-bit RGB array."""
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        shutil.copytree(bands_dir, workspace / "bands")
        output = workspace / "render.tiff"

        args = [str(AZUL), "--workspace", str(workspace), "--log", "ERROR",
                "process", "bands", "-o", str(output)]
        for key, value in settings.items():
            args += [f"--{key}", str(value)]
        # azul reads its workdirs from stdin when none parse from the command line, so stdin is
        # closed explicitly: an inherited terminal or pipe would otherwise leave it waiting.
        subprocess.run(
            args, check=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=300
        )

        image = tifffile.imread(output).astype(float)

    return np.flipud(np.round(image / 65535.0 * 255.0)).astype(np.uint8)


"""
__Render__
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("names", nargs="+", help="System names under dataset/euclid_dr1/.")
    parser.add_argument(
        "--schemes", nargs="+", choices=list(SCHEMES), default=list(SCHEMES),
        help="Which previews to render (default: all).",
    )
    args = parser.parse_args()

    for name in args.names:
        # The system may sit directly in the sample or inside a category folder (C1, C2, ...).
        directory = next(
            (p for p in (DATASET_ROOT / name, *DATASET_ROOT.glob(f"*/{name}")) if p.is_dir()),
            None,
        )
        if directory is None:
            raise FileNotFoundError(f"No folder named {name} under {DATASET_ROOT}")

        for scheme in args.schemes:
            output = directory / f"{scheme}.jpg"
            kept = directory / f"{scheme}_10arcsec.jpg"

            # Only the ECLIPSE schemes have a 10" original to keep; `rgb_2` is new.
            if scheme != "rgb_2" and output.exists() and not kept.exists():
                output.rename(kept)

            Image.fromarray(render(directory / "bands", SCHEMES[scheme])).save(output, quality=95)
            print(f"{directory.relative_to(DATASET_ROOT)}: wrote {output.name}")


if __name__ == "__main__":
    main()
