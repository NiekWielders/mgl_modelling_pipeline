"""
SLaM (Source, Light and Mass): Multi-Galaxy Lens (MGL) — Shared Pipeline
=======================================================================

The SLaM pipeline used to fit a multi-galaxy strong lens (MGL), including the extra galaxies and
scaling galaxies surrounding the main lenses whose light and mass are both modeled.

This module holds every stage function and helper. It is imported by the two entry-point scripts,
which differ only in how they choose a dataset:

- `mgl_slam.py` — a single dataset named in the file, for interactive / local runs.
- `mgl_slam_batch.py` — `--sample=` / `--dataset=` from the command line, for HPC array runs
  driven by `hpc/batch_gpu/mgl_batch.sh`.

Both call `run()` below, so the science is defined in exactly one place.

__Contents__

**Prerequisites:** The SLaM guides and MGL background you should read before using this pipeline.
**Extra Galaxies and Scaling Galaxies:** The two categories of companion galaxy and how their
masses are parameterized.
**This Script:** The stages that run and the final model they build.
**Helpers:** Result introspection, MGE luminosities and the frozen scaling-galaxy light.
**LENS LIGHT PIPELINE 1:** Main-lens and extra-galaxy light only, on the science mask.
**LENS LIGHT PIPELINE 2:** Scaling-galaxy light only, on the enlarged mask.
**SOURCE LP PIPELINE 1:** Mass and a parametric source, with lens light fixed from `lens_light[2]`.
**SOURCE PIX PIPELINE 1:** Swaps the parametric source for a Hilbert / Delaunay pixelization.
**SOURCE PIX PIPELINE 2:** Re-runs the pixelization with the image-mesh adapt data S/N-capped.
**LIGHT LP PIPELINE:** Refits all lens light against the pixelized source.
**MASS TOTAL PIPELINE:** Upgrades the main-lens mass to a `PowerLaw` and refits the companions.
**Run:** Loads the dataset, builds the masks and executes the stages in order.

__Prerequisites__

Before using this SLaM pipeline, you should be familiar with:

- **SLaM Start Here** (`guides/modeling/slam_start_here`)
  An introduction to the goals, structure, and design philosophy behind SLaM pipelines
  and how they integrate into strong-lens modeling.

- **Multi-Galaxy Lens (MGL)** (`mgl/modeling`):
    How we model multi-galaxy strong lenses in PyAutoLens, including how we include
    extra galaxies in the lens model.

__Extra Galaxies and Scaling Galaxies__

This MGL SLaM pipeline handles two distinct categories of companion galaxy, which differ in how
their masses are parameterized.

**Extra Galaxies**

Extra galaxies are a small number of nearby companions whose light and mass are modeled
individually. They receive a free MGE light profile and an `Isothermal` mass whose Einstein radius
is a free parameter under a luminosity-derived upper bound:

    upper_limit = max(min(2 * (einstein_radius_anchor / L_bgc**0.5) * L**0.5, cap), 0.05)

The anchor and cap differ by stage, because the BGC's own Einstein radius is not known until the
mass model exists:

- `source_lp[1]` — anchor is `upper_einstein_radius` (the mask radius) standing in for the
  not-yet-fitted BGC Einstein radius; cap is a hard 5.0".
- `mass_total[1]` — anchor is the BGC's fitted `source_pix[1]` Einstein radius; cap is twice this
  galaxy's own previous-stage Einstein radius.

The factor of 2 keeps the bound conservative, and the `max(..., 0.05)` floor stops a very faint
companion collapsing the prior to zero width. Extra-galaxy models live in `model.extra_galaxies`.

**Scaling Galaxies**

Scaling galaxies are a larger ensemble of companions whose masses are constrained through a
Faber-Jackson scaling relation anchored to the brightest main galaxy (the BGC — whichever `lens_i`
is most luminous, not necessarily `lens_0`). Their Einstein radii follow:

    einstein_radius = einstein_radius_bgc * (luminosity / luminosity_bgc)**0.5

where `einstein_radius_bgc` is the free Einstein radius of the brightest main lens (`Isothermal`
in `source_lp[1]`, `PowerLaw` in `mass_total[1]`) and `luminosity_bgc` is its fixed luminosity from
the preceding light fit. The exponent 0.5 is the Faber-Jackson index appropriate for multi-galaxy
lensing.

Their light is *frozen*, not free: the MGE fitted on the enlarged mask in `lens_light[2]` is baked
into standard (non-linear) profiles by `frozen_scaling_light_from` and passed forward as an
instance. Together with the derived Einstein radius, this means a scaling galaxy contributes
**zero free parameters** to every search it appears in — the whole ensemble adds nothing beyond
the BGC's own Einstein radius. The `n_live` budgets below rely on this.

The choice between the two categories is determined by which JSON file each galaxy's centre
appears in (`extra_galaxies_centres.json` vs `scaling_galaxies_centres.json`).

**Comparison with the Galaxy-Scale SLaM Pipeline**

The galaxy-scale extra-galaxies SLaM pipeline (`features/extra_galaxies/slam`) models each
companion galaxy with a fully free `IsothermalSph` mass — it does not use luminosity bounds or a
shared scaling relation. The MGL pipeline introduced here is appropriate when:

- there are more companion galaxies than can be modeled independently, or
- prior physical knowledge motivates a luminosity-to-mass scaling.

__This Script__

Using a LENS LIGHT PIPELINE (two searches), SOURCE LP PIPELINE, SOURCE PIX PIPELINE (two
searches), LIGHT LP PIPELINE and TOTAL MASS PIPELINE this SLaM modeling script fits `Imaging` data
of a multi-galaxy strong lens where in the final model:

 - Each main lens galaxy has a free MGE bulge and a `PowerLaw` total mass.
 - Each extra galaxy has a fixed MGE bulge and a luminosity-bounded `Isothermal` mass.
 - Each scaling galaxy has a frozen MGE bulge and a mass set by the shared scaling relation.
 - The source galaxy's light is a Delaunay `Pixelization` with `AdaptSplit` regularization.

__Start Here Notebook__

If any code in this script is unclear, refer to the `guides/modeling/slam_start_here.ipynb`
notebook.
"""

from autolens import jax_wrapper  # Sets JAX environment before other imports

# from autoconf import setup_notebook; setup_notebook()

import json
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from astropy.io import fits

import autofit as af
import autolens as al
from autonerves import conf


"""
__Pipeline Constants__

Shared across the two `source_pix` stages, which previously each carried their own copy of these
numbers (`source_pix[2]` held two separate names for one S/N threshold).
"""

HILBERT_WEIGHT_POWER = 3.5
HILBERT_WEIGHT_FLOOR = 0.01

# Number of mesh points padded around the mask edge, and the matching count of Delaunay pixels
# zeroed so those edge points carry no source flux.
EDGE_PIXELS_TOTAL = 30

# Pixels in the source's adapt image above this S/N are over-sampled at sub-size 4 rather than 2,
# and (in `source_pix[2]`) the image-mesh adapt data is clipped here so the Hilbert mesh does not
# over-concentrate on the brightest peak.
SIGNAL_TO_NOISE_THRESHOLD = 3.0

# `n_live` awarded per free extra galaxy. Scaling galaxies get none: their light is a frozen
# instance and their Einstein radius is a derived `CompoundPrior`, so they add no free parameters.
N_LIVE_PER_EXTRA_GALAXY = 30

SOURCE_ADAPT_KEY = "('galaxies', 'source')"


class TracerGalaxies(NamedTuple):
    """A delinearized tracer's galaxies, split by category."""

    main: list
    extra: list
    scaling: list


class Bgc(NamedTuple):
    """The brightest main-lens galaxy (BGC) and the luminosities it was chosen from."""

    index: int
    key: str
    luminosity: float
    main_luminosities: List[float]
    extra_luminosities: List[float]


class FrozenScalingLight(NamedTuple):
    """A scaling galaxy's `lens_light[2]` MGE bulge, frozen, with its luminosity."""

    bulge: object
    luminosity: float


"""
__Helpers__

Result introspection, MGE luminosities and the frozen scaling-galaxy light. These carry the
non-obvious reasoning about tracer ordering, linear light profiles and search identifiers that the
stage functions below depend on.
"""


def dataset_instrument_hdu_dict_via_fits_from(
    dataset_path, dataset_fits_name, image_tag: str = "_FLUX"
) -> dict:
    """
    Load a dictionary mapping dataset instruments (e.g. DES_g, NIR_Y) to their index in a
    multi-extension fits file.

    Parameters
    ----------
    dataset_path
        The path where the multi-extension fits file is stored.
    dataset_fits_name
        The name of the multi-extension fits file.
    image_tag
        The tag appended to the instrument name of the image HDU, e.g. _FLUX, _IMAGE, which is used
        to pick out the image HDUs from the fits file and ignore other HDUs like noise maps or PSFs.

    Returns
    -------
    A dictionary mapping dataset names to their index in the fits file.
    """
    with fits.open(dataset_path / dataset_fits_name) as hdu_list:
        instrument_dict = {}
        counter = 0

        for hdu in hdu_list:
            name = hdu.name
            if name.endswith(image_tag):
                band = name.replace(image_tag, "").lower()
                instrument_dict[band] = counter
                counter += 1

    return instrument_dict


def _load_centres(path) -> al.Grid2DIrregular:
    """Load a centres JSON file, returning an empty grid if the file is absent."""
    try:
        return al.Grid2DIrregular(al.from_json(file_path=path))
    except FileNotFoundError:
        return al.Grid2DIrregular([])


def _n_lenses_from(result) -> int:
    """Number of `lens_i` main-lens galaxies in a result's `galaxies` collection."""
    return sum(1 for key in vars(result.instance.galaxies) if key.startswith("lens_"))


def _n_companions_from(result, name: str) -> int:
    """
    Length of `result.instance.<name>` (`extra_galaxies` or `scaling_galaxies`), treating an
    absent or `None` collection as empty. Stages that model no companions of a category set the
    collection to `None` rather than an empty `Collection`.
    """
    collection = getattr(result.instance, name, None)

    return len(list(collection)) if collection is not None else 0


def _intensities_to_float(bulge):
    """
    Cast the solved `intensity` of every Gaussian in a delinearized MGE bulge to a Python float.

    Under the JAX backend the inversion's solved intensities are left as JAX arrays rather than
    cast to floats: `AbstractFitInversion.linear_light_profile_intensity_dict` branches on
    `self.use_jax` and only calls `float(reconstruction[i])` on the NumPy path
    (`PyAutoGalaxy:autogalaxy/abstract_fit.py`). Every profile that
    `lp_instance_from` then builds therefore carries a `jaxlib.xla_extension.ArrayImpl` as its
    `intensity`.

    Passing such a profile into a model as an instance breaks the search's unique identifier.
    `Identifier` walks each instance's constructor arguments recursively
    (`PyAutoFit:autofit/mapper/identifier.py`); `ArrayImpl` has a (empty) `__dict__`, so it takes
    the branch that calls `inspect.getfullargspec(value.__class__)`, which cannot introspect a C
    extension type and raises `TypeError: unsupported callable`.

    The cast is equally necessary on a resumed run. `_lp_chain_tracer_from` caches the tracer to
    JSON, where `is_array` recognises `ArrayImpl` and serialises it as an ndarray
    (`PyAutoNerves:autonerves/dictable.py`), so the reloaded intensity is a 0-d `np.ndarray`. That
    is not a `float` but is `Iterable`, so `Identifier` fails on it too — this time with
    `TypeError: iteration over a 0-d array`. Deleting the cache does not help; only the cast does.

    A Python float is hashed by value on both paths, so the identifier is identical on the first
    run and on every resume, which is what the cache exists to guarantee.
    """
    for profile in bulge.profile_list:
        profile.intensity = float(profile.intensity)

    return bulge


def _mge_luminosity_from(bulge, pixel_scale: float) -> float:
    """
    Total luminosity of an MGE bulge, summed analytically over its Gaussians.

    `bulge` must come from a tracer whose *linear* light profiles have been converted to standard
    ones (`tracer_linear_light_profiles_to_light_profiles`). MGE bases are built from
    `al.lp_linear.Gaussian`, whose `intensity` is solved by linear inversion at every likelihood
    evaluation and is therefore absent from `result.instance` — reading it there returns the
    unfitted placeholder and yields a flux-free, purely geometric "luminosity".

    The `1 / pixel_scale**2` conversion cancels wherever luminosities are used as ratios; it is
    retained so the returned value is a total flux rather than a per-pixel sum.

    The result is cast to a Python float because it sets `af.UniformPrior` bounds and scales a
    `CompoundPrior`, both of which are hashed into the search identifier. Summing over JAX-backed
    intensities returns a NumPy scalar whose dtype follows `JAX_ENABLE_X64`: `np.float64` is a
    `float` subclass and hashes correctly, but `np.float32` matches no branch in `Identifier`
    (`PyAutoFit:autofit/mapper/identifier.py`) and would be dropped from the hash silently.
    """
    return float(
        np.sum(
            [
                2 * np.pi * g.sigma**2 / g.axis_ratio() * g.intensity
                for g in bulge.profile_list
            ]
        )
        / pixel_scale**2
    )


def _tracer_galaxies_from(result, n_main: int, n_extra: int, n_scaling: int) -> TracerGalaxies:
    """
    Split a result's delinearized tracer into its (main, extra, scaling) galaxies.

    `Tracer` stores galaxies in *input* order (`PyAutoLens:autolens/lens/tracer.py`,
    `Tracer.__init__`); ascending-redshift sorting happens only in the separate
    `galaxies_ascending_redshift` property. `AnalysisImaging` builds that list as
    `list(instance.galaxies) + extra_galaxies + scaling_galaxies`
    (`PyAutoLens:autolens/analysis/analysis/lens.py`, `tracer_via_instance_from`), and
    `instance.galaxies` includes the `source` wherever a stage models one. The extra/scaling offset
    is therefore taken from the actual length of `instance.galaxies` rather than from `n_main`: the
    two differ by one once a source exists, which is exactly the difference between the
    `source_lp[1]` and `mass_total[1]` call sites.
    """
    tracer = result.max_log_likelihood_fit.tracer_linear_light_profiles_to_light_profiles

    galaxies = list(tracer.galaxies)
    offset = len(list(result.instance.galaxies))  # main lenses, plus the source if present

    main = galaxies[0:n_main]
    extra = galaxies[offset : offset + n_extra]
    scaling = galaxies[offset + n_extra : offset + n_extra + n_scaling]

    if len(main) != n_main or len(extra) != n_extra or len(scaling) != n_scaling:
        raise ValueError(
            f"Tracer has {len(galaxies)} galaxies; could not slice "
            f"{n_main} main + {n_extra} extra + {n_scaling} scaling from offset {offset}."
        )

    for i, galaxy in enumerate(main + extra + scaling):
        if getattr(galaxy, "bulge", None) is None:
            raise ValueError(
                f"Tracer galaxy {i} has no `bulge`; the assumed "
                f"[main, source?, extra, scaling] ordering does not hold for this result."
            )

    return TracerGalaxies(main=main, extra=extra, scaling=scaling)


def _bgc_from(result, pixel_scale: float, n_main: int, n_extra: int, n_scaling: int) -> Bgc:
    """
    Identify the BGC — the most luminous main lens — and measure the luminosities the extra-galaxy
    Einstein radius bounds and the scaling relation are both built from.

    Luminosities come from the delinearized tracer, NOT from `result.instance`: the MGE's Gaussians
    are `lp_linear`, so their solved intensities exist only there (see `_mge_luminosity_from`).

    Used identically by `source_lp[1]` and `mass_total[1]`, which differ only in which result they
    pass in and which Einstein radius they anchor the relation to.
    """
    galaxies = _tracer_galaxies_from(
        result=result, n_main=n_main, n_extra=n_extra, n_scaling=n_scaling
    )

    main_luminosities = [
        _mge_luminosity_from(galaxy.bulge, pixel_scale) for galaxy in galaxies.main
    ]
    extra_luminosities = [
        _mge_luminosity_from(galaxy.bulge, pixel_scale) for galaxy in galaxies.extra
    ]

    index = int(np.argmax(main_luminosities))

    return Bgc(
        index=index,
        key=f"lens_{index}",
        luminosity=main_luminosities[index],
        main_luminosities=main_luminosities,
        extra_luminosities=extra_luminosities,
    )


def _lp_chain_tracer_from(light_result, settings_search, filename: str):
    """
    Return the "chain tracer" for `light_result`: a tracer whose linear light profiles have been
    converted to standard ones carrying the intensities solved by the inversion.

    Mirrors `al.util.chaining.lp_chain_tracer_from`
    (`PyAutoGalaxy:autogalaxy/analysis/chaining_util.py`) but takes an explicit `filename`, because
    the library version hardcodes `light_dark_lp_chain_tracer.json` and would silently return a
    cached tracer belonging to a different stage if called more than once in a pipeline.

    The result is cached to JSON because the linear inversion is accurate only to ~1e-8.
    Re-deriving the intensities on a rerun perturbs them at that level, which changes the search's
    unique identifier and stops the run resuming. Loading the cached values keeps the identifier
    stable.
    """
    unique_tag = settings_search.unique_tag if settings_search.unique_tag is not None else ""

    lp_chain_tracer_path = (
        Path(conf.instance.output_path) / settings_search.path_prefix / unique_tag / filename
    )

    try:
        return al.from_json(lp_chain_tracer_path)
    except FileNotFoundError:
        lp_chain_tracer = (
            light_result.max_log_likelihood_fit.model_obj_linear_light_profiles_to_light_profiles
        )
        al.output_to_json(obj=lp_chain_tracer, file_path=lp_chain_tracer_path)
        return lp_chain_tracer


def frozen_scaling_light_from(
    light_result, settings_search, pixel_scale: float, n_extra: int, n_scaling: int
) -> List[FrozenScalingLight]:
    """
    Return the scaling galaxies' MGE bulges with their `lens_light[2]` intensities baked in,
    paired with the luminosity each one implies.

    The scaling galaxies' light is fitted on the *enlarged* mask, because many of them lie outside
    the mask used for every subsequent search. Passing their bulges forward as `lp_linear`
    instances would leave the intensities to be re-solved by the inversion at each likelihood
    evaluation, on a mask that contains few or none of their pixels — an unconstrained solve that
    returns arbitrary, frequently negative amplitudes. Freezing them here as standard profiles
    fixes the light subtraction and keeps each galaxy's luminosity (and hence its Faber-Jackson
    Einstein radius) constant across the pipeline.

    The luminosity is returned alongside the bulge because it is already computed here to validate
    the freeze; `source_lp[1]` and `mass_total[1]` would otherwise each recompute the identical sum
    over every Gaussian of every scaling galaxy.
    """
    if n_scaling == 0:
        return []

    lp_chain_tracer = _lp_chain_tracer_from(
        light_result=light_result,
        settings_search=settings_search,
        filename="lens_light_lp_chain_tracer.json",
    )

    galaxies = list(lp_chain_tracer.galaxies)
    # `AnalysisImaging` builds the tracer list as galaxies + extra_galaxies + scaling_galaxies
    # (`PyAutoLens:autolens/analysis/analysis/lens.py`), in input order.
    offset = len(list(light_result.instance.galaxies)) + n_extra
    scaling = galaxies[offset : offset + n_scaling]

    if len(scaling) != n_scaling:
        raise ValueError(
            f"Chain tracer has {len(galaxies)} galaxies; could not slice {n_scaling} scaling "
            f"galaxies from offset {offset}."
        )

    # The intensities arrive as JAX arrays on a fresh run and as 0-d ndarrays when reloaded from
    # the cache above; both break the identifier when the bulge is passed into a model. See
    # `_intensities_to_float`.
    bulge_list = [_intensities_to_float(galaxy.bulge) for galaxy in scaling]

    scaling_light = []

    for i, bulge in enumerate(bulge_list):
        if any(isinstance(p, al.lp_linear.Gaussian) for p in bulge.profile_list):
            raise ValueError(
                f"Scaling galaxy {i} bulge is still linear after delinearization."
            )

        luminosity = _mge_luminosity_from(bulge, pixel_scale)

        if not luminosity > 0.0:
            raise ValueError(
                f"Scaling galaxy {i} has non-positive frozen luminosity ({luminosity:.4g}). The "
                f"linear solve in lens_light[2] was unconstrained for this galaxy; check it lies "
                f"within the enlarged mask before it is used in the Faber-Jackson relation."
            )

        scaling_light.append(FrozenScalingLight(bulge=bulge, luminosity=luminosity))

    return scaling_light


def _scaling_galaxies_from(
    scaling_light: Sequence[FrozenScalingLight],
    einstein_radius_bgc,
    luminosity_bgc: float,
    redshift_lens: float,
) -> Optional[af.Collection]:
    """
    Build the scaling-galaxy models: frozen light, and an `Isothermal` mass whose Einstein radius
    is the Faber-Jackson relation anchored to the BGC.

        einstein_radius = einstein_radius_bgc * (luminosity / luminosity_bgc)**0.5

    `einstein_radius_bgc` is the *free prior* of the brightest main lens's mass, so the product is
    a `CompoundPrior` rather than a number: every scaling galaxy's mass tracks the BGC's during the
    search while introducing no free parameter of its own.

    Identical in `source_lp[1]` (anchored to an `Isothermal` Einstein radius) and `mass_total[1]`
    (anchored to a `PowerLaw` one), which is why it is factored out here.
    """
    if not scaling_light:
        return None

    scaling_models = []

    for frozen in scaling_light:
        # `Basis` inherits `centre` and `ell_comps` from `profile_list[0]`
        # (`PyAutoGalaxy:autogalaxy/profiles/basis.py`), so these reads behave identically to the
        # linear instance this replaces.
        mass = af.Model(al.mp.Isothermal)
        mass.centre = frozen.bulge.centre
        mass.ell_comps = frozen.bulge.ell_comps
        mass.einstein_radius = (
            einstein_radius_bgc * (frozen.luminosity / luminosity_bgc) ** 0.5
        )

        scaling_models.append(
            af.Model(
                al.Galaxy, redshift=redshift_lens, bulge=frozen.bulge, mass=mass
            )
        )

    return af.Collection(scaling_models)


def _pixelized_source_from(redshift, hilbert_pixels: int) -> af.Model:
    """
    The Delaunay `Pixelization` source with `AdaptSplit` regularization, shared by both
    `source_pix` stages. `zeroed_pixels` matches the edge points padded onto the image mesh.
    """
    return af.Model(
        al.Galaxy,
        redshift=redshift,
        pixelization=af.Model(
            al.Pixelization,
            mesh=al.mesh.Delaunay(
                pixels=hilbert_pixels, zeroed_pixels=EDGE_PIXELS_TOTAL
            ),
            regularization=af.Model(al.reg.AdaptSplit),
        ),
    )


def _adapt_from(
    dataset,
    mask,
    adapt_result,
    over_sample_size,
    hilbert_pixels: int,
    mask_radius: float,
    cap_image_mesh_adapt_data: bool = False,
) -> Tuple[object, al.AdaptImages]:
    """
    Build the Hilbert image mesh and `AdaptImages` from `adapt_result`, and return the dataset
    re-sampled with signal-adaptive pixelization over-sampling.

    Pixels of the source's adapt image above `SIGNAL_TO_NOISE_THRESHOLD` are over-sampled at
    sub-size 4, the rest at sub-size 2.

    `cap_image_mesh_adapt_data` clips the adapt data fed to the *image mesh only* at that same
    threshold, which is the sole difference between `source_pix[1]` and `source_pix[2]`: it stops
    the Hilbert mesh over-concentrating source pixels on the brightest peak once the pixelized fit
    has sharpened it. The `AdaptImages` and the over-sampling always use the uncapped image.
    """
    galaxy_image_name_dict = al.galaxy_name_image_dict_via_result_from(result=adapt_result)

    source_image = galaxy_image_name_dict[SOURCE_ADAPT_KEY]

    if cap_image_mesh_adapt_data:
        image_mesh_adapt_data = source_image.copy()
        image_mesh_adapt_data[image_mesh_adapt_data > SIGNAL_TO_NOISE_THRESHOLD] = (
            SIGNAL_TO_NOISE_THRESHOLD
        )
    else:
        image_mesh_adapt_data = source_image

    image_mesh = al.image_mesh.Hilbert(
        pixels=hilbert_pixels,
        weight_power=HILBERT_WEIGHT_POWER,
        weight_floor=HILBERT_WEIGHT_FLOOR,
    )

    image_plane_mesh_grid = image_mesh.image_plane_mesh_grid_from(
        mask=mask, adapt_data=image_mesh_adapt_data
    )

    image_plane_mesh_grid = al.image_mesh.append_with_circle_edge_points(
        image_plane_mesh_grid=image_plane_mesh_grid,
        centre=mask.mask_centre,
        radius=mask_radius + mask.pixel_scale / 2.0,
        n_points=EDGE_PIXELS_TOTAL,
    )

    adapt_images = al.AdaptImages(
        galaxy_name_image_dict=galaxy_image_name_dict,
        galaxy_name_image_plane_mesh_grid_dict={SOURCE_ADAPT_KEY: image_plane_mesh_grid},
    )

    over_sample_size_pixelization = al.Array2D(
        values=np.where(source_image > SIGNAL_TO_NOISE_THRESHOLD, 4, 2), mask=mask
    )

    dataset = dataset.apply_over_sampling(
        over_sample_size_lp=over_sample_size,
        over_sample_size_pixelization=over_sample_size_pixelization,
    )

    return dataset, adapt_images


"""
__LENS LIGHT PIPELINE 1__

Not present in `slam_start_here.py`. Fits the light of the main lenses and the extra galaxies
alone, on the science mask, before any mass or source is introduced. Every later stage takes its
lens-light centres and shapes from here.
"""


def lens_light_1(
    dataset,
    settings_search,
    main_lens_centres,
    extra_lens_centres,
    mask_radius: float,
    pixel_scale: float,
    redshift_lens: float,
    n_batch: int = 20,
):
    analysis = al.AnalysisImaging(dataset=dataset)

    # --- main lens light models (one per centre, light only) ---
    lens_dict = {}
    for i, centre in enumerate(main_lens_centres):
        bulge = al.model_util.mge_model_from(
            mask_radius=mask_radius,
            total_gaussians=30,
            gaussian_per_basis=2,
            centre_prior_is_uniform=True,
            centre=(centre[0], centre[1]),
            ell_comps_prior_is_uniform=True,
            ell_comps_uniform_width=0.5,
            sigma_min=pixel_scale / 10,
        )
        lens_dict[f"lens_{i}"] = af.Model(
            al.Galaxy, redshift=redshift_lens, bulge=bulge, disk=None, point=None
        )

    # --- extra lens galaxy light models ---
    extra_light_models = []
    for centre in extra_lens_centres:
        bulge = al.model_util.mge_model_from(
            mask_radius=mask_radius,
            total_gaussians=10,
            centre_prior_is_uniform=True,
            centre=(centre[0], centre[1]),
            ell_comps_prior_is_uniform=True,
            ell_comps_uniform_width=0.5,
            sigma_min=pixel_scale / 10,
        )
        extra_light_models.append(
            af.Model(al.Galaxy, redshift=redshift_lens, bulge=bulge)
        )

    extra_galaxies = af.Collection(extra_light_models) if extra_light_models else None

    n_extra = len(extra_galaxies) if extra_galaxies is not None else 0

    # Every main lens and extra galaxy carries a free MGE here (centre + ell_comps per basis).
    n_live = 100 + 30 * len(lens_dict) + N_LIVE_PER_EXTRA_GALAXY * n_extra

    model = af.Collection(
        galaxies=af.Collection(**lens_dict),
        extra_galaxies=extra_galaxies,
        scaling_galaxies=None,
    )

    search = af.Nautilus(
        name="lens_light[1]",
        **settings_search.search_dict,
        n_live=n_live,
        n_batch=n_batch,
        n_like_max=50000,
    )

    return search.fit(model=model, analysis=analysis, **settings_search.fit_dict)


"""
__LENS LIGHT PIPELINE 2__

Not present in `slam_start_here.py`. Adds the scaling galaxies' light on the *enlarged* mask, with
the main lenses and extra galaxies held fixed as instances from `lens_light[1]`. This is the only
stage whose mask reaches the outer companions, so it is the only place their MGE intensities can be
constrained — `frozen_scaling_light_from` then freezes them for the rest of the pipeline.
"""


def lens_light_2(
    dataset,
    settings_search,
    lens_light_result_1,
    scaling_lens_centres,
    mask_radius: float,
    pixel_scale: float,
    redshift_lens: float,
    n_batch: int = 20,
):
    analysis = al.AnalysisImaging(dataset=dataset)

    n_main = _n_lenses_from(lens_light_result_1)
    n_extra = _n_companions_from(lens_light_result_1, "extra_galaxies")

    # --- main lens light models (fixed instances from lens_light[1]) ---
    lens_dict = {}
    for i in range(n_main):
        lp1_lens = getattr(lens_light_result_1.instance.galaxies, f"lens_{i}")

        lens_dict[f"lens_{i}"] = af.Model(
            al.Galaxy,
            redshift=redshift_lens,
            bulge=lp1_lens.bulge,
            disk=lp1_lens.disk,
            point=lp1_lens.point,
        )

    # --- extra lens galaxy models (fixed instances from lens_light[1]) ---
    extra_light_models = []
    for i in range(n_extra):
        lp1_extra = lens_light_result_1.instance.extra_galaxies[i]

        extra_light_models.append(
            af.Model(al.Galaxy, redshift=redshift_lens, bulge=lp1_extra.bulge)
        )

    extra_galaxies = af.Collection(extra_light_models) if extra_light_models else None

    # --- scaling galaxy light models (the only free component of this search) ---
    scaling_light_models = []
    for centre in scaling_lens_centres:
        bulge = al.model_util.mge_model_from(
            mask_radius=mask_radius,
            total_gaussians=10,
            centre_prior_is_uniform=True,
            centre=(centre[0], centre[1]),
            ell_comps_prior_is_uniform=True,
            ell_comps_uniform_width=0.5,
            sigma_min=pixel_scale / 10,
        )
        scaling_light_models.append(
            af.Model(al.Galaxy, redshift=redshift_lens, bulge=bulge)
        )

    scaling_galaxies = (
        af.Collection(scaling_light_models) if scaling_light_models else None
    )

    n_scaling = len(scaling_galaxies) if scaling_galaxies is not None else 0

    # Main lenses and extra galaxies are instances here, so they add no free parameters and no
    # `n_live`; only the scaling galaxies' MGEs are fitted.
    n_live = 100 + 30 * n_scaling

    model = af.Collection(
        galaxies=af.Collection(**lens_dict),
        extra_galaxies=extra_galaxies,
        scaling_galaxies=scaling_galaxies,
    )

    search = af.Nautilus(
        name="lens_light[2]",
        **settings_search.search_dict,
        n_live=n_live,
        n_batch=n_batch,
        n_like_max=50000,
    )

    return search.fit(model=model, analysis=analysis, **settings_search.fit_dict)


"""
__SOURCE LP PIPELINE 1__

Equivalent to `source_lp` in `slam_start_here.py`, except lens light is fixed from the LENS LIGHT
PIPELINE rather than free, and mass and source are introduced here for the first time.

Multiple main-lens galaxies each get an `Isothermal` mass; only `lens_0` carries an
`ExternalShear`, since one shear describes the whole MGL system. Extra-galaxy Einstein radii are
bounded by a luminosity-derived prior and scaling galaxies follow the Faber-Jackson relation
anchored to the BGC — see the module docstring for both formulae.
"""


def source_lp_1(
    dataset,
    settings_search,
    lens_light_result,
    scaling_light,
    positions,
    pixel_scale: float,
    redshift_lens: float,
    redshift_source: float,
    source_mge_radius: float,
    upper_einstein_radius: float = 5.0,
    n_batch: int = 20,
):
    analysis = al.AnalysisImaging(
        dataset=dataset,
        positions_likelihood_list=[al.PositionsLH(positions=positions, threshold=0.3)],
    )

    n_main = _n_lenses_from(lens_light_result)
    n_extra = _n_companions_from(lens_light_result, "extra_galaxies")
    n_scaling = _n_companions_from(lens_light_result, "scaling_galaxies")

    # Source MGE centred on the primary lens bulge from the lens light pipeline.
    source_bulge = al.model_util.mge_model_from(
        mask_radius=source_mge_radius,
        total_gaussians=30,
        centre=lens_light_result.instance.galaxies.lens_0.bulge.centre,
        centre_prior_is_uniform=False,
        centre_sigma=0.6,
        sigma_min=pixel_scale / 10,
    )

    # --- main lens full models (light fixed, mass + shear free) ---
    lens_dict = {}
    for i in range(n_main):
        lp_lens = getattr(lens_light_result.instance.galaxies, f"lens_{i}")

        mass = af.Model(al.mp.Isothermal)
        mass.centre = lp_lens.bulge.centre
        mass.einstein_radius = af.UniformPrior(
            lower_limit=0.0, upper_limit=upper_einstein_radius
        )

        lens_dict[f"lens_{i}"] = af.Model(
            al.Galaxy,
            redshift=redshift_lens,
            bulge=lp_lens.bulge,
            disk=lp_lens.disk,
            point=lp_lens.point,
            mass=mass,
            shear=af.Model(al.mp.ExternalShear) if i == 0 else None,
        )

    bgc = _bgc_from(
        result=lens_light_result,
        pixel_scale=pixel_scale,
        n_main=n_main,
        n_extra=n_extra,
        n_scaling=n_scaling,
    )

    # --- extra lens galaxy models (light fixed, mass bounded by luminosity) ---
    # `upper_einstein_radius` stands in for the BGC Einstein radius here, since the main lens
    # masses are introduced for the first time in this search and none has been fitted yet.
    extra_mass_models = []
    for i in range(n_extra):
        lp_extra = lens_light_result.instance.extra_galaxies[i]

        mass = af.Model(al.mp.Isothermal)
        mass.centre = lp_extra.bulge.centre
        mass.ell_comps = lp_extra.bulge.ell_comps

        upper_limit = min(
            2 * (upper_einstein_radius / bgc.luminosity**0.5)
            * bgc.extra_luminosities[i] ** 0.5,
            5.0,
        )
        mass.einstein_radius = af.UniformPrior(
            lower_limit=0.0, upper_limit=max(upper_limit, 0.05)
        )

        extra_mass_models.append(
            af.Model(al.Galaxy, redshift=redshift_lens, bulge=lp_extra.bulge, mass=mass)
        )

    extra_galaxies = af.Collection(extra_mass_models) if extra_mass_models else None

    scaling_galaxies = _scaling_galaxies_from(
        scaling_light=scaling_light,
        einstein_radius_bgc=lens_dict[bgc.key].mass.einstein_radius,
        luminosity_bgc=bgc.luminosity,
        redshift_lens=redshift_lens,
    )

    source = af.Model(al.Galaxy, redshift=redshift_source, bulge=source_bulge)

    model = af.Collection(
        galaxies=af.Collection(**lens_dict, source=source),
        extra_galaxies=extra_galaxies,
        scaling_galaxies=scaling_galaxies,
    )

    # Each extra galaxy adds one free parameter (its Einstein radius). Scaling galaxies add none:
    # frozen light and a derived `CompoundPrior` radius, so they get no `n_live` budget.
    n_live = 200 + 30 * n_main + N_LIVE_PER_EXTRA_GALAXY * n_extra

    search = af.Nautilus(
        name="source_lp[1]",
        **settings_search.search_dict,
        n_live=n_live,
        n_batch=n_batch,
        n_like_max=200000,
    )

    return search.fit(model=model, analysis=analysis, **settings_search.fit_dict)


"""
__SOURCE PIX PIPELINE 1__

Equivalent to `source_pix_1` in `slam_start_here.py`, except a Hilbert image mesh is used instead
of `RectangularAdaptDensity`, with edge-point padding. The Hilbert pixel count is set by
`al.model_util.hilbert_pixels_from_pixel_scale`.

Extra and scaling galaxy models are carried forward as free `model` parameters, not fixed
instances. The re-sampled dataset and `adapt_images` are returned alongside the result because
every later stage reuses them.
"""


def source_pix_1(
    dataset,
    mask,
    settings_search,
    source_lp_result_1,
    over_sample_size,
    pixel_scale: float,
    mask_radius: float,
    positions,
    n_batch: int = 20,
):
    hilbert_pixels = al.model_util.hilbert_pixels_from_pixel_scale(pixel_scale)

    dataset, adapt_images = _adapt_from(
        dataset=dataset,
        mask=mask,
        adapt_result=source_lp_result_1,
        over_sample_size=over_sample_size,
        hilbert_pixels=hilbert_pixels,
        mask_radius=mask_radius,
    )

    analysis = al.AnalysisImaging(
        dataset=dataset,
        adapt_images=adapt_images,
        positions_likelihood_list=[
            source_lp_result_1.positions_likelihood_from(
                factor=2.0,
                positions=positions,
                minimum_threshold=0.2,
                maximum_threshold=0.8,
            )
        ],
    )

    n_lenses = _n_lenses_from(source_lp_result_1)
    n_extra = _n_companions_from(source_lp_result_1, "extra_galaxies")

    lens_dict = {}
    for i in range(n_lenses):
        lp_lens_instance = getattr(source_lp_result_1.instance.galaxies, f"lens_{i}")
        lp_lens_model = getattr(source_lp_result_1.model.galaxies, f"lens_{i}")

        mass = al.util.chaining.mass_from(
            mass=af.Model(al.mp.Isothermal),
            mass_result=lp_lens_model.mass,
            unfix_mass_centre=True,
        )

        lens_dict[f"lens_{i}"] = af.Model(
            al.Galaxy,
            redshift=lp_lens_instance.redshift,
            bulge=lp_lens_instance.bulge,
            disk=lp_lens_instance.disk,
            point=lp_lens_instance.point,
            mass=mass,
            shear=lp_lens_model.shear,
        )

    source = _pixelized_source_from(
        redshift=source_lp_result_1.instance.galaxies.source.redshift,
        hilbert_pixels=hilbert_pixels,
    )

    model = af.Collection(
        galaxies=af.Collection(**lens_dict, source=source),
        extra_galaxies=source_lp_result_1.model.extra_galaxies,
        scaling_galaxies=source_lp_result_1.model.scaling_galaxies,
    )

    # Extra galaxies come through as free models (one Einstein radius each) and previously received
    # no `n_live`; scaling galaxies stay parameter-free.
    n_live = 150 + 50 * (n_lenses - 1) + N_LIVE_PER_EXTRA_GALAXY * n_extra

    search = af.Nautilus(
        name="source_pix[1]",
        **settings_search.search_dict,
        n_live=n_live,
        n_batch=n_batch,
        n_like_max=400000,
    )

    result = search.fit(model=model, analysis=analysis, **settings_search.fit_dict)

    return result, dataset, adapt_images


"""
__SOURCE PIX PIPELINE 2__

Identical to `source_pix_1` above, except the adapt data for the Hilbert image mesh is capped at
`SIGNAL_TO_NOISE_THRESHOLD` to prevent over-concentration of source pixels on the brightest peak,
and every galaxy except the source is fixed as an instance from `source_pix[1]`. Only the
pixelization and regularization are fitted, hence the small fixed `n_live`.
"""


def source_pix_2(
    dataset,
    mask,
    settings_search,
    source_lp_result_1,
    source_pix_result_1,
    over_sample_size,
    pixel_scale: float,
    mask_radius: float,
    n_batch: int = 20,
):
    hilbert_pixels = al.model_util.hilbert_pixels_from_pixel_scale(pixel_scale)

    dataset, adapt_images = _adapt_from(
        dataset=dataset,
        mask=mask,
        adapt_result=source_pix_result_1,
        over_sample_size=over_sample_size,
        hilbert_pixels=hilbert_pixels,
        mask_radius=mask_radius,
        cap_image_mesh_adapt_data=True,
    )

    analysis = al.AnalysisImaging(dataset=dataset, adapt_images=adapt_images)

    n_lenses = _n_lenses_from(source_pix_result_1)

    lens_dict = {}
    for i in range(n_lenses):
        lp_lens_instance = getattr(source_lp_result_1.instance.galaxies, f"lens_{i}")
        pix1_lens_instance = getattr(source_pix_result_1.instance.galaxies, f"lens_{i}")

        lens_dict[f"lens_{i}"] = af.Model(
            al.Galaxy,
            redshift=lp_lens_instance.redshift,
            bulge=lp_lens_instance.bulge,
            disk=lp_lens_instance.disk,
            point=lp_lens_instance.point,
            mass=pix1_lens_instance.mass,
            shear=pix1_lens_instance.shear,
        )

    source = _pixelized_source_from(
        redshift=source_lp_result_1.instance.galaxies.source.redshift,
        hilbert_pixels=hilbert_pixels,
    )

    model = af.Collection(
        galaxies=af.Collection(**lens_dict, source=source),
        extra_galaxies=source_pix_result_1.instance.extra_galaxies,
        scaling_galaxies=source_pix_result_1.instance.scaling_galaxies,
    )

    search = af.Nautilus(
        name="source_pix[2]",
        **settings_search.search_dict,
        n_live=75,
        n_batch=n_batch,
        n_like_max=50000,
    )

    result = search.fit(model=model, analysis=analysis, **settings_search.fit_dict)

    return result, dataset, adapt_images


"""
__LIGHT LP PIPELINE__

Identical to `light_lp` in `slam_start_here.py`, except extra galaxies receive a fresh free MGE
bulge (centred on the `source_pix[1]` mass centre) with mass fixed from `source_pix[1]`, and
scaling galaxies are fully fixed from `source_pix[2]`.
"""


def light_lp(
    dataset,
    settings_search,
    lens_light_result,
    source_pix_result_1,
    source_pix_result_2,
    adapt_images,
    mask_radius: float,
    pixel_scale: float,
    redshift_lens: float,
    n_batch: int = 20,
):
    analysis = al.AnalysisImaging(dataset=dataset, adapt_images=adapt_images)

    n_lenses = _n_lenses_from(source_pix_result_1)
    n_extra = _n_companions_from(source_pix_result_1, "extra_galaxies")

    # --- main lens light models (fresh free MGE, centred on the lens light pipeline centre) ---
    lens_bulge_list = []
    for i in range(n_lenses):
        lp_lens = getattr(lens_light_result.instance.galaxies, f"lens_{i}")
        lens_bulge_list.append(
            al.model_util.mge_model_from(
                mask_radius=mask_radius,
                total_gaussians=30,
                gaussian_per_basis=2,
                centre_prior_is_uniform=True,
                centre=lp_lens.bulge.centre,
                sigma_min=pixel_scale / 10,
            )
        )

    # --- extra lens galaxy light models (free MGE, mass fixed from source_pix[1]) ---
    extra_light_models = []
    for i in range(n_extra):
        pix1_extra = source_pix_result_1.instance.extra_galaxies[i]
        bulge = al.model_util.mge_model_from(
            mask_radius=mask_radius,
            total_gaussians=10,
            centre_prior_is_uniform=True,
            centre=pix1_extra.mass.centre,
            sigma_min=pixel_scale / 10,
        )
        extra_light_models.append(
            af.Model(
                al.Galaxy, redshift=redshift_lens, bulge=bulge, mass=pix1_extra.mass
            )
        )

    extra_galaxies = af.Collection(extra_light_models) if extra_light_models else None

    source = al.util.chaining.source_custom_model_from(
        result=source_pix_result_2, source_is_model=False
    )

    lens_dict = {}
    for i in range(n_lenses):
        lens_instance = getattr(source_pix_result_1.instance.galaxies, f"lens_{i}")

        lens_dict[f"lens_{i}"] = af.Model(
            al.Galaxy,
            redshift=lens_instance.redshift,
            bulge=lens_bulge_list[i],
            disk=None,
            point=None,
            mass=lens_instance.mass,
            shear=lens_instance.shear,
        )

    model = af.Collection(
        galaxies=af.Collection(**lens_dict, source=source),
        extra_galaxies=extra_galaxies,
        scaling_galaxies=source_pix_result_2.instance.scaling_galaxies,
    )

    # Each extra galaxy gets a fresh free MGE here (centre + ell_comps) and previously received no
    # `n_live`; the scaling galaxies are instances and stay parameter-free.
    n_live = 300 + 100 * (n_lenses - 1) + N_LIVE_PER_EXTRA_GALAXY * n_extra

    search = af.Nautilus(
        name="light[1]",
        **settings_search.search_dict,
        n_live=n_live,
        n_batch=n_batch,
        n_like_max=200000,
    )

    return search.fit(model=model, analysis=analysis, **settings_search.fit_dict)


"""
__MASS TOTAL PIPELINE__

Identical to `mass_total` in `slam_start_here.py`, except extra galaxies receive a new
luminosity-bounded `Isothermal` mass (using `light[1]` luminosities) and scaling galaxies use the
Faber-Jackson relation anchored to the BGC's `PowerLaw` Einstein radius, both paired with their
fixed `light[1]` bulge.
"""


def mass_total(
    dataset,
    settings_search,
    source_lp_result_1,
    source_pix_result_1,
    source_pix_result_2,
    light_result,
    scaling_light,
    adapt_images,
    positions,
    pixel_scale: float,
    redshift_lens: float,
    n_batch: int = 20,
):
    n_lenses = _n_lenses_from(light_result)
    n_extra = _n_companions_from(light_result, "extra_galaxies")
    n_scaling = _n_companions_from(light_result, "scaling_galaxies")

    # --- main lens galaxies: PowerLaw ---
    lens_dict = {}
    for i in range(n_lenses):
        lens_model = getattr(source_pix_result_1.model.galaxies, f"lens_{i}")
        light_lens_instance = getattr(light_result.instance.galaxies, f"lens_{i}")

        mass = al.util.chaining.mass_from(
            mass=af.Model(al.mp.PowerLaw),
            mass_result=lens_model.mass,
            unfix_mass_centre=True,
        )

        lens_dict[f"lens_{i}"] = af.Model(
            al.Galaxy,
            redshift=lens_model.redshift,
            bulge=light_lens_instance.bulge,
            disk=light_lens_instance.disk,
            point=light_lens_instance.point,
            mass=mass,
            shear=lens_model.shear,
        )

    bgc = _bgc_from(
        result=light_result,
        pixel_scale=pixel_scale,
        n_main=n_lenses,
        n_extra=n_extra,
        n_scaling=n_scaling,
    )

    einstein_radius_bgc = getattr(
        source_pix_result_1.instance.galaxies, bgc.key
    ).mass.einstein_radius

    # --- extra galaxies: fixed light, free mass ---
    # Bound calibrated from the BGC's fitted Isothermal Einstein radius, and additionally capped at
    # twice this galaxy's own previous-stage radius so a companion cannot grow without limit.
    extra_mass_models = []
    for i in range(n_extra):
        light_extra = light_result.instance.extra_galaxies[i]

        mass = af.Model(al.mp.Isothermal)
        mass.centre = light_extra.bulge.centre
        mass.ell_comps = light_extra.bulge.ell_comps

        upper_limit = min(
            2 * (einstein_radius_bgc / bgc.luminosity**0.5)
            * bgc.extra_luminosities[i] ** 0.5,
            2 * light_extra.mass.einstein_radius,
        )
        mass.einstein_radius = af.UniformPrior(
            lower_limit=0.0, upper_limit=max(upper_limit, 0.05)
        )

        extra_mass_models.append(
            af.Model(
                al.Galaxy, redshift=redshift_lens, bulge=light_extra.bulge, mass=mass
            )
        )

    extra_galaxies = af.Collection(extra_mass_models) if extra_mass_models else None

    scaling_galaxies = _scaling_galaxies_from(
        scaling_light=scaling_light,
        einstein_radius_bgc=lens_dict[bgc.key].mass.einstein_radius,
        luminosity_bgc=bgc.luminosity,
        redshift_lens=redshift_lens,
    )

    analysis = al.AnalysisImaging(
        dataset=dataset,
        adapt_images=adapt_images,
        positions_likelihood_list=[
            source_lp_result_1.positions_likelihood_from(
                factor=2.0,
                positions=positions,
                minimum_threshold=0.2,
                maximum_threshold=0.8,
            )
        ],
    )

    source = al.util.chaining.source_from(result=source_pix_result_2)

    model = af.Collection(
        galaxies=af.Collection(**lens_dict, source=source),
        extra_galaxies=extra_galaxies,
        scaling_galaxies=scaling_galaxies,
    )

    # Each extra galaxy adds one free Einstein radius and previously received no `n_live`; scaling
    # galaxies stay parameter-free.
    n_live = 200 + 100 * (n_lenses - 1) + N_LIVE_PER_EXTRA_GALAXY * n_extra

    search = af.Nautilus(
        name="mass_total[1]",
        **settings_search.search_dict,
        n_live=n_live,
        n_batch=n_batch,
        n_like_max=200000,
    )

    return search.fit(model=model, analysis=analysis, **settings_search.fit_dict)


"""
__Run__

Loads the dataset, builds the science and enlarged masks, and executes every stage in order. Both
entry-point scripts call this; they differ only in how they name the dataset.
"""


def _mask_settings_from(dataset_path: Path) -> Tuple[float, float, Tuple[float, float]]:
    """
    Read `pixel_scale`, `mask_radius` and `mask_centre` from `info.json` inside `dataset_path`,
    falling back to defaults when the file is absent::

        {
            "pixel_scale": 0.1,
            "mask_radius": 4.0,
            "mask_centre": [0.0, 0.0]
        }

    To override a value for one dataset, edit its `info.json` — that keeps the setting with the
    data, where the batch runs can see it too.
    """
    info_path = dataset_path / "info.json"

    if not info_path.exists():
        return 0.1, 4.0, (0.0, 0.0)

    with open(info_path) as f:
        info = json.load(f)

    return info["pixel_scale"], info["mask_radius"], tuple(info["mask_centre"])


def _imaging_from(dataset_path: Path, dataset_name: str, pixel_scale: float, image_tags):
    """
    Load the VIS `Imaging` from the dataset's multi-extension fits file.

    `image_tags` are tried in order, so a file that carries background-subtracted images under
    `_BGSUB` instead of `_FLUX` loads without editing the script. Each instrument contributes three
    consecutive HDUs (image, PSF, noise map), which is what the `* 3` indexing below unpacks.
    """
    for image_tag in image_tags:
        dataset_index_dict = dataset_instrument_hdu_dict_via_fits_from(
            dataset_path=dataset_path,
            dataset_fits_name=f"{dataset_name}.fits",
            image_tag=image_tag,
        )

        if dataset_index_dict:
            print(f"Using image tag: {image_tag}")
            break
    else:
        raise ValueError(
            f"No HDUs ending in {' or '.join(image_tags)} found in {dataset_name}.fits"
        )

    if "vis" not in dataset_index_dict:
        raise ValueError(
            f"No 'vis' instrument among {sorted(dataset_index_dict)} in {dataset_name}.fits"
        )

    vis_index = dataset_index_dict["vis"]

    return al.Imaging.from_fits(
        data_path=dataset_path / f"{dataset_name}.fits",
        data_hdu=vis_index * 3 + 1,
        noise_map_path=dataset_path / f"{dataset_name}.fits",
        noise_map_hdu=vis_index * 3 + 3,
        psf_path=dataset_path / f"{dataset_name}.fits",
        psf_hdu=vis_index * 3 + 2,
        pixel_scales=pixel_scale,
        check_noise_map=False,
    )


def run(
    sample_name: str,
    dataset_name: str,
    category: str = "",
    redshift_lens: float = 0.5,
    redshift_source: float = 1.0,
    source_mge_radius: float = 1.0,
    n_batch: int = 20,
    image_tags: Sequence[str] = ("_FLUX", "_BGSUB"),
):
    """
    Fit one multi-galaxy lens end to end, returning the `mass_total[1]` result.

    Parameters
    ----------
    sample_name
        The sample directory under `dataset/`, e.g. `euclid_q1`.
    dataset_name
        The dataset directory under `dataset/<sample_name>/<category>/`, which also names the fits
        file and becomes the search's `unique_tag`.
    category
        The classification subdirectory the lens sits in, e.g. `C1`, `C2`, `C3`, `dspl` or
        `no_lens`. It is part of the dataset path *and* of the output path, so results are sorted
        into the same categories as the data. Pass `""` for a lens that sits directly under
        `dataset/<sample_name>/`; its output then goes to `output/mgl/` as before.
    """
    dataset_path = Path("dataset") / sample_name / category / dataset_name

    pixel_scale, mask_radius, mask_centre = _mask_settings_from(dataset_path)

    dataset = _imaging_from(
        dataset_path=dataset_path,
        dataset_name=dataset_name,
        pixel_scale=pixel_scale,
        image_tags=image_tags,
    )

    """
    __Galaxy Centres__

    main_lens_centres.json       — required; determines the number of main lenses.
    extra_galaxies_centres.json  — optional; empty if absent.
    scaling_galaxies_centres.json — optional; empty if absent.

    All three files contain a list of [y, x] arcsecond coordinates.
    """
    main_lens_centres = _load_centres(dataset_path / "main_lens_centres.json")
    extra_lens_centres = _load_centres(dataset_path / "extra_galaxies_centres.json")
    scaling_lens_centres = _load_centres(dataset_path / "scaling_galaxies_centres.json")

    if len(main_lens_centres) == 0:
        raise ValueError(
            f"main_lens_centres.json is missing or empty in {dataset_path}; it determines the "
            f"number of main lenses and is required."
        )

    all_galaxy_centres = al.Grid2DIrregular(
        main_lens_centres.in_list
        + extra_lens_centres.in_list
        + scaling_lens_centres.in_list
    )

    positions = al.Grid2DIrregular(
        al.from_json(file_path=dataset_path / "positions.json")
    )

    """
    __Mask__

    Noise-scale any user-flagged pixels, then build the science mask. When scaling galaxies are
    present a second, enlarged mask is built that reaches them, used only by `lens_light[2]`.
    """
    try:
        extra_masking = al.Mask2D.from_fits(
            file_path=dataset_path / "extra_masking.fits",
            pixel_scales=pixel_scale,
            invert=True,
        )
        dataset = dataset.apply_noise_scaling(mask=extra_masking)
    except FileNotFoundError:
        pass

    mask = al.Mask2D.circular(
        shape_native=dataset.shape_native,
        pixel_scales=dataset.pixel_scales,
        radius=mask_radius,
        centre=mask_centre,
    )

    dataset_masked = dataset.apply_mask(mask=mask)

    over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
        grid=dataset_masked.grid,
        sub_size_list=[4, 2, 1],
        radial_list=[0.1, 0.3],
        centre_list=list(all_galaxy_centres),
    )

    dataset_masked = dataset_masked.apply_over_sampling(
        over_sample_size_lp=over_sample_size
    )

    """
    __SLaM Pipeline__

    `path_prefix` mirrors the dataset's classification, so every search writes to
    `output/<category>/<dataset_name>/`, matching `dataset/<sample_name>/<category>/<dataset_name>/`.
    An uncategorised lens keeps the historical `output/mgl/<dataset_name>/` prefix, so runs started
    before the categories existed still resume in place.
    """
    settings_search = af.SettingsSearch(
        path_prefix=Path(category) if category else Path("mgl"),
        unique_tag=dataset_name,
        info=None,
        session=None,
    )

    lens_light_result = lens_light_1(
        dataset=dataset_masked,
        settings_search=settings_search,
        main_lens_centres=main_lens_centres,
        extra_lens_centres=extra_lens_centres,
        mask_radius=mask_radius,
        pixel_scale=pixel_scale,
        redshift_lens=redshift_lens,
        n_batch=n_batch,
    )

    if len(scaling_lens_centres) > 0:
        # The enlarged mask (and its over-sampling, which is not cheap) is only ever consumed by
        # `lens_light[2]`, so it is built inside this branch rather than unconditionally.
        distances = np.sqrt(
            (all_galaxy_centres[:, 0] - mask_centre[0]) ** 2
            + (all_galaxy_centres[:, 1] - mask_centre[1]) ** 2
        )
        mask_radius_larger = max(mask_radius, distances.max() + 0.5)

        mask_larger = al.Mask2D.circular(
            shape_native=dataset.shape_native,
            pixel_scales=dataset.pixel_scales,
            radius=mask_radius_larger,
            centre=mask_centre,
        )

        dataset_larger = dataset.apply_mask(mask=mask_larger)

        over_sample_size_larger = (
            al.util.over_sample.over_sample_size_via_radial_bins_from(
                grid=dataset_larger.grid,
                sub_size_list=[4, 2, 1],
                radial_list=[0.1, 0.3],
                centre_list=list(all_galaxy_centres),
            )
        )

        dataset_larger = dataset_larger.apply_over_sampling(
            over_sample_size_lp=over_sample_size_larger
        )

        lens_light_result = lens_light_2(
            dataset=dataset_larger,
            settings_search=settings_search,
            lens_light_result_1=lens_light_result,
            scaling_lens_centres=scaling_lens_centres,
            mask_radius=mask_radius_larger,
            pixel_scale=pixel_scale,
            redshift_lens=redshift_lens,
            n_batch=n_batch,
        )

    """
    __Frozen Scaling Galaxy Light__

    Convert the scaling galaxies' linear MGE intensities, solved on the enlarged mask in
    `lens_light[2]`, into fixed parametric values. Every later search uses the smaller science mask
    that many of these galaxies fall outside of, where re-solving their intensities linearly is
    unconstrained and returns arbitrary (often negative) amplitudes.
    """
    scaling_light = frozen_scaling_light_from(
        light_result=lens_light_result,
        settings_search=settings_search,
        pixel_scale=pixel_scale,
        n_extra=len(extra_lens_centres),
        n_scaling=len(scaling_lens_centres),
    )

    source_lp_result_1 = source_lp_1(
        dataset=dataset_masked,
        settings_search=settings_search,
        lens_light_result=lens_light_result,
        scaling_light=scaling_light,
        positions=positions,
        pixel_scale=pixel_scale,
        redshift_lens=redshift_lens,
        redshift_source=redshift_source,
        source_mge_radius=source_mge_radius,
        upper_einstein_radius=mask_radius,
        n_batch=n_batch,
    )

    source_pix_result_1, dataset_masked, adapt_images = source_pix_1(
        dataset=dataset_masked,
        mask=mask,
        settings_search=settings_search,
        source_lp_result_1=source_lp_result_1,
        over_sample_size=over_sample_size,
        pixel_scale=pixel_scale,
        mask_radius=mask_radius,
        positions=positions,
        n_batch=n_batch,
    )

    source_pix_result_2, dataset_masked, adapt_images = source_pix_2(
        dataset=dataset_masked,
        mask=mask,
        settings_search=settings_search,
        source_lp_result_1=source_lp_result_1,
        source_pix_result_1=source_pix_result_1,
        over_sample_size=over_sample_size,
        pixel_scale=pixel_scale,
        mask_radius=mask_radius,
        n_batch=n_batch,
    )

    light_result = light_lp(
        dataset=dataset_masked,
        settings_search=settings_search,
        lens_light_result=lens_light_result,
        source_pix_result_1=source_pix_result_1,
        source_pix_result_2=source_pix_result_2,
        adapt_images=adapt_images,
        mask_radius=mask_radius,
        pixel_scale=pixel_scale,
        redshift_lens=redshift_lens,
        n_batch=n_batch,
    )

    return mass_total(
        dataset=dataset_masked,
        settings_search=settings_search,
        source_lp_result_1=source_lp_result_1,
        source_pix_result_1=source_pix_result_1,
        source_pix_result_2=source_pix_result_2,
        light_result=light_result,
        scaling_light=scaling_light,
        adapt_images=adapt_images,
        positions=positions,
        pixel_scale=pixel_scale,
        redshift_lens=redshift_lens,
        n_batch=n_batch,
    )
