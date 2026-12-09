"""High-level pipeline: the one function most users call.

    import pyuvimage
    result = pyuvimage.run("mydata/", fov=3.0)

or from the command line:

    pyuvimage fit mydata/ --fov 3.0
"""

from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import autogalaxy as ag

from . import beam as beam_mod
from . import envelope as envelope_mod
from . import fitting, parallel, primary_beam
from .grids import (
    ImageGeometry,
    nyquist_pixel_scale_arcsec,
    resolve_geometry,
)
from .products import ProductSet, write_products
from .uvdata import MultiSpwUVData, UVData, read_dataset

logger = logging.getLogger("pyuvimage")

# When a mesh fit sits well above the chi^2 target, point components are still
# fitted -- an unmodelled compact source is a common cause of exactly that --
# but the answer has to earn its place. A real point removes most of the excess
# and carries a flux comparable to or smaller than the extended model's. The
# out-of-field artefact that motivated these tests explained little of the
# excess and came back at 11.5 Jy in a 0.09 Jy field: 128 times the field.
POINT_EXPLAINED_FRACTION = 0.5
POINT_FLUX_SANITY = 2.0
# How much finer than the image the streamed pass grids the kernel and the
# dirty image for point components (`streamed_points`): at 8 a quintic spline
# reads both to 2e-9 of the peak, against 3e-12 at 16 for 4x the grid.
POINT_OVERSAMPLE = 8

# Which baseline length the automatic mesh scale is sized from. The longest
# baseline is the information limit, but on a real array only a handful of
# samples reach it: PJ0116 at 245 GHz has a median baseline of 213 klambda and
# a maximum of 1054 klambda, so `0.5 / b_max` asks for a mesh ~30x finer than
# the data constrain -- minutes per likelihood evaluation, and prior-dominated
# where it is not constrained. The 95th percentile is within ~2% of the maximum
# for a compact, uniformly filled uv plane, so this changes nothing for mocks.
BASELINE_PERCENTILE = 95.0


@dataclass
class RunResult:
    geometry: ImageGeometry
    products: list[ProductSet]
    written: dict
    scan: dict | None
    uvdata: UVData
    parameters: dict | None = None

    @property
    def model(self) -> np.ndarray:
        return self.products[0].model_mesh

    @property
    def rms(self) -> float:
        return self.products[0].rms


def resolve_uncertainty_mode(uncertainty: str | None, uncertainty_map: bool | None = None) -> str:
    """The uncertainty mode from the new keyword or the deprecated boolean.

    ``uncertainty`` wins; otherwise ``uncertainty_map`` True means
    "statistical" and False "none"; with neither,
    "none" (the default since Oct 2026: the uncertainty products cost as much
    as the fit on large data, and which kind to trust is the user's call --
    docs/uncertainty.md).
    """
    if uncertainty is None:
        if uncertainty_map is None:
            return "none"
        return "statistical" if uncertainty_map else "none"
    mode = str(uncertainty).lower()
    if mode == "systematic":
        raise ValueError(
            'uncertainty="systematic" (statistical + prior systematic) was removed '
            'in Oct 2026; use "statistical" or "bayesian" (docs/uncertainty.md)')
    if mode not in fitting.UNCERTAINTY_MODES:
        raise ValueError(
            f"uncertainty must be one of {', '.join(fitting.UNCERTAINTY_MODES)}, "
            f"not {uncertainty!r}")
    return mode


def resolve_streaming(
    streaming,
    dataset,
    *,
    mode: str = "mfs",
    inversion: str = "auto",
    point_sources=False,
    image_centre="0,0",
    chunk_k: int | None = None,
):
    """Turn `streaming="auto"` into a decision, and say why.

    Returns ``(stream, header)``: whether to run `run_streamed`, and -- when
    the decision needed the file's header -- the `StreamHeader` already
    scanned, so `run_streamed` does not read it twice.

    `auto` streams whenever streaming can give the same answer as the
    in-memory path, which since parity was established on JAX is every case
    `run_streamed` supports: a dataset on disk (an in-memory UVData is
    already held, so there is nothing to save), no point components in cube
    mode, and the
    sparse inversion -- which under `inversion="auto"` means the same
    visibility threshold `resolve_inversion` applies, so a small dataset
    still takes the dense path it always did. Cube mode and recentring both
    stream. Each `auto` that does not stream logs its reason.

    True and False are the user's word: True hands an unsupported
    combination to `run_streamed`, which refuses it rather than
    approximating; False is the in-memory path whatever the data.
    """
    if streaming is True or streaming is False:
        return bool(streaming), None
    if streaming != "auto":
        raise ValueError(
            f"unknown streaming {streaming!r}: 'auto', True or False"
        )
    if inversion not in ("auto", "dense", "sparse"):
        # the same refusal `resolve_inversion` gives, before a file is read
        raise ValueError(
            f"unknown inversion {inversion!r}: 'auto', 'dense' or 'sparse'"
        )

    def _hold(why):
        logger.info("streaming auto -> in memory: %s", why)
        return False, None

    if not isinstance(dataset, (str, Path)):
        return _hold(
            "the dataset is already in memory, so streaming it would save "
            "nothing"
        )
    if point_sources and mode == "cube":
        # MFS points stream (`streamed_points`): their terms are sums over
        # visibilities like everything else, accumulated on fine grids. The
        # cube's per-channel point fits are not wired to that yet.
        return _hold(
            "point components in cube mode are fitted per channel, which the "
            "streamed cube does not do yet"
        )
    if point_sources:
        from . import streaming as stm

        if not stm.nufftax_available():
            return _hold(
                "streamed point components need nufftax for their "
                "oversampled grids, and it is not installed"
            )
    if inversion == "dense":
        return _hold("--inversion dense was asked for")
    reason = fitting.sparse_inversion_diagnosis()
    if reason is not None:
        return _hold(reason)
    from . import streaming as stm

    header = stm.scan_header(dataset, int(chunk_k or stm.STREAM_CHUNK_K))
    if (
        inversion == "auto"
        and header.n_samples < fitting.SPARSE_AUTO_MIN_VISIBILITIES
    ):
        return _hold(
            f"only {header.n_samples} visibilities, below the "
            f"{fitting.SPARSE_AUTO_MIN_VISIBILITIES} at which the w-tilde path "
            "pays for its kernel build, so the dense in-memory path is used. "
            "Pass --streaming (or --inversion sparse) to stream anyway"
        )
    logger.info(
        "streaming auto -> streamed: %d visibilities on the MFS sparse path, "
        "read once and never held. Pass --no-streaming for the in-memory path.",
        header.n_samples,
    )
    return True, header


def normalise_point_sources(value):
    """`run`'s ``point_sources`` as False, True (auto-detect), or a list of
    image ``(x, y)`` positions.

    The trap this closes: ``run(point_sources=(0, 0))`` -- one position, at
    the phase centre -- is a non-empty tuple, so it read as *true* and
    switched on auto-detection, while only a list counted as positions. The
    position was silently dropped. And a flat ``[0, 0]`` crashed. A bare pair
    is now one position, whatever its values.
    """
    if value is None or value is False:
        return False
    if value is True or (isinstance(value, str) and value.lower() == "auto"):
        return True
    if isinstance(value, str):
        x, y = (float(v) for v in value.replace("(", "").replace(")", "").split(","))
        return [(x, y)]
    seq = list(value)
    if not seq:
        return False
    if len(seq) == 2 and all(np.isscalar(v) and not isinstance(v, (str, bool))
                             for v in seq):
        return [(float(seq[0]), float(seq[1]))]
    out = []
    for q in seq:
        q = list(q)
        if len(q) != 2:
            raise ValueError(
                f"point_sources: {q!r} is not an (x, y) position in arcsec")
        out.append((float(q[0]), float(q[1])))
    return out


def _jsonable_call(call: dict) -> dict:
    """`run`'s arguments, made safe for JSON: a dataset held in memory is
    named rather than serialised."""
    out = {}
    for k, v in call.items():
        if k == "dataset" and not isinstance(v, (str, Path)):
            v = f"<in-memory {type(v).__name__}>"
        elif isinstance(v, Path):
            v = str(Path(v).expanduser().resolve())
        elif k == "dataset":
            v = str(Path(v).expanduser().resolve())
        elif isinstance(v, tuple):
            v = list(v)
        out[k] = v
    return out



def _check_mesh_options(mesh_type, emission_mask, positive_only, point_sources):
    from . import adaptive_mesh

    if mesh_type not in adaptive_mesh.MESH_TYPES:
        raise ValueError(f"mesh_type must be one of {adaptive_mesh.MESH_TYPES}, "
                         f"not {mesh_type!r}")
    irregular = mesh_type != "rectangular" or emission_mask is not None
    if emission_mask is not None and not positive_only:
        raise ValueError(
            "--mask holds the model at zero outside the mask through the "
            "non-negative solver, so it needs positivity: drop --no-positive")
    if emission_mask is not None:
        logger.info("--mask: positivity is enforced (the mask's zero boundary "
                    "is held by the non-negative solver)")
    if emission_mask is not None and point_sources:
        # the bordered point system is solved without positivity, and the
        # mask's zero ring is held only by the non-negative solver
        raise NotImplementedError(
            "point components are not available with --mask yet: the point "
            "solve is unconstrained, and the mask's zero boundary is held by "
            "the non-negative solver")
    return irregular


def _load_emission_mask(emission_mask, geometry, meta):
    if emission_mask is None:
        return None
    from . import mask as mask_mod

    return mask_mod.load(emission_mask, geometry.shape_native, geometry.pixel_scale, meta)


def _model_pixels(geometry, mesh_type, mesh_points) -> int:
    """How many pixels the model will have: the rectangle's, or a Hilbert
    mesh's points. Sizes the memory estimate and the criterion's data per
    pixel, which used to count the 192^2 rectangle for a 3000-point mesh."""
    if mesh_type == "hilbert":
        from . import adaptive_mesh

        return int(mesh_points or adaptive_mesh.default_points(geometry))
    return int(geometry.mesh_shape[0] * geometry.mesh_shape[1])


def _irregular_geometry(dataset, geometry, *, mesh_type, mesh_points, hilbert_power,
                        hilbert_floor, allowed, criterion, beam_scale, nu, chi2_target,
                        hilbert_weighting="snr"):
    """``geometry`` with its irregular mesh (`adaptive_mesh`) set, or as it was
    for a plain rectangle. A Hilbert mesh first fits a coarse rectangle for
    its adapt image."""
    import dataclasses

    from . import adaptive_mesh

    if mesh_type == "rectangular" and allowed is None:
        return geometry
    adapt = None
    if mesh_type == "hilbert":
        shape = adaptive_mesh.adapt_mesh_shape(geometry)
        logger.info("Hilbert mesh: adapt image from a %dx%d first pass (plain "
                    "Matern, unconstrained; negatives clipped)", *shape)
        # a coarse throwaway: its own warnings (a 16x16 mesh rarely reaches
        # the structure target) are about a fit nobody receives
        level = logger.level
        logger.setLevel(max(level, logging.ERROR))
        try:
            first = fitting.fit_dataset(
                dataset, dataclasses.replace(geometry, mesh_shape=shape, mesh=None),
                reg_kind="matern", criterion=criterion, nu=nu, fixed_scale=beam_scale,
                positive_only=False, chi2_target=chi2_target, warn_on_chi2=False)
        finally:
            logger.setLevel(level)
        adapt = np.asarray(first.model_image)
        del first
    snr = (adaptive_mesh.snr_map(adapt, dataset, geometry.pixel_scale)
           if adapt is not None and hilbert_weighting == "snr" else None)
    if snr is not None:
        logger.info("Hilbert points shared out by the first pass's S/N (peak %.0f): "
                    "%.0f%% evenly, %.0f%% by a soft S/N above %g, %.0f%% to the peak",
                    float(snr.max()), 100 * adaptive_mesh.HILBERT_SNR["background"],
                    100 * (1 - adaptive_mesh.HILBERT_SNR["background"]
                           - adaptive_mesh.HILBERT_SNR["peak"]),
                    adaptive_mesh.HILBERT_SNR["snr_noise"],
                    100 * adaptive_mesh.HILBERT_SNR["peak"])
    mesh = adaptive_mesh.build(
        geometry, mesh_type, n_points=mesh_points, adapt=adapt, allowed=allowed,
        power=hilbert_power, floor=hilbert_floor, beam=beam_scale, snr=snr,
        weighting=hilbert_weighting)
    logger.info("mesh: %s", mesh.describe())
    return dataclasses.replace(geometry, mesh=mesh)


def run(
    dataset: str | Path | UVData,
    fov: float,
    mode: str = "mfs",
    out: str | Path = "pyuvimage_out",
    pixel_scale: float | str = "auto",
    mesh_shape: tuple[int, int] | None = None,
    reg: str = "adaptive",
    coefficient: float | str = "auto",
    reg_scale: float | str = "auto",
    nu: float = fitting.DEFAULT_NU,
    envelope_fwhm: float | str = "auto",
    envelope_centre: tuple[float, float] | str = "auto",
    image_centre: tuple[float, float] | str = "0,0",
    envelope_floor: float = 1e-2,
    adapt_power: float = fitting.ADAPT_POWER,
    criterion: str = "auto",
    cube_prior: str = "mfs",
    chi2_target: float = 1.0,
    positive_only: bool = True,
    enforce_positive: bool = False,
    transformer: str = "auto",
    inversion: str = "auto",
    kernel_cache: str | None = None,
    mask_shape: str = "square",
    oversample: int = 2,
    pb_correction: bool = True,
    dish_diameter: float | None = None,
    pb_factor: float = primary_beam.DEFAULT_PB_FACTOR,
    pb_in_model: bool = False,
    uncertainty: str | None = None,
    uncertainty_map: bool | None = None,
    posterior_samples: int = 0,
    point_sources: bool | str | tuple | list | None = None,
    point_significance: float = 5.0,
    max_points: int = 5,
    point_retune: bool = True,
    points_only: bool = False,
    point_refine: bool = True,
    gaussians: list | None = None,
    write: bool = True,
    streaming: bool | str = "auto",
    chunk_k: int | None = None,
    reload: bool = False,
    pynufft_shift: bool = True,
    input_parameters: dict | None = None,
    workers: int | str = 1,
    mesh_type: str = "rectangular",
    mesh_points: int | None = None,
    hilbert_power: float = 1.0,
    hilbert_floor: float = 0.02,
    hilbert_weighting: str = "snr",
    emission_mask: str | Path | None = None,
    cube_mesh: str = "auto",
) -> RunResult:
    """Reconstruct an image (mfs) or image cube (cube) from visibilities.

    Parameters (all optional except ``fov``):
        dataset: path of a pyuvimage dataset directory (from ``pyuvimage
            import``), a legacy pyuvimage_dev export directory, or a UVData.
        fov: full field of view of the reconstruction [arcsec].
        mode: "mfs" (single image from all channels) or "cube" (per-channel).
        pixel_scale: "auto" (Nyquist, 0.5/b_max) or arcsec.
        reg: the source prior (regularisation scheme):
            matern | exponential (Gaussian-process priors with a correlation
            length, the PyAutoLabs default), constant (nearest-neighbour
            gradient), or adapt (two-stage brightness-adaptive).
        coefficient: "auto" (optimised) or a fixed prior strength.
        reg_scale: "auto" (optimised) or the kernel correlation length in
            arcsec (kernel priors only).
        nu: Matern smoothness (0.5 = exponential, higher = smoother).
        envelope_fwhm: for reg="gaussian", the FWHM [arcsec] of the Gaussian
            envelope on the prior width; "auto" sizes it from the extent of
            the significant emission in the dirty image, "optimise" fits it
            as a free hyperparameter alongside the coefficient.
        envelope_centre: (y, x) arcsec offset of the envelope; "auto" places
            it at the dirty-image peak (not necessarily the phase centre),
            "centre" forces the phase centre.
        envelope_floor: prior width far from the centre, relative to the
            centre (smaller suppresses distant structure more strongly).
        criterion: how the prior hyperparameters are optimised. "auto"
            (default) picks between the first two on data per model pixel --
            see `fitting.resolve_criterion`. "discrepancy" drives chi^2 to
            chi2_target * N; "structure" drives the residual map's structure
            ratio to 1, which is the more discriminating of the two wherever
            it is calibrated; "evidence" maximises the Bayesian evidence, as
            PyAutoLabs does.
        chi2_target: target chi^2/N for the discrepancy criterion.
        image_centre: where to centre the reconstruction. "0,0" (default) is
            the phase centre, and "centre" is a synonym for it;
            "auto" finds the brightest peak in a
            wide-field dirty image and centres there; or an **(x, y)** offset
            in arcsec from the phase centre in image axes -- +x right and +y
            up, as read off summary.png. RA increases leftward, so dRA = -x;
            products are still written in dRA/dDec, matching the WCS. Same
            convention as ``point_sources``. The visibilities are
            rotated by an exact phase ramp and
            the output WCS follows, so a source several arcsec off the phase
            centre no longer forces a field big enough to reach it from the
            centre -- and cost goes as the square of the field.
        positive_only: constrain the source to non-negative flux.
        enforce_positive: keep positivity even when the non-negative solver
            looks unreliable. By default pyuvimage tests the solver and
            silently falls back to the unconstrained solve if it is ignoring
            the prior or fitting far worse -- which is right when the goal is
            a good image, and wrong when a strictly non-negative model is the
            point. Set this to keep positivity and take the warning instead.
        dish_diameter: antenna diameter [m] for the primary beam; defaults to
            the value stored at import.
        pb_in_model: put the primary beam in the forward model, so the source
            prior acts on the true sky rather than the apparent sky (PB x I).
            Matters where emission reaches the outer PB: an apparent-sky prior
            reads the PB's dimming as faint emission and smooths it away. The
            products are unchanged in kind (`model` apparent, `model_pbcor`
            true); the mesh values are the true sky. The PB is autoarray's
            (`Interferometer(primary_beam=...)`, applied per image pixel:
            F = M^T P W~ P M, D = M^T P d~); sparse inversion only.
        streaming: read the visibilities once, in chunks, and hold nothing
            per visibility: the w-tilde kernel, the dirty images and the
            chi^2 constants are accumulated in one pass (and cached), and the
            fit runs on them alone. Memory then does not depend on the number
            of visibilities at all -- a 200-million-sample MFS cube fits in
            about a gigabyte. "auto" (default) streams whenever the run can be
            streamed -- a dataset on disk, the sparse inversion, no point
            components in cube mode -- and otherwise holds the data as
            before, saying which and why (`resolve_streaming`). True refuses
            an unsupported combination rather than falling back; False is
            the in-memory path regardless. See `run_streamed`.
        chunk_k: visibilities per streamed chunk (streaming only).
        reload: read the visibilities again even when the streamed terms (or
            the w-tilde kernel) for this file and geometry are cached, and
            replace the cache. The cache is keyed on the file's path, size
            and modification time, so this is for a file rewritten in place
            with both unchanged, or for ruling the cache out.
        point_sources: analytic point components. None or False (default):
            none. True or "auto": auto-detect them. An **(x, y)** pair in
            arcsec, image axes as ``image_centre``, or a list of pairs: fit
            points there (refined). ``(0, 0)`` is the phase centre -- a
            position, not "off": a bare pair used to be read as "auto-detect"
            and the position silently ignored.
        points_only: fit point components alone -- no mesh, no prior
            (`pointonly.run_points`). Positions from ``point_sources`` (a
            list) or detected above ``point_significance``, at most
            ``max_points``; statistical errors on flux and position. MFS only.
            Returns a `pointonly.PointRunResult`.
        point_refine: with ``points_only`` and given positions, False keeps
            them fixed (flux errors only).
        gaussians: with ``points_only``, elliptical Gaussian components:
            [(x, y[, fwhm_major[, fwhm_minor, pa_deg]])], image axes as
            ``point_sources``, arcsec and degrees east of north. Starting
            values: position, size, PA and flux are all fitted (in memory).
            Points are then detected only if ``point_sources`` is True.
        input_parameters: what to write to ``input_parameters.json`` in
            ``out``. The CLI passes its options in ``--config`` form, so a run
            can be repeated with ``pyuvimage fit --config``; a direct call
            records this function's own keyword arguments instead.
        uncertainty: what the uncertainty products contain -- "none"
            (default: no uncertainty.fits or snr.fits), "statistical" (the
            posterior width at the fitted prior strength) or "bayesian" (the posterior
            marginalised over the prior strength, with model_bayesian.fits);
            see `fitting.UNCERTAINTY_MODES` and docs/uncertainty.md.
        workers: cube mode only -- how many channels to fit at once, each in
            its own process (`parallel`): 1 (default, serial), a number, or 0
            / "auto" for one per core. Capped by the channel count and by the
            memory available for that many channel fits; BLAS threads are
            shared out between the workers.
        uncertainty_map: deprecated: True means uncertainty="statistical",
            False "none". Ignored when ``uncertainty`` is given.
        pynufft_shift: apply the half-pixel phase ramp that aligns the pynufft
            transformer with the DFT (default). False reproduces the
            uncorrected upstream transformer: self-consistent, but the sky
            lands half a pixel from the WCS in both axes. Only the pynufft
            backend is affected. See `fitting.PYNUFFT_HALF_PIXEL_SHIFT`.
    """
    call = {k: v for k, v in locals().items() if k != "input_parameters"}
    point_sources = normalise_point_sources(point_sources)
    if write:
        from .config import write_input_record

        write_input_record(
            out,
            input_parameters if input_parameters is not None
            else _jsonable_call(call),
            cli=input_parameters is not None,
        )

    from ._jax_guard import report_if_disabled, report_if_numba_missing

    report_if_disabled()
    report_if_numba_missing()
    fitting.PYNUFFT_HALF_PIXEL_SHIFT = bool(pynufft_shift)
    if not pynufft_shift:
        logger.warning(
            "pynufft half-pixel shift disabled: if the pynufft backend runs, "
            "the reconstruction sits half a pixel from the WCS in both axes"
        )
    if mode not in ("mfs", "cube"):
        raise ValueError("mode must be 'mfs' or 'cube'")
    if gaussians and not points_only:
        raise NotImplementedError("Gaussian components are fitted with points_only "
                                  "(--points-only) only")
    if points_only:
        if mode != "mfs":
            raise NotImplementedError("--points-only fits an MFS model only")
        from .pointonly import run_points

        return run_points(
            dataset, fov, out=out, pixel_scale=pixel_scale, oversample=oversample,
            image_centre=image_centre,
            positions=point_sources if isinstance(point_sources, list) else None,
            gaussians=gaussians, detect=True if point_sources is True else None,
            significance=point_significance, max_points=max_points,
            refine=point_refine, pb_correction=pb_correction,
            dish_diameter=dish_diameter, pb_factor=pb_factor, streaming=streaming,
            chunk_k=chunk_k, kernel_cache=kernel_cache, reload=reload,
            transformer=transformer, mask_shape=mask_shape, write=write,
        )
    irregular = _check_mesh_options(mesh_type, emission_mask, positive_only, point_sources)
    if cube_mesh not in CUBE_MESH_MODES:
        raise ValueError(f"cube_mesh must be one of {CUBE_MESH_MODES}, not {cube_mesh!r}")
    if emission_mask is not None:
        enforce_positive = True
    uncertainty = resolve_uncertainty_mode(uncertainty, uncertainty_map)
    stream, header = resolve_streaming(
        streaming, dataset, mode=mode, inversion=inversion,
        point_sources=point_sources, image_centre=image_centre, chunk_k=chunk_k,
    )
    if stream:
        return run_streamed(
            dataset, fov, out=out, pixel_scale=pixel_scale, mesh_shape=mesh_shape,
            reg=reg, coefficient=coefficient, reg_scale=reg_scale, nu=nu,
            envelope_fwhm=envelope_fwhm, envelope_centre=envelope_centre,
            envelope_floor=envelope_floor, adapt_power=adapt_power,
            criterion=criterion, chi2_target=chi2_target,
            positive_only=positive_only, enforce_positive=enforce_positive,
            kernel_cache=kernel_cache, mask_shape=mask_shape, oversample=oversample,
            pb_correction=pb_correction, dish_diameter=dish_diameter,
            pb_factor=pb_factor, pb_in_model=pb_in_model,
            uncertainty=uncertainty, posterior_samples=posterior_samples, write=write,
            mode=mode, inversion=inversion, image_centre=image_centre,
            point_sources=point_sources, point_significance=point_significance,
            max_points=max_points, point_retune=point_retune,
            chunk_k=chunk_k, reload=reload,
            header=header, cube_prior=cube_prior, transformer=transformer,
            workers=workers, mesh_type=mesh_type, mesh_points=mesh_points,
            hilbert_power=hilbert_power, hilbert_floor=hilbert_floor,
            hilbert_weighting=hilbert_weighting,
            emission_mask=emission_mask, cube_mesh=cube_mesh,
        )
    uvd = (
        dataset
        if isinstance(dataset, (UVData, MultiSpwUVData))
        else read_dataset(dataset)
    )
    if uvd.n_spw > 1:
        logger.info(
            "dataset: %d spectral windows, %d channels and %d samples in "
            "total, %.6g-%.6g GHz (centre %.6g GHz)",
            uvd.n_spw, uvd.n_chan, uvd.n_samples,
            float(np.min(uvd.frequencies)) / 1e9,
            float(np.max(uvd.frequencies)) / 1e9,
            uvd.central_frequency / 1e9,
        )
    else:
        logger.info(
            "dataset: %d visibilities x %d channel(s), central frequency %.6g GHz",
            uvd.n_vis, uvd.n_chan, uvd.central_frequency / 1e9,
        )
    # a single very wide spw deserves the same warning as several combined
    _warn_wide_band(uvd, mode)

    uvd = _recentre(uvd, image_centre, fov, dish_diameter, transformer)

    b_max = uvd.max_baseline_wavelengths
    b_eff = uvd.baseline_percentile_wavelengths(BASELINE_PERCENTILE)
    geometry = resolve_geometry(
        fov_arcsec=fov,
        max_baseline_wavelengths=b_max,
        pixel_scale=pixel_scale,
        mesh_shape=mesh_shape,
        oversample=oversample,
        effective_baseline_wavelengths=b_eff,
    )
    logger.info(
        "mesh %dx%d at %.4g\"/pix (Nyquist %.4g\"), image grid %dx%d",
        *geometry.mesh_shape, geometry.mesh_pixel_scale,
        geometry.nyquist_pixel_scale, *geometry.shape_native,
    )
    if b_max > 1.5 * b_eff:
        # ...but do not advise a flag the user is already using: `auto` sizes
        # from b_95, every other setting is a deliberate choice.
        advice = (
            " Use --pixel-scale nyquist to sample the longest baselines "
            "instead." if pixel_scale == "auto" else ""
        )
        logger.info(
            "  baselines have a sparse long tail: %.0f%% of samples are within "
            "%.0f klambda but the longest is %.0f klambda, so %s.%s",
            BASELINE_PERCENTILE, b_eff / 1e3, b_max / 1e3,
            (
                f"the mesh is sized at "
                f"{nyquist_pixel_scale_arcsec(b_eff):.3g}\" rather than "
                f"{nyquist_pixel_scale_arcsec(b_max):.3g}\""
                if pixel_scale == "auto" else
                f"a mesh at {geometry.mesh_pixel_scale:.3g}\" is finer than "
                f"the bulk of the data constrains "
                f"({nyquist_pixel_scale_arcsec(b_eff):.3g}\")"
            ),
            advice,
        )
    n_pix = _model_pixels(geometry, mesh_type, mesh_points)
    n_image_pixels = int(np.prod(geometry.shape_native))
    from . import matfree

    if n_pix > matfree.MATRIX_FREE_MIN_MESH_PIXELS and mesh_type != "hilbert":
        logger.warning(
            "a %dx%d mesh (%d pixels) is above the %d where the matrix-free "
            "solve takes over, but that solve runs on the streamed path only "
            "and this run is in memory (streaming %r). The dense algebra here "
            "costs O(n_mesh^3) per solve and O(n_mesh^2) memory: give a "
            "dataset on disk with --streaming, or a coarser --mesh.",
            *geometry.mesh_shape, n_pix, matfree.MATRIX_FREE_MIN_MESH_PIXELS,
            streaming)
    # Order matters here, and it is the opposite of what it used to be.
    #
    # The inversion is resolved FIRST, because the transformer choice depends
    # on it: `auto` vetoes the JAX NUFFT when its mapping-matrix gather buffer
    # will not fit, and on the sparse path no mapping matrix is ever
    # transformed, so that veto is about a cost that will never be paid. On
    # 9io9 it reads 1488 GB for a build that does not happen, against 1.0 GB
    # for the single-image transforms that do.
    #
    # Both are resolved before the memory report, since which backend runs
    # changes that answer by two orders of magnitude.
    #
    # `auto` is resolved once, here, so that everything downstream -- the
    # memory report, the guards, fit_parameters.json -- sees the concrete
    # choice rather than re-deriving it or recording "auto". The noise is the
    # post-recentring one, which is what the w-tilde kernel would be built on.
    if pb_in_model and inversion == "auto":
        # the PB enters through the sparse operator (`fitting.attach_primary_beam`)
        logger.info("--pb-in-model: using the sparse (w-tilde) inversion")
        inversion = "sparse"
    inversion = fitting.resolve_inversion(
        inversion, n_vis=uvd.n_samples, point_sources=point_sources,
    )
    transformer_cls = fitting.resolve_transformer(
        n_vis=uvd.n_samples,
        transformer=transformer,
        n_image_pixels=n_image_pixels,
        n_mesh_pixels=n_pix,
        inversion=inversion,
    )
    # The scale check needs the transformer, so it comes after it rather than
    # inside `resolve_inversion`. Under `auto` a mismatch is a reason to use
    # dense, not to stop -- and the transformer is then re-resolved, because
    # the dense path has a gather buffer to worry about again.
    if inversion == "sparse":
        try:
            fitting.assert_adjoint_scale_consistent(transformer_cls)
        except Exception as e:
            logger.info("inversion sparse -> dense: %s", e)
            inversion = "dense"
            transformer_cls = fitting.resolve_transformer(
                n_vis=uvd.n_samples, transformer=transformer,
                n_image_pixels=n_image_pixels, n_mesh_pixels=n_pix,
                inversion="dense",
            )
    if inversion == "sparse":
        # The W~ reduction assumes sigma_re == sigma_im, so the sparse path
        # pools the two in quadrature -- the same thing `--image-centre`
        # already does on every recentred fit, since a phase rotation mixes
        # the real and imaginary parts. Pooling preserves the total variance
        # exactly, so chi^2 statistics are untouched.
        #
        # How far apart they are changes what is *said*, not which path runs.
        # Thermal noise has the two equal by construction, so an ordinary
        # difference is scatter in the estimator and pooling is the better
        # estimate of both (twice the sample size). A large one might not be,
        # and then pooling weights the real and imaginary parts equally when
        # the noise map says they should not be -- so that gets a warning
        # naming `--inversion dense`, which makes no such assumption.
        #
        # It is a warning rather than a fallback because the fallback was the
        # more expensive mistake. Refusing sparse silently sends a large
        # dataset onto the dense mapping matrix -- tens of GB and hours -- for
        # a difference the user is better placed to judge than a threshold is,
        # and the threshold kept moving as real data came in above it (5% ->
        # 25%; Ruby reads 9.1% unrecentred, 9io9 15.6%). Say it plainly and
        # leave the choice where it belongs.
        from .uvdata import describe_pooling, reim_asymmetry, with_pooled_noise

        level, message = describe_pooling(reim_asymmetry(uvd.noise))
        if level is not None:
            logger.log(level, message)
            uvd = with_pooled_noise(uvd)
    if inversion == "sparse":
        if mode == "cube" and uvd.n_chan > 1:
            # Each channel's uv coordinates are the same metres scaled by its
            # own frequency, so each needs its own kernel. That sounds
            # expensive and is not: a channel's build streams only that
            # channel's visibilities, so n_chan builds over n_vis/n_chan each
            # come to one pass over the dataset -- the same total work as the
            # single MFS kernel, in the same fixed memory.
            logger.info(
                "cube mode: building one w-tilde kernel per channel (%d of "
                "them). Each streams only its own channel's visibilities, so "
                "the total is one pass over the dataset -- the same work as "
                "the single MFS kernel, at %d x the (small) kernel storage.",
                uvd.n_chan, uvd.n_chan,
            )
        reason = fitting.sparse_inversion_diagnosis()
        if reason is not None:
            raise RuntimeError(reason)

    prior_thin = 1
    if cube_prior not in CUBE_PRIOR_MODES:
        raise ValueError(f"unknown cube_prior {cube_prior!r}: one of {CUBE_PRIOR_MODES}")
    if cube_prior == "per-channel" and coefficient != "auto":
        raise ValueError("a fixed coefficient (--lambda) and --cube-prior per-channel "
                         "contradict each other: the second chooses the strength per "
                         "channel")
    if mode == "cube" and uvd.n_chan > 1 and cube_prior != "mfs":
        # both judged, and the per-channel first pass sized, on one
        # channel's worth of data
        prior_thin = int(uvd.n_chan)
    fitting.check_memory(
        uvd.n_samples, n_pix, transformer_cls,
        n_chan=uvd.n_chan if mode == "cube" else None,
        prior_thin=prior_thin,
        inversion=inversion,
        n_image_pixels=n_image_pixels,
    )
    # Resolve `auto` once, here, so that everything downstream -- the fits,
    # the point-source retune, `fit_parameters.json` -- sees the concrete
    # choice rather than re-deriving it or recording "auto".
    # Judged on the data each *fit* sees, not the whole dataset: with
    # `cube_prior="channel"` the prior pass and every channel fit see
    # n_samples / n_chan points, so an 8-channel cube at 10 data per pixel
    # per channel was being judged as 80 -- exactly the regime
    # `resolve_criterion` says the structure ratio is uncalibrated in.
    n_data_fit = 2 * (uvd.n_samples // prior_thin)
    criterion = fitting.resolve_criterion(
        criterion, n_data=n_data_fit, n_mesh_pixels=n_pix
    )
    # the real sample count: flags remove samples, and for ragged multi-spw
    # data n_vis * n_chan is not even a meaningful product
    n_data_all = 2 * uvd.n_samples
    if n_pix > n_data_fit:
        logger.warning(
            "the model has more pixels (%d) than data points (%d): the "
            "reconstruction is under-constrained and its faint structure is "
            "set mainly by the source prior, not the data. Residuals can look "
            "smaller than the noise even at chi^2/N = 1. Consider a smaller "
            "--fov or a coarser --pixel-scale if the source allows it.",
            n_pix, n_data_fit,
        )

    dish = dish_diameter or uvd.meta.get("dish_diameter_m")
    if pb_correction and not dish:
        logger.warning(
            "no dish diameter known: skipping primary-beam products "
            "(pass dish_diameter=... to enable)"
        )
        pb_correction = False

    # ----------------------------------------------------------------- MFS
    uv, d, n = uvd.flattened()
    # In cube mode this fit exists only to fix the prior the channels share,
    # and it is `n_chan` times the size of any one channel -- the single step
    # that makes an otherwise affordable cube run out of memory. It does not
    # need every visibility: thinning by f scales the fitted coefficient by
    # 1/f exactly (see `fitting.cube_prior_subsample_factor`), so thin it and
    # scale back.
    if prior_thin > 1:
        rng = np.random.default_rng(0)
        keep = rng.choice(len(d), size=len(d) // prior_thin, replace=False)
        keep.sort()
        uv, d, n = uv[keep], d[keep], n[keep]
        logger.info(
            "cube mode: %s, on a random 1 visibility in %d (%d of %d). Costs "
            "%.1f GB instead of %.1f GB.",
            _thin_purpose(cube_prior), prior_thin, len(d), uvd.n_samples,
            fitting.estimate_peak_memory_gb(len(d), n_pix),
            fitting.estimate_peak_memory_gb(uvd.n_samples, n_pix),
        )
    mfs_dataset = fitting.make_dataset(
        uv, d, n, geometry, transformer_cls, mask_shape=mask_shape
    )
    # Hoisted: cube mode needs the same directory once per channel.
    if kernel_cache is not None:
        kernel_cache_dir = kernel_cache
    elif out is not None:
        kernel_cache_dir = Path(out).parent
    else:
        kernel_cache_dir = None
    if inversion == "sparse":
        mfs_dataset = fitting.with_sparse_operator(
            mfs_dataset, uv, n, geometry, cache_dir=kernel_cache_dir,
            reuse_cache=not reload,
        )
    logger.info("fitting MFS image (%d visibility samples)...", len(d))
    # The natural correlation length of a Gaussian-process source prior is
    # the resolution element: structure finer than the synthesised beam is
    # not constrained by the data. Measure it before fitting.
    beam_scale = None
    envelope = None
    needs_beam = bool(point_sources) or (
        reg in fitting.KERNEL_REGULARIZATIONS
        and (reg_scale == "auto" or reg in fitting.ENVELOPE_REGULARIZATIONS)
    )
    beam_size = None
    # One dirty imager for the MFS dataset. Each construction is a full
    # adjoint transform for the dirty beam, and this function used to build
    # four of them (beam fit, envelope estimate, point-source fit, products).
    imager = beam_mod.DirtyImager(mfs_dataset)
    if needs_beam:
        b = beam_mod.fit_beam(imager.dirty_beam, geometry.pixel_scale)
        beam_size = float(np.sqrt(b.bmaj_arcsec * b.bmin_arcsec))
    if reg in fitting.KERNEL_REGULARIZATIONS:
        if reg_scale == "auto":
            beam_scale = beam_size
            logger.info(
                "source prior correlation length set to the beam size: "
                "%.4g arcsec", beam_scale,
            )
        elif reg_scale != "optimise":
            beam_scale = float(reg_scale)
    if reg in fitting.ADAPTIVE_REGULARIZATIONS:
        envelope = {"floor": float(envelope_floor),
                    "power": float(adapt_power)}
        if reg == "gibbs":
            envelope["ell_floor"] = fitting.GIBBS_ELL_FLOOR
    if reg in fitting.ENVELOPE_REGULARIZATIONS:
        auto_centre, auto_fwhm = envelope_mod.estimate_envelope(
            imager.dirty_image(np.asarray(mfs_dataset.data)),
            pixel_scale=geometry.pixel_scale,
            rms=imager.rms,
            beam_fwhm=beam_size,
            max_fwhm=geometry.fov_arcsec / 2.0,
        )
        optimise_env = envelope_fwhm == "optimise"
        if optimise_env and coefficient != "auto":
            # a numeric coefficient used to make `_fixed_prior` return a full
            # prior, and `fit_dataset` then skipped the search that the
            # envelope width needed -- "optimise" was silently ignored
            logger.info(
                "--envelope-fwhm optimise with a fixed coefficient: the "
                "coefficient is held at %.4g and only the envelope width is "
                "searched", float(coefficient),
            )
        fwhm = (
            auto_fwhm if envelope_fwhm in ("auto", "optimise")
            else float(envelope_fwhm)
        )
        if envelope_centre == "auto":
            centre = auto_centre
        elif envelope_centre == "centre":
            centre = (0.0, 0.0)
        else:
            centre = (float(envelope_centre[0]), float(envelope_centre[1]))
        envelope = {"fwhm": fwhm, "floor": float(envelope_floor),
                    "centre": centre}
        logger.info(
            "Gaussian envelope prior: FWHM %.4g arcsec centred on "
            "(dy=%.3g, dx=%.3g) arcsec [dirty-image peak] (floor %.3g)",
            fwhm, centre[0], centre[1], envelope_floor,
        )

    optimise_env = bool(
        reg in fitting.ENVELOPE_REGULARIZATIONS and envelope_fwhm == "optimise"
    )
    fixed_prior = _fixed_prior(
        reg, coefficient, reg_scale, nu, beam_scale, optimise_envelope=optimise_env,
    )
    if pb_in_model:
        envelope = _pb_prior_envelope(
            envelope, geometry, uvd.central_frequency, dish, pb_factor,
            uvd.meta.get("image_centre_offset_arcsec"),
        )
        if inversion != "sparse":
            raise NotImplementedError(
                "--pb-in-model needs the sparse (w-tilde) inversion (--inversion sparse)")
        fitting.attach_primary_beam(mfs_dataset, envelope["primary_beam"])
    allowed = None
    if irregular:
        allowed = _load_emission_mask(emission_mask, geometry, uvd.meta)
        geometry = _irregular_geometry(
            mfs_dataset, geometry, mesh_type=mesh_type, mesh_points=mesh_points,
            hilbert_power=hilbert_power, hilbert_floor=hilbert_floor,
            hilbert_weighting=hilbert_weighting, allowed=allowed,
            criterion=criterion, beam_scale=beam_scale, nu=nu, chi2_target=chi2_target)
    mfs_fit = fitting.fit_dataset(
        mfs_dataset, geometry, reg_kind=reg, prior=fixed_prior,
        positive_only=positive_only, enforce_positive=enforce_positive,
                criterion=criterion,
        nu=nu, fixed_scale=beam_scale, envelope=envelope,
        optimise_envelope=optimise_env,
        chi2_target=chi2_target,
        # With point components to come, a high chi^2 here is expected rather
        # than alarming -- an unmodelled compact source is the commonest
        # reason for it. The warning after the point fit judges the model the
        # user actually gets.
        warn_on_chi2=False,   # the delivered model is judged below, once
    )
    # Optional analytic point components, solved in the same linear system.
    # Opt-in: never added unless asked for, and auto-detected candidates are
    # kept only above `point_significance`.
    # (`_point_stage`, shared with `run_streamed`).
    point_solution = None
    if point_sources:
        from .pointsource import fit_point_sources

        mfs_fit, point_solution = _point_stage(
            mfs_fit, point_sources, n_data=2 * len(d), geometry=geometry,
            imager=imager, beam_size=beam_size,
            point_significance=point_significance, max_points=max_points,
            point_retune=point_retune, coefficient=coefficient,
            criterion=criterion, chi2_target=chi2_target, reg=reg,
            envelope=envelope, positive_only=positive_only,
            fit_points=lambda fit_obj, **kw: fit_point_sources(
                fit_obj.fit.inversion, mfs_dataset, geometry, **kw),
            refit=lambda envelope_np: fitting.fit_dataset(
                mfs_dataset, geometry, reg_kind=reg, criterion=criterion,
                # `prior=None` here re-optimised the coefficient even
                # when the user had fixed it with --lambda
                positive_only=positive_only, prior=fixed_prior, nu=nu,
                fixed_scale=beam_scale, envelope=envelope_np,
                chi2_target=chi2_target,
                warn_on_chi2=False,  # the point fit follows; see `_point_stage`
                # Was omitted here, and this is the fit that gets kept
                # whenever point components are found -- so
                # --enforce-positive was silently ignored on exactly the
                # runs that use it.
                enforce_positive=enforce_positive,
            ),
        )

    scan = mfs_fit.scan.as_dict() if mfs_fit.scan is not None else None
    n_data = 2 * len(d)
    if mfs_fit.chi_squared / n_data > fitting.CHI2_UNREACHABLE_FACTOR * chi2_target:
        logger.warning("the delivered model: %s", fitting.chi2_excess_message(
            mfs_fit.chi_squared / n_data, chi2_target, fitting.chi2_floor_of(mfs_fit, n_data)))

    products: list[ProductSet] = []
    if mode == "mfs":
        products.append(
            _products_for(mfs_fit, mfs_dataset, geometry, uvd,
                          uvd.central_frequency, pb_correction, dish, pb_factor,
                          oversample, uncertainty, imager=imager,
                          posterior_samples=posterior_samples)
        )
        freqs = np.atleast_1d(uvd.central_frequency)
        _report_dynamic_range(products[0], n_data_all, criterion,
                              region=getattr(geometry.mesh, "region", None))
    else:
        frozen = dict(mfs_fit.prior)
        # the MFS fit's own first-pass (plain Matern) prior: the channels'
        # first passes run at it -- the adaptive coefficient is the wrong
        # strength for a plain Matern prior (w <= 1 makes it the stiffer one)
        first_prior = getattr(mfs_fit, "first_pass_prior", None)
        # Points carried into the cube: the MFS pass decides *where* they
        # are, each channel fits its own amplitude at those fixed positions.
        # Until 1 Sep 2026 the channels were fitted with no point components
        # at all and the MFS points were stapled onto plane 0 only -- so a
        # point sat in every channel's residual (chi^2/N 8-10 against an MFS
        # of 1.0 on the mock) while `model.fits` plane 0 carried its flux.
        cube_points = None
        if point_solution is not None and point_solution.points:
            cube_points = [(p.d_ra, p.d_dec) for p in point_solution.points]
            # the retune is already in `frozen`: `PointAugmentedFit.prior`
            # folds `regularization_factor` into the coefficient
            logger.info(
                "cube mode: %d point source(s) carried into every channel at "
                "the MFS positions; amplitudes are fitted per channel",
                len(cube_points),
            )
        _log_cube_prior(cube_prior, frozen, criterion, uncertainty)
        # What the MFS guard actually ran with, not what was asked for: the
        # non-negative solver can be disabled mid-fit, and the channels must
        # follow that decision or `fit_parameters.json` misdescribes them.
        positive_only = bool(getattr(mfs_fit, "positive_only", positive_only))
        # The MFS dataset and fit are the largest objects in the run -- their
        # mapping matrix spans every channel's visibilities -- and from here
        # on only `frozen`, `scan` and a few scalars are needed. Holding them
        # through the channel loop adds the biggest term to the peak at
        # exactly the point where the channels are trying to allocate.
        if reg in fitting.ADAPTIVE_REGULARIZATIONS and envelope is not None:
            _log_channel_brightness()
        channel_mesh = _channel_mesh_spec(
            cube_mesh, geometry, mesh_type, mesh_points, hilbert_power,
            hilbert_floor, allowed, beam_scale, hilbert_weighting=hilbert_weighting)
        mfs_fit = _fit_summary(mfs_fit)
        mfs_dataset = None
        gc.collect()
        channel_chi2: list[float] = []
        shared = dict(
            n_chan=uvd.n_chan, geometry=geometry, transformer_cls=transformer_cls,
            mask_shape=mask_shape, inversion=inversion,
            kernel_cache_dir=kernel_cache_dir, reload=reload, reg=reg,
            frozen=frozen, positive_only=positive_only,
            enforce_positive=enforce_positive, criterion=criterion, nu=nu,
            envelope=envelope, chi2_target=chi2_target, cube_points=cube_points,
            beam_size=beam_size, meta=uvd.meta, pb_correction=pb_correction,
            dish=dish, pb_factor=pb_factor, oversample=oversample,
            uncertainty=uncertainty, channel_mesh=channel_mesh,
            posterior_samples=posterior_samples,
            per_channel_prior=cube_prior == "per-channel",
            first_prior=first_prior,
        )

        def task(c):
            ch = uvd.select(channel=c)
            uv_c, d_c, n_c = ch.flattened()
            return dict(shared, index=c, uv=uv_c, data=d_c, noise=n_c,
                        frequency=float(ch.frequencies[0]))

        n_workers = parallel.resolve_workers(
            workers, uvd.n_chan,
            per_task_gb=fitting.per_fit_memory_gb(
                max(uvd.n_samples // uvd.n_chan, 1), n_pix, n_image_pixels,
                transformer_cls, inversion))

        def report(res):
            c, chi2_n = res["index"], res["chi2_per_datum"]
            channel_chi2.append(chi2_n)
            logger.log(
                logging.WARNING if chi2_n > 1.3 * chi2_target else logging.INFO,
                "channel %d/%d: chi2/N = %.3f%s%s", c + 1, uvd.n_chan, chi2_n,
                "" if res["point_flux"] is None else
                f", point flux {res['point_flux']:.4g} Jy",
                _coefficient_note(res, cube_prior),
            )
            products.append(res["products"])

        if n_workers == 1:
            for c in range(uvd.n_chan):
                gc.collect()
                report(_fit_cube_channel(task(c)))
        else:
            # every channel is submitted at once (each task carries only its
            # own visibilities); results are taken in channel order
            with parallel.worker_pool(n_workers) as pool:
                futures = [pool.submit(_fit_cube_channel, task(c))
                           for c in range(uvd.n_chan)]
                for f in futures:
                    report(f.result())
        freqs = uvd.frequencies

    parameters = _parameter_record(
        uvd, geometry, mode, reg, criterion, chi2_target, positive_only,
        # what actually ran, not what was asked for: `fit_parameters.json`
        # used to say "auto" here while recording the resolved inversion
        transformer_cls.__name__, oversample, dish, pb_factor, pb_correction,
        mfs_fit, scan,
        envelope=envelope, point_solution=point_solution,
        prior_thin=prior_thin, inversion=inversion,
        # the data the recorded chi^2 was measured on -- the (possibly
        # thinned) MFS fit, not the whole dataset. In cube mode the two
        # differed by a factor n_chan and `fit_quality` read 0.25 while every
        # channel sat at 8.
        n_data_fitted=n_data,
        channel_chi2_per_datum=channel_chi2 if mode == "cube" else None,
        transformer_requested=transformer,
    )
    if mode == "cube" and cube_prior == "per-channel":
        parameters["source_prior"]["cube_prior"] = cube_prior
        parameters["source_prior"]["channel_coefficients"] = [
            float(p.coefficient) for p in products]
    parameters["source_flux"] = _source_flux_records(products)
    parameters["uncertainty"] = _uncertainty_records(products, uncertainty)
    # the record says which path ran; `run_streamed` writes a dict here
    parameters["streaming"] = False
    parameters["reload"] = bool(reload)
    parameters["pynufft_half_pixel_shift"] = bool(pynufft_shift)
    written = {}
    if write:
        written = write_products(
            products, geometry, uvd.meta, freqs, out, scan=scan,
            parameters=parameters,
        )
        logger.info("products written to %s", Path(out).resolve())
    return RunResult(
        geometry=geometry, products=products, written=written, scan=scan,
        uvdata=uvd, parameters=parameters,
    )


def run_streamed(
    dataset: str | Path | UVData | MultiSpwUVData,
    fov: float,
    out: str | Path = "pyuvimage_out",
    pixel_scale: float | str = "auto",
    mesh_shape: tuple[int, int] | None = None,
    reg: str = "adaptive",
    coefficient: float | str = "auto",
    reg_scale: float | str = "auto",
    nu: float = fitting.DEFAULT_NU,
    envelope_fwhm: float | str = "auto",
    envelope_centre: tuple[float, float] | str = "auto",
    envelope_floor: float = 1e-2,
    adapt_power: float = fitting.ADAPT_POWER,
    criterion: str = "auto",
    chi2_target: float = 1.0,
    positive_only: bool = True,
    enforce_positive: bool = False,
    kernel_cache: str | None = None,
    mask_shape: str = "square",
    oversample: int = 2,
    pb_correction: bool = True,
    dish_diameter: float | None = None,
    pb_factor: float = primary_beam.DEFAULT_PB_FACTOR,
    pb_in_model: bool = False,
    uncertainty: str | None = None,
    uncertainty_map: bool | None = None,
    posterior_samples: int = 0,
    write: bool = True,
    mode: str = "mfs",
    inversion: str = "auto",
    image_centre="0,0",
    point_sources=False,
    point_significance: float = 5.0,
    max_points: int = 5,
    point_retune: bool = True,
    chunk_k: int | None = None,
    use_jax_kernel: bool = False,
    reload: bool = False,
    header=None,
    cube_prior: str = "mfs",
    transformer: str = "auto",
    workers: int | str = 1,
    mesh_type: str = "rectangular",
    mesh_points: int | None = None,
    hilbert_power: float = 1.0,
    hilbert_floor: float = 0.02,
    hilbert_weighting: str = "snr",
    emission_mask: str | Path | None = None,
    cube_mesh: str = "auto",
) -> RunResult:
    """`run`, without ever holding the visibilities.

    The sparse inversion consumes F = M^T W~ M, D = M^T dirty, d^T N^-1 d and
    the noise normalisation -- all image- or mesh-sized -- and the products
    need the dirty beam, the data's dirty image and the kernel (the model's
    dirty image is W~ applied to the model image; the residual map is the
    difference). Every one of those is a sum over visibilities, so this reads
    the file once in chunks, accumulates them (`streaming.accumulate_sparse_terms`),
    caches them beside the output, and fits on a stub dataset that carries the
    operator and nothing else. Peak memory is the model's -- ~1 GB on a
    202-million-sample cube whose in-memory path needed 33 GB.

    Cube mode streams the file once, one channel at a time, into one
    `SparseTerms` per channel plus the terms the shared prior is fitted on
    (`streaming.channel_terms_for`); each channel is then a fit on its own
    stub, as `run` does it. Recentring is the same phase ramp `run` applies,
    chunk by chunk (`streaming.recentred`); "auto" images the whole stream
    once to find the source. What it still refuses: point components
    in cube mode, and `--inversion dense` (nothing to stream *to*).

    Point components (MFS) run on the same terms: the pass also accumulates
    the kernel and the dirty image on grids `POINT_OVERSAMPLE` times finer
    than the image, and every term the bordered system needs is read off
    them (`streamed_points.StreamedAugmentedSystem`).

    `use_jax_kernel` hands the per-chunk kernel accumulation to autoarray's
    JAX backend; the default NumPy backend is bit-identical to the in-memory
    build, which is what the equivalence tests check. `reload` streams the
    file again even when its terms are cached, and replaces the cache;
    `header` is a `StreamHeader` already scanned by `resolve_streaming`, so
    the flags are not read twice.
    """
    from . import streaming as stm
    from .uvdata import describe_pooling, reim_asymmetry

    if mode not in ("mfs", "cube"):
        raise ValueError("mode must be 'mfs' or 'cube'")
    uncertainty = resolve_uncertainty_mode(uncertainty, uncertainty_map)
    if cube_prior not in CUBE_PRIOR_MODES:
        raise ValueError(f"unknown cube_prior {cube_prior!r}: one of {CUBE_PRIOR_MODES}")
    if cube_prior == "per-channel" and coefficient != "auto":
        raise ValueError("a fixed coefficient (--lambda) and --cube-prior per-channel "
                         "contradict each other: the second chooses the strength per "
                         "channel")
    point_sources = normalise_point_sources(point_sources)
    if point_sources and mode == "cube":
        raise NotImplementedError(
            "point components in cube mode are fitted per channel against "
            "the MFS positions, which the streamed cube does not do yet; "
            "--no-streaming runs it in memory")
    if point_sources and not stm.nufftax_available():
        raise RuntimeError(
            "streamed point components need nufftax: their terms are read "
            "off oversampled grids that only the type-1 NUFFT makes "
            "affordable. Install nufftax, or --no-streaming")
    if inversion == "dense":
        raise ValueError("streaming has nothing to stream to on the dense path")
    reason = fitting.sparse_inversion_diagnosis()
    if reason is not None:
        raise RuntimeError(reason)
    chunk_k = int(chunk_k or stm.STREAM_CHUNK_K)

    # ---- the header: everything but the data --------------------------
    if header is None:
        header = stm.scan_header(dataset, chunk_k)
    if header.n_spw > 1:
        logger.info(
            "dataset: %d spectral windows, %d channels and %d samples in "
            "total, %.6g-%.6g GHz (centre %.6g GHz) -- streaming",
            header.n_spw, header.n_chan, header.n_samples,
            float(np.min(header.frequencies)) / 1e9,
            float(np.max(header.frequencies)) / 1e9,
            header.central_frequency / 1e9,
        )
    else:
        logger.info(
            "dataset: %d visibilities x %d channel(s), central frequency "
            "%.6g GHz -- streaming",
            header.n_vis, header.n_chan, header.central_frequency / 1e9,
        )
    _warn_wide_band(header, mode)
    cube = mode == "cube" and header.n_chan > 1
    prior_thin = int(header.n_chan) if cube and cube_prior != "mfs" else 1

    b_max = header.max_baseline_wavelengths
    b_eff = header.baseline_percentile_wavelengths(BASELINE_PERCENTILE)
    geometry = resolve_geometry(
        fov_arcsec=fov, max_baseline_wavelengths=b_max, pixel_scale=pixel_scale,
        mesh_shape=mesh_shape, oversample=oversample,
        effective_baseline_wavelengths=b_eff,
    )
    logger.info(
        "mesh %dx%d at %.4g\"/pix (Nyquist %.4g\"), image grid %dx%d",
        *geometry.mesh_shape, geometry.mesh_pixel_scale,
        geometry.nyquist_pixel_scale, *geometry.shape_native,
    )
    if b_max > 1.5 * b_eff:
        logger.info(
            "  baselines have a sparse long tail: %.0f%% of samples are within "
            "%.0f klambda but the longest is %.0f klambda",
            BASELINE_PERCENTILE, b_eff / 1e3, b_max / 1e3,
        )
    n_pix = _model_pixels(geometry, mesh_type, mesh_points)
    n_image_pixels = int(np.prod(geometry.shape_native))
    n_data_all = 2 * header.n_samples
    # judged on the data each *fit* sees: one channel's worth in cube mode
    # under `--cube-prior channel` (see `run`)
    n_data_fit = 2 * (header.n_samples // prior_thin)
    criterion = fitting.resolve_criterion(criterion, n_data=n_data_fit, n_mesh_pixels=n_pix)
    if n_pix > n_data_fit:
        logger.warning(
            "the model has more pixels (%d) than data points (%d): the "
            "reconstruction is under-constrained and its faint structure is "
            "set mainly by the source prior, not the data.", n_pix, n_data_fit,
        )

    # the same pooling decision `run` makes, on the header's noise sample
    level, message = describe_pooling(reim_asymmetry(header.noise))
    pool = level is not None
    if pool:
        logger.log(level, message + " (judged on the first channel; applied per chunk)")

    mask = fitting.make_mask(geometry, mask_shape)
    # The per-chunk transformer. A DFT over one chunk is n_image x chunk_k
    # complex -- 85 MB at 1296 pixels and 4096 visibilities -- and exact,
    # which is what makes the streamed terms bit-identical to the in-memory
    # ones; the NUFFT would compile once per chunk.
    chunk_transformer = ag.TransformerDFT
    kernel_cache_dir = Path(kernel_cache) if kernel_cache else (
        Path(out).parent if out is not None else None)
    from . import matfree

    irregular = _check_mesh_options(mesh_type, emission_mask, positive_only, point_sources)
    if emission_mask is not None:
        enforce_positive = True
    # a Delaunay mesh: the w-tilde algebra, never the matrix-free solve
    # (which needs the rectangle's grid)
    matrix_free = n_pix > matfree.MATRIX_FREE_MIN_MESH_PIXELS and not irregular
    if matrix_free:
        logger.info(
            "matrix-free path (%d mesh pixels > %d): roughly %.2f GB -- image-"
            "sized FFT buffers and a sparse factorisation, nothing n_mesh^2",
            n_pix, matfree.MATRIX_FREE_MIN_MESH_PIXELS,
            matfree.memory_gb(n_pix, n_image_pixels))
    else:
        fitting.check_memory(
            header.n_samples, n_pix, None, inversion="sparse",
            n_image_pixels=n_image_pixels,
        )
        logger.info(
            "  ...that figure counts %d visibilities as held; on the streaming "
            "path they are not, and the resident total is the model's terms plus "
            "one chunk of %d", header.n_samples, chunk_k,
        )
    if reload:
        logger.info("--reload: the visibilities are streamed again whether or "
                    "not their terms are cached")
    # --image-centre: the same phase ramp `run` applies, per chunk. A ramp
    # mixes re and im, so the recentred stream's noise is pooled (as
    # `shift_image_centre` pools it); the header carries the offset for the WCS.
    shift = _streamed_centre(
        dataset, header, image_centre, fov, dish_diameter, chunk_k,
        kernel_cache_dir, reuse_cache=not reload,
    )
    if shift is not None:
        header = header.with_centre(*shift)
        pool = True
    if cube:
        channels = header.channel_index()
        per_channel, terms = stm.channel_terms_for(
            dataset, geometry, mask, chunk_transformer, channels,
            cache_dir=kernel_cache_dir, chunk_k=chunk_k, use_jax=use_jax_kernel,
            mask_shape=mask_shape, pool_noise=pool, reuse_cache=not reload,
            centre=shift, thin=prior_thin,
        )
        if prior_thin > 1:
            logger.info(
                "cube mode: %s, on a random 1 visibility in %d (%d of %d)",
                _thin_purpose(cube_prior), prior_thin, terms.n_vis, header.n_samples,
            )
    else:
        per_channel = None
        terms = stm.sparse_terms_for(
            dataset, geometry, mask, chunk_transformer, cache_dir=kernel_cache_dir,
            chunk_k=chunk_k, use_jax=use_jax_kernel, mask_shape=mask_shape,
            pool_noise=pool, reuse_cache=not reload, centre=shift,
            # point components are read off grids this much finer than the
            # image (`streamed_points`), accumulated in the same pass
            point_oversample=POINT_OVERSAMPLE if point_sources else 0,
        )
    n_data = 2 * int(terms.n_vis)     # what the MFS / prior fit is measured on
    if terms.n_vis:
        mean_asym = terms.reim_asymmetry_sum / terms.n_vis
        if mean_asym > fitting.SPARSE_REIM_ASYMMETRY_WARN and not pool:
            logger.warning(
                "sigma_re and sigma_im differ by %.0f%% on average across the "
                "stream; the w-tilde kernel uses sigma_re alone", 100 * mean_asym,
            )
    stub = stm.stub_dataset_from_terms(terms, geometry, mask)
    imager = fitting.imager_for(stub)

    # ---- beam, envelope, prior: as `run`, from the kernel imager --------
    beam_scale = None
    envelope = None
    beam_size = None
    if (point_sources or reg in fitting.KERNEL_REGULARIZATIONS
            or reg in fitting.ENVELOPE_REGULARIZATIONS):
        b = beam_mod.fit_beam(imager.dirty_beam, geometry.pixel_scale)
        beam_size = float(np.sqrt(b.bmaj_arcsec * b.bmin_arcsec))
    if reg in fitting.KERNEL_REGULARIZATIONS:
        if reg_scale == "auto":
            beam_scale = beam_size
            logger.info("source prior correlation length set to the beam size: "
                        "%.4g arcsec", beam_scale)
        elif reg_scale != "optimise":
            beam_scale = float(reg_scale)
    if reg in fitting.ADAPTIVE_REGULARIZATIONS:
        envelope = {"floor": float(envelope_floor), "power": float(adapt_power)}
        if reg == "gibbs":
            envelope["ell_floor"] = fitting.GIBBS_ELL_FLOOR
    if reg in fitting.ENVELOPE_REGULARIZATIONS:
        auto_centre, auto_fwhm = envelope_mod.estimate_envelope(
            imager.dirty_image_of_data(), pixel_scale=geometry.pixel_scale,
            rms=imager.rms, beam_fwhm=beam_size, max_fwhm=geometry.fov_arcsec / 2.0,
        )
        fwhm = auto_fwhm if envelope_fwhm in ("auto", "optimise") else float(envelope_fwhm)
        if envelope_centre == "auto":
            centre = auto_centre
        elif envelope_centre == "centre":
            centre = (0.0, 0.0)
        else:
            centre = (float(envelope_centre[0]), float(envelope_centre[1]))
        envelope = {"fwhm": fwhm, "floor": float(envelope_floor), "centre": centre}
        logger.info(
            "Gaussian envelope prior: FWHM %.4g arcsec centred on (dy=%.3g, "
            "dx=%.3g) arcsec [dirty-image peak] (floor %.3g)",
            fwhm, centre[0], centre[1], envelope_floor,
        )
    optimise_env = bool(reg in fitting.ENVELOPE_REGULARIZATIONS and envelope_fwhm == "optimise")
    fixed_prior = _fixed_prior(reg, coefficient, reg_scale, nu, beam_scale,
                               optimise_envelope=optimise_env)
    if pb_in_model:
        envelope = _pb_prior_envelope(
            envelope, geometry, header.central_frequency,
            dish_diameter or header.meta.get("dish_diameter_m"), pb_factor,
            header.meta.get("image_centre_offset_arcsec"),
        )
        fitting.attach_primary_beam(stub, envelope["primary_beam"])

    allowed = None
    if irregular:
        allowed = _load_emission_mask(emission_mask, geometry, header.meta)
        geometry = _irregular_geometry(
            stub, geometry, mesh_type=mesh_type, mesh_points=mesh_points,
            hilbert_power=hilbert_power, hilbert_floor=hilbert_floor,
            hilbert_weighting=hilbert_weighting, allowed=allowed,
            criterion=criterion, beam_scale=beam_scale, nu=nu, chi2_target=chi2_target)
    logger.info("fitting MFS image (%d visibility samples, none held)...", terms.n_vis)
    if matrix_free:
        if point_sources:
            raise NotImplementedError(
                f"point components are not available on the matrix-free path "
                f"(a {geometry.mesh_shape[0]}x{geometry.mesh_shape[1]} mesh is "
                f"above {matfree.MATRIX_FREE_MIN_MESH_PIXELS} pixels); use a "
                "coarser --mesh or drop --point-sources")
        logger.info(
            "mesh of %d pixels > %d: matrix-free solve (w-tilde FFT, sparse "
            "SPDE Matern prior with nu = 1, conjugate gradients with Powell et "
            "al. 2021's sparse preconditioner)%s.", n_pix,
            matfree.MATRIX_FREE_MIN_MESH_PIXELS,
            ", non-negative (interior point)" if positive_only else ", unconstrained")
        if uncertainty != "none":
            logger.warning("--uncertainty %s is not available on the matrix-free "
                           "path yet; no uncertainty.fits or snr.fits", uncertainty)
            uncertainty = "none"
        mfs_fit = matfree.fit_matrix_free(
            terms, geometry, mask, stub, imager, reg_kind=reg, criterion=criterion,
            scale=beam_scale, nu=nu, envelope=envelope, chi2_target=chi2_target,
            coefficient=None if coefficient == "auto" else float(coefficient),
            positive_only=positive_only,
        )
    else:
        mfs_fit = fitting.fit_dataset(
            stub, geometry, reg_kind=reg, prior=fixed_prior,
            positive_only=positive_only, enforce_positive=enforce_positive,
            criterion=criterion, nu=nu, fixed_scale=beam_scale, envelope=envelope,
            optimise_envelope=optimise_env, chi2_target=chi2_target,
            warn_on_chi2=False,   # the delivered model is judged below, once
        )
    scan = mfs_fit.scan.as_dict() if mfs_fit.scan is not None else None
    point_solution = None
    if point_sources:
        from .pointsource import fit_point_sources
        from .streamed_points import StreamedAugmentedSystem

        def _fit_points(fit_obj, **kw):
            # the bordered system from the terms alone: no visibility is read
            system = StreamedAugmentedSystem(
                fit_obj.fit.inversion, stub, terms, imager)
            return fit_point_sources(
                fit_obj.fit.inversion, stub, geometry, system=system, **kw)

        mfs_fit, point_solution = _point_stage(
            mfs_fit, point_sources, n_data=n_data, geometry=geometry,
            imager=imager, beam_size=beam_size,
            point_significance=point_significance, max_points=max_points,
            point_retune=point_retune, coefficient=coefficient,
            criterion=criterion, chi2_target=chi2_target, reg=reg,
            envelope=envelope, positive_only=positive_only,
            fit_points=_fit_points,
            refit=lambda envelope_np: fitting.fit_dataset(
                stub, geometry, reg_kind=reg, criterion=criterion,
                positive_only=positive_only, prior=fixed_prior, nu=nu,
                fixed_scale=beam_scale, envelope=envelope_np,
                chi2_target=chi2_target, warn_on_chi2=False,
                enforce_positive=enforce_positive,
            ),
        )
    if mfs_fit.chi_squared / n_data > fitting.CHI2_UNREACHABLE_FACTOR * chi2_target:
        logger.warning("the delivered model: %s", fitting.chi2_excess_message(
            mfs_fit.chi_squared / n_data, chi2_target, fitting.chi2_floor_of(mfs_fit, n_data)))

    dish = dish_diameter or header.meta.get("dish_diameter_m")
    if pb_correction and not dish:
        logger.warning("no dish diameter known: skipping primary-beam products")
        pb_correction = False
    channel_chi2: list[float] = []
    if not cube:
        products = [_products_for(
            mfs_fit, stub, geometry, header, header.central_frequency, pb_correction,
            dish, pb_factor, oversample, uncertainty, imager=imager,
            posterior_samples=posterior_samples,
        )]
        _report_dynamic_range(products[0], n_data_all, criterion,
                              region=getattr(geometry.mesh, "region", None))
        freqs = np.atleast_1d(header.central_frequency)
    else:
        # -- the channels: `run`'s cube loop, each on its own stub ----------
        frozen = dict(mfs_fit.prior)
        # the MFS fit's own first-pass (plain Matern) prior: the channels'
        # first passes run at it -- the adaptive coefficient is the wrong
        # strength for a plain Matern prior (w <= 1 makes it the stiffer one)
        first_prior = getattr(mfs_fit, "first_pass_prior", None)
        _log_cube_prior(cube_prior, frozen, criterion, uncertainty)
        # what the MFS guard actually ran with, not what was asked for
        positive_only = bool(getattr(mfs_fit, "positive_only", positive_only))
        if reg in fitting.ADAPTIVE_REGULARIZATIONS and envelope is not None:
            _log_channel_brightness()
        channel_mesh = _channel_mesh_spec(
            cube_mesh, geometry, mesh_type, mesh_points, hilbert_power,
            hilbert_floor, allowed, beam_scale, hilbert_weighting=hilbert_weighting)
        mfs_summary = _fit_summary(mfs_fit)
        products = []
        freqs = header.frequencies
        shared = dict(
            n_chan=len(channels), geometry=geometry, mask=mask, reg=reg,
            frozen=frozen, positive_only=positive_only,
            enforce_positive=enforce_positive, criterion=criterion, nu=nu,
            envelope=envelope, chi2_target=chi2_target, meta=header.meta,
            pb_correction=pb_correction, dish=dish, pb_factor=pb_factor,
            oversample=oversample, uncertainty=uncertainty, matrix_free=matrix_free,
            posterior_samples=posterior_samples,
            channel_mesh=channel_mesh, per_channel_prior=cube_prior == "per-channel",
            first_prior=first_prior,
        )

        def task(c, key):
            return dict(shared, index=c, terms=per_channel[key],
                        frequency=float(freqs[c]))

        n_workers = parallel.resolve_workers(
            workers, len(channels),
            per_task_gb=fitting.per_fit_memory_gb(
                0, n_pix, n_image_pixels, None, "sparse"))

        def report(res):
            c, chi2_n = res["index"], res["chi2_per_datum"]
            channel_chi2.append(chi2_n)
            logger.log(
                logging.WARNING if chi2_n > 1.3 * chi2_target else logging.INFO,
                "channel %d/%d (%.6g GHz): chi2/N = %.3f%s", c + 1, len(channels),
                float(freqs[c]) / 1e9, chi2_n, _coefficient_note(res, cube_prior),
            )
            products.append(res["products"])

        if n_workers == 1:
            for c, key in enumerate(channels):
                report(_fit_streamed_channel(task(c, key)))
        else:
            with parallel.worker_pool(n_workers) as pool:
                futures = [pool.submit(_fit_streamed_channel, task(c, key))
                           for c, key in enumerate(channels)]
                for f in futures:
                    report(f.result())
        mfs_fit = mfs_summary

    parameters = _parameter_record(
        header, geometry, mode, reg, criterion, chi2_target, positive_only,
        chunk_transformer.__name__, oversample, dish, pb_factor, pb_correction,
        mfs_fit, scan, envelope=envelope, point_solution=point_solution,
        inversion="sparse",
        n_data_fitted=n_data, transformer_requested="streamed",
        prior_thin=prior_thin,
        channel_chi2_per_datum=channel_chi2 if cube else None,
    )
    if mode == "cube" and cube_prior == "per-channel":
        parameters["source_prior"]["cube_prior"] = cube_prior
        parameters["source_prior"]["channel_coefficients"] = [
            float(p.coefficient) for p in products]
    parameters["source_flux"] = _source_flux_records(products)
    parameters["uncertainty"] = _uncertainty_records(products, uncertainty)
    parameters["streaming"] = {
        "chunk_k": chunk_k, "n_visibilities_streamed": int(header.n_samples),
        "seconds_streaming": float(terms.seconds), "reload": bool(reload),
        "terms_cache": str(kernel_cache_dir) if kernel_cache_dir else None,
        "noise_pooled": bool(pool),
        "image_centre_grid_arcsec": list(shift) if shift is not None else None,
    }
    written = {}
    if write:
        written = write_products(
            products, geometry, header.meta, freqs, out, scan=scan,
            parameters=parameters,
        )
        logger.info("products written to %s", Path(out).resolve())
    return RunResult(
        geometry=geometry, products=products, written=written, scan=scan,
        uvdata=header, parameters=parameters,
    )


def _point_stage(
    mfs_fit, point_sources, *, n_data, geometry, imager, beam_size,
    point_significance, max_points, point_retune, coefficient, criterion,
    chi2_target, reg, envelope, positive_only, fit_points, refit,
):
    """Fit analytic point components to an MFS fit; return (fit, solution).

    Shared by `run` and `run_streamed`, which differ only in how a point fit
    and an adaptive refit are made: ``fit_points(fit_obj, **kwargs)`` runs
    `pointsource.fit_point_sources` against that fit's inversion (in memory
    on the dataset, streamed on a `StreamedAugmentedSystem`), and
    ``refit(envelope)`` refits the mesh with the given adaptive envelope.
    The fit comes back wrapped in `PointAugmentedFit` when points were kept.

    A mesh fit far above the target means the model cannot describe the data,
    and fitting points to that residual can produce nonsense: on the
    out-of-field test it returned an 11.5 Jy "source" in a 0.09 Jy field, at
    76 sigma. This used to be a pre-emptive skip, but that got the causality
    backwards -- an unmodelled compact source is itself one of the commonest
    reasons chi^2 is high, and refusing to fit it guarantees the fit stays
    bad. The demo is exactly that case: a 4 mJy point no 24x24 mesh can hold
    puts the fit at chi^2/N = 2.87, and the skip then withheld the one thing
    that would have fixed it.

    So fit, then judge the answer -- which is testable in a way the
    precondition is not. A real point explains the excess and has a sane
    flux; the out-of-field artefact explains little and is many times the
    field's own flux.
    """
    speculative = mfs_fit.chi_squared / n_data > 2.0 * chi2_target
    if speculative:
        logger.warning(
            "the pixelized model sits at chi^2/N = %.4g against a target of "
            "%.3g. Fitting point components anyway, since an unmodelled "
            "compact source is a common cause of exactly this -- but the "
            "result will be discarded unless it explains the excess and has "
            "a credible flux.",
            mfs_fit.chi_squared / n_data, chi2_target,
        )
    positions = point_sources if isinstance(point_sources, list) else None
    logger.info(
        "fitting analytic point sources (%s)...",
        "user positions" if positions else
        f"auto-detect above {point_significance:.1f} sigma",
    )
    # positions arrive as image (x, y); pointsource speaks sky
    from .pointsource import image_to_sky as _img2sky

    positions = [_img2sky(*q) for q in positions] if positions else positions

    def _fit_points(fit_obj):
        return fit_points(
            fit_obj,
            positions=positions, significance=point_significance,
            max_points=max_points,
            dirty_imager=imager,
            beam_fwhm=beam_size,
            # Re-tune on the criterion the search used, now that the points
            # are in the model. It used to run for `discrepancy` only, so on
            # large data (where `auto` picks `structure`) the coefficient
            # stayed where the *mesh-only* search left it -- tuned to let the
            # mesh chase the point's residual -- and the delivered fit
            # overfitted. A coefficient the user fixed is theirs, and is not
            # re-tuned.
            retune=(
                bool(point_retune) and coefficient == "auto"
                and criterion in ("discrepancy", "structure")
            ),
            retune_criterion=(
                criterion if criterion in ("discrepancy", "structure")
                else "discrepancy"
            ),
            chi2_target=chi2_target,
        )

    point_solution = _fit_points(mfs_fit)

    # An adaptive prior follows a first-pass brightness map, and that map has
    # the point smeared into it -- so the prior is loosest exactly where the
    # point sits, and the mesh underneath is free to soak up the point's
    # flux.  Measured: the 3 mJy point sitting on the bright 0.25" blob came
    # back at 30-56% of its true flux.  Once the points are known, rebuild the
    # brightness map from the *extended* model alone (which excludes them by
    # construction) and refit.
    if (
        point_solution.points
        and reg in fitting.ADAPTIVE_REGULARIZATIONS
        and envelope is not None
        and envelope.get("brightness") is None
    ):
        logger.info(
            "  refitting with the adaptive prior tracking the extended "
            "model only (the first-pass map included the point sources)"
        )
        extended_only = np.clip(
            np.asarray(point_solution.mesh_values).ravel(), 0.0, None)
        try:
            mfs_refit = refit({**envelope, "brightness": extended_only})
            refit_solution = _fit_points(mfs_refit)
        except Exception as e:
            logger.warning(
                "  adaptive refit failed (%s: %s); keeping the first "
                "solution", type(e).__name__, e,
            )
        else:
            if refit_solution.points:
                mfs_fit, point_solution = mfs_refit, refit_solution
            elif point_solution.points:
                # The refit is the better-posed of the two (its prior map does
                # not have the point smeared into it), and it kept nothing --
                # now usually because the component came back negative and
                # was dropped. Keeping the first solution's point would
                # deliver exactly the component the refit exists to correct.
                logger.warning(
                    "  the refit with the extended-only prior map kept no "
                    "point component; delivering the pixelized model alone"
                )
                point_solution = refit_solution

    if speculative and point_solution.points:
        # Judge the answer, now that there is one to judge. Two tests, both of
        # which the out-of-field artefact fails badly and a real point passes
        # easily.
        before = mfs_fit.chi_squared / n_data
        after = point_solution.chi_squared / n_data
        extended = float(
            np.sum(np.clip(np.asarray(point_solution.mesh_values), 0.0, None))
        )
        point_flux = point_solution.total_point_flux
        explained = (before - after) / max(before - chi2_target, 1e-30)
        plausible = point_flux <= POINT_FLUX_SANITY * max(extended, 1e-30)
        if explained >= POINT_EXPLAINED_FRACTION and plausible:
            logger.info(
                "  the point components explain %.0f%% of the excess "
                "chi^2 (%.3f -> %.3f) and carry %.4g Jy against the "
                "extended model's %.4g Jy: keeping them",
                100 * explained, before, after, point_flux, extended,
            )
        else:
            logger.warning(
                "discarding the fitted point component(s): they explain "
                "%.0f%% of the excess chi^2 (%.3f -> %.3f) and carry "
                "%.4g Jy against the extended model's %.4g Jy. That is "
                "the signature of fitting structure the mesh cannot "
                "describe -- emission outside --fov is the usual cause -- "
                "rather than of a real source. Fix the fit first (usually "
                "--fov).",
                100 * explained, before, after, point_flux, extended,
            )
            point_solution = None

    if point_solution is not None and point_solution.points:
        from .pointsource import PointAugmentedFit

        if positive_only:
            # The bordered system eliminates the mesh block with a Cholesky
            # solve -- `cho_solve`, unconstrained -- so the mesh values that
            # come back with point components present are not non-negative,
            # whatever was asked for. Measured on the demo: 0 negative mesh
            # pixels without points, 78 with them (0.59% of the flux) even
            # under --enforce-positive. Say so rather than silently returning
            # a model that does not satisfy the constraint the user set.
            logger.warning(
                "positivity does not extend to the mesh once point "
                "components are fitted: the bordered system is solved by "
                "Cholesky elimination, which is unconstrained, so the "
                "delivered mesh may contain small negative values. The "
                "point amplitudes themselves are unaffected."
            )
        mfs_fit = PointAugmentedFit(mfs_fit, point_solution)
        logger.info(
            "  %d point source(s), total %.4g Jy; chi2/N now %.3f",
            len(point_solution.points), point_solution.total_point_flux,
            point_solution.chi_squared / n_data,
        )
    else:
        logger.info("  no point source passed the significance cut")
    return mfs_fit, point_solution


def _fixed_prior(
    reg, coefficient, reg_scale, nu, beam_scale=None, optimise_envelope=False,
) -> dict | None:
    """Assemble a fully specified prior, or None if anything must be fitted.

    "Anything" includes the envelope width: with ``--envelope-fwhm optimise``
    the prior is not fully specified however the coefficient was given, and
    returning a dict here made `fit_dataset` skip the search entirely.
    """
    kernel = reg in fitting.KERNEL_REGULARIZATIONS
    if coefficient == "auto" or optimise_envelope:
        return None
    prior = {"coefficient": float(coefficient)}
    if kernel:
        if reg_scale == "optimise":
            return None
        prior["scale"] = float(beam_scale if reg_scale == "auto" else reg_scale)
        prior["nu"] = float(nu)
    return prior


@dataclass
class _FitSummary:
    """The handful of scalars `_parameter_record` needs from a fit.

    Cube mode replaces the MFS `SingleFit` with one of these before the
    channel loop starts: the real object holds an `ag.FitInterferometer`, and
    so the transformed mapping matrix over *every* channel's visibilities --
    the largest allocation in the run, and useless from here on.
    """

    prior: dict
    chi_squared: float
    log_evidence: float
    positive_only: bool
    scan: object = None


def _fit_summary(fit) -> _FitSummary:
    return _FitSummary(
        prior=dict(fit.prior),
        chi_squared=float(fit.chi_squared),
        log_evidence=float(fit.log_evidence),
        positive_only=bool(getattr(fit, "positive_only", True)),
    )


def _parameter_record(
    uvd, geometry, mode, reg, criterion, chi2_target, positive_only,
    transformer, oversample, dish, pb_factor, pb_correction, fit, scan,
    envelope=None, point_solution=None, prior_thin=1, inversion="dense",
    n_data_fitted=None, channel_chi2_per_datum=None, transformer_requested=None,
) -> dict:
    """Every parameter that defined this run, for the record and for reuse."""
    return {
        "pyuvimage_version": __import__("pyuvimage").__version__,
        "data": {
            "n_visibilities": int(uvd.n_vis),
            "n_channels": int(uvd.n_chan),
            "n_spw": int(uvd.n_spw),
            "n_samples": int(uvd.n_samples),
            "fractional_bandwidth": float(uvd.fractional_bandwidth),
            "central_frequency_hz": float(uvd.central_frequency),
            "max_baseline_wavelengths": float(uvd.max_baseline_wavelengths),
            "noise_estimate": uvd.meta.get("noise_estimate", "from file"),
            "median_sigma_jy": float(np.median(np.asarray(uvd.noise).real)),
            "stokes": uvd.meta.get("stokes", "I"),
        },
        "geometry": {
            "mode": mode,
            "fov_arcsec": geometry.fov_arcsec,
            "mesh_shape": list(geometry.mesh_shape),
            "mesh_pixel_scale_arcsec": geometry.mesh_pixel_scale,
            "image_shape": list(geometry.shape_native),
            "image_pixel_scale_arcsec": geometry.pixel_scale,
            "nyquist_pixel_scale_arcsec": geometry.nyquist_pixel_scale,
            "oversample": int(oversample),
            "mask_radius_arcsec": geometry.mask_radius,
        },
        "source_prior": {
            "regularization": reg,
            **({k: v for k, v in {
                "envelope_fwhm_arcsec": envelope.get("fwhm"),
                "envelope_centre_arcsec": (
                    list(envelope["centre"]) if "centre" in envelope else None
                ),
                "envelope_floor": envelope.get("floor"),
                "adaptive_power": envelope.get("power"),
            }.items() if v is not None} if envelope else {}),
            **{k: float(v) for k, v in fit.prior.items()},
            "optimised": scan is not None,
            "criterion": criterion if scan is not None else "fixed",
            "chi2_target": float(chi2_target),
            "n_evaluations": (scan or {}).get("n_evaluations", 0),
            **({"prior_fitted_on_one_visibility_in": int(prior_thin)}
               if prior_thin > 1 else {}),
        },
        "solver": {
            # what actually ran, not what was asked for -- the guard can
            # disable positivity mid-fit
            "positive_only": bool(
                getattr(fit, "positive_only", positive_only)
                if fit is not None else positive_only
            ),
            "transformer": transformer,
            **({"transformer_requested": transformer_requested}
               if transformer_requested not in (None, transformer) else {}),
            "inversion": inversion,
            "jax": fitting.jax_available(),
        },
        "primary_beam": {
            "applied": bool(pb_correction),
            "dish_diameter_m": float(dish) if dish else None,
            "pb_factor": float(pb_factor),
            # the source prior on the true sky (`--pb-in-model`)
            "in_model": bool(envelope and envelope.get("primary_beam") is not None),
        },
        "point_sources": (
            point_solution.as_dict() if point_solution is not None
            else {"enabled": False}
        ),
        "fit_quality": {
            "chi_squared": fit.chi_squared,
            "n_data": int(n_data_fitted if n_data_fitted is not None
                          else 2 * uvd.n_samples),
            "log_evidence": fit.log_evidence,
            **({"channel_chi2_per_datum": channel_chi2_per_datum}
               if channel_chi2_per_datum is not None else {}),
        },
    }




# How much wider than the reconstruction to look when hunting for the source.
# The primary beam is the real limit, but a first look does not need to be
# fine: this is a peak-finder, not a product.
AUTO_CENTRE_FIELD_FACTOR = 4.0
AUTO_CENTRE_PIXELS = 96


def _explicit_centre(image_centre):
    """Parse `image_centre` short of "auto": None for the phase centre, "auto"
    for the string, else the grid (y, x) offset in arcsec.

    An explicit centre is given as image ``(x, y)`` in arcsec from the phase
    centre -- +x right and +y up, as read off `summary.png`, the same
    convention as the point positions. Two conversions follow: to sky
    (``dRA = -x``) and then to the internal grid. All three pairs differ, so
    they go through `pointsource.image_to_sky` and `sky_to_grid` rather than
    being written out by hand.
    """
    from .pointsource import image_to_sky, sky_to_grid

    if image_centre is None or (
        isinstance(image_centre, str) and image_centre == "centre"
    ):
        return None
    # "0,0" is the phase centre, so it must be exactly as much of a no-op as
    # "centre" is. Not merely cosmetic: `shift_image_centre` pools sigma_re
    # and sigma_im in quadrature, which is right when the phase ramp really
    # does mix them and wrong when there is no ramp. Letting a zero offset
    # through would quietly change the noise map on every default run -- and
    # with it chi^2, and which path `--inversion auto` takes, since it
    # declines sparse above 5% re/im asymmetry.
    if not isinstance(image_centre, str) and (
        float(image_centre[0]) == 0.0 and float(image_centre[1]) == 0.0
    ):
        return None
    if isinstance(image_centre, str):
        if image_centre == "auto":
            return "auto"
        # `run()` may be called directly with the same spelling the CLI takes,
        # and its own default is now the string "0,0", so a numeric pair has
        # to parse here as well as in `cli._parse_centre`.
        try:
            x, y = (float(v) for v in image_centre.split(","))
        except (ValueError, AttributeError):
            raise ValueError(
                f"image_centre {image_centre!r} is not understood: give an "
                "(x, y) offset in arcsec such as '0,0' (the phase centre, "
                "the default) or '-2.0,1.5', or 'auto', or the synonym "
                "'centre'"
            ) from None
        if x == 0.0 and y == 0.0:
            return None
        image_centre = (x, y)
    # given as image (x, y); the grid and everything below is sky
    return sky_to_grid(*image_to_sky(float(image_centre[0]), float(image_centre[1])))


def _wide_field_extent(fov: float, dish, central_frequency: float) -> float:
    """How wide a field `--image-centre auto` looks at: a few times the
    reconstruction, but never beyond the primary beam."""
    wide = fov * AUTO_CENTRE_FIELD_FACTOR
    if dish:
        wide = min(wide, primary_beam.pb_fwhm_arcsec(central_frequency, dish))
    return max(wide, fov)


def _centre_from_wide_field(img: np.ndarray, rms: float, wide: float):
    """The grid (y, x) of the brightest peak of a wide-field dirty image, or
    None when it is already at the phase centre to within half a pixel."""
    from .pointsource import grid_to_sky

    centre = envelope_mod.peak_offset_arcsec(img, wide / AUTO_CENTRE_PIXELS)
    peak = float(np.nanmax(img))
    d_ra, d_dec = grid_to_sky(*centre)
    logger.info(
        "  brightest peak %.3g Jy/beam (%.0f sigma) at x %+.3f\", "
        "y %+.3f\" (dRA %+.3f\", dDec %+.3f\")",
        peak, peak / rms if rms > 0 else np.nan,
        -d_ra, d_dec, d_ra, d_dec,
    )
    if max(abs(centre[0]), abs(centre[1])) < 0.5 * (wide / AUTO_CENTRE_PIXELS):
        logger.info("  already at the phase centre; not recentring")
        return None
    return centre


def _announce_centre(centre) -> None:
    from .pointsource import grid_to_sky

    d_ra, d_dec = grid_to_sky(*centre)
    # both conventions, every time: the CLI takes image x,y and everything
    # written speaks dRA/dDec, so printing one alone invites a sign error
    logger.info(
        "recentring the reconstruction on x %+.3f\", y %+.3f\" "
        "(dRA %+.3f\", dDec %+.3f\") from the phase centre; the output WCS "
        "follows.", -d_ra, d_dec, d_ra, d_dec,
    )


def _pb_prior_envelope(envelope, geometry, frequency, dish, pb_factor, offset):
    """``envelope`` plus the primary beam (``"primary_beam"``) for
    `--pb-in-model`: what `fitting.attach_primary_beam` needs to put autoarray's
    Gaussian PB (`aa.primary_beam_gaussian_from`) on the dataset, so the mesh
    is the true sky.

    One PB, at the central frequency, for every fit of the run: a cube's
    channels share the MFS prior, and across a 2 GHz band at 230 GHz the PB
    width moves by < 1%.
    """
    if not dish:
        raise ValueError(
            "pb_in_model needs the dish diameter: none was stored at import; "
            "pass dish_diameter=..."
        )
    fwhm = primary_beam.pb_fwhm_arcsec(float(frequency), float(dish), pb_factor)
    # the phase centre in image coordinates: (-y0, -x0) after a recentre
    y0, x0 = (float(v) for v in (offset or (0.0, 0.0)))
    centre = (-y0, -x0)
    half = 0.5 * geometry.fov_arcsec
    corners = np.array([[sy * half, sx * half] for sy in (-1, 1) for sx in (-1, 1)])
    r2 = np.sum((corners - np.array(centre)) ** 2, axis=1)
    edge = float(np.exp(-4.0 * np.log(2.0) * r2.max() / fwhm ** 2))
    logger.info(
        "primary beam in the model: the data see P x (true sky), so the mesh is "
        "the true sky (PB FWHM %.3g arcsec; %.2g at the field's farthest corner)",
        fwhm, edge,
    )
    return {**(envelope or {}), "primary_beam": {
        "fwhm": fwhm, "centre": centre, "frequency_hz": float(frequency),
        "dish_diameter_m": float(dish), "pb_factor": float(pb_factor)}}


def _recentre(uvd, image_centre, fov: float, dish_diameter, transformer="auto"):
    """Apply --image-centre to an in-memory dataset, resolving "auto" from a
    wide-field dirty image."""
    from . import beam as beam_mod
    from .uvdata import shift_image_centre

    centre = _explicit_centre(image_centre)
    if centre is None:
        return uvd
    if isinstance(centre, str):
        dish = dish_diameter or uvd.meta.get("dish_diameter_m")
        wide = _wide_field_extent(fov, dish, uvd.central_frequency)
        uv, d, n = uvd.flattened()
        logger.info(
            "looking for the source in a %.3g\" dirty image before choosing "
            "the reconstruction centre...", wide,
        )
        img, rms = beam_mod.wide_field_image(
            uv, d, n, wide, n_pixels=AUTO_CENTRE_PIXELS,
            transformer=transformer,
        )
        centre = _centre_from_wide_field(img, rms, wide)
        if centre is None:
            return uvd
    _announce_centre(centre)
    return shift_image_centre(uvd, centre)


def _streamed_centre(source, header, image_centre, fov: float, dish_diameter,
                     chunk_k: int, cache_dir, reuse_cache: bool):
    """`_recentre`'s decision for a stream: the grid (y, x) to recentre on, or
    None. "auto" images the whole stream once (`streaming.wide_field_image_for`,
    cached); the shift itself is applied chunk by chunk when the terms are
    accumulated (`streaming.recentred`)."""
    from . import streaming as stm

    centre = _explicit_centre(image_centre)
    if centre is None:
        return None
    if isinstance(centre, str):
        dish = dish_diameter or header.meta.get("dish_diameter_m")
        wide = _wide_field_extent(fov, dish, header.central_frequency)
        logger.info(
            "looking for the source in a %.3g\" dirty image before choosing "
            "the reconstruction centre...", wide,
        )
        img, rms = stm.wide_field_image_for(
            source, wide, AUTO_CENTRE_PIXELS, chunk_k=chunk_k,
            cache_dir=cache_dir, reuse_cache=reuse_cache,
        )
        centre = _centre_from_wide_field(img, rms, wide)
        if centre is None:
            return None
    _announce_centre(centre)
    return (float(centre[0]), float(centre[1]))


def _warn_wide_band(uvd, mode: str) -> None:
    """MFS fits one frequency-independent image; say so when that starts to bite.

    Combining spectral windows widens the fractional bandwidth, and a source
    with a spectral index is then not the same source at both ends of the band.
    pyuvimage has no Taylor-term expansion (CLEAN's `mtmfs`), so the honest
    thing is to quantify the assumption rather than hide it: at fractional
    bandwidth B a spectral index alpha changes the flux across the band by
    roughly |alpha| * B.
    """
    if mode != "mfs":
        return
    b = uvd.fractional_bandwidth
    if b < 0.2:
        return
    logger.warning(
        "combined fractional bandwidth is %.0f%% (%.4g-%.4g GHz). MFS fits a "
        "single frequency-independent image, so a source with spectral index "
        "alpha is mis-modelled by roughly |alpha| x %.0f%% across the band "
        "(~%.0f%% for alpha = -0.7). The fit will still reach its chi^2 "
        "target by absorbing that into the image; treat the result as a "
        "band-averaged sky, and split the spws if you need spectral "
        "information.",
        100 * b, float(np.min(uvd.frequencies)) / 1e9,
        float(np.max(uvd.frequencies)) / 1e9, 100 * b, 70 * b,
    )


# The residual-structure ratio is two-sided, and both sides are failures.
#
# 1.0 is white. **Above** STRUCTURE_RATIO_WARN the leftover is coherent -- real
# emission the fit discarded (PJ0116 with an inflated noise map: 4.3).
# **Below** STRUCTURE_RATIO_OVERFIT the residual is quieter than the noise it
# is supposed to contain, which means the model has absorbed noise: the fit is
# overfitting even though chi^2 looks respectable. On PJ0116 a good fit read
# 0.94 and an overfit one 0.73, while chi^2/N moved only 1.007 -> 1.036.
#
# Both bounds leave room for the scatter that comes with a finite number of
# independent beams in the field.
STRUCTURE_RATIO_WARN = 1.5
STRUCTURE_RATIO_OVERFIT = 0.85
# Between "clean" and "warn" there is a band where the fit is usable but the
# residual map is visibly not white, and on a large dataset that is nearly
# always chi^2 failing to discriminate rather than anything wrong with the
# data. Ruby at 200 GHz is the case in point: across the whole useful range of
# the coefficient the structure ratio runs 0.95 -> 3.5 while chi^2/N moves
# 1.022 -> 1.028 -- two sigma of chi^2 covering the entire decision. The
# discrepancy criterion lands at ratio 1.43 there and `structure` at 1.00.
STRUCTURE_RATIO_SUGGEST = 1.25


#: the source region for `_source_flux`: where the model convolved with the
#: restoring beam exceeds this many times the image rms
SOURCE_REGION_SIGMA = 3.0


def _source_flux(sf, model_image, beam, rms, pixel_scale, mode: str = "statistical",
                 posterior: dict | None = None) -> dict | None:
    """The model's flux in the source region, with its significance.

    Per-pixel S/N (`snr.fits`) reads low on any model sampled finer than the
    beam: neighbouring pixels are strongly anticorrelated, so each one is
    poorly determined while their sum is not. On REBELS-25 the peak pixel was
    at 4 sigma statistical while the source within 0.5" was at 14.5 sigma.
    This reports the sum, with its proper error from the full posterior
    covariance (`SingleFit.aperture_uncertainty`); in the Bayesian mode, also
    the marginal posterior mean's own sum and error (`aperture_bayesian`).

    The region is where the model convolved with the restoring beam exceeds
    `SOURCE_REGION_SIGMA` x rms, keeping only the connected piece around the
    brightest pixel. It is computed from the model, not from the restored
    image, so residual noise does not add islands. Point-augmented fits are
    skipped: their mesh covariance is not the delivered model's.

    With posterior draws (`posterior`, `--posterior-samples`) the region is
    redrawn on every draw: thresholding the estimate itself keeps its
    positive noise excursions, so a fixed region biases the flux up and its
    error leaves out the region's own uncertainty. The draws' flux and its
    scatter are recorded as ``flux_draws_jy`` and ``flux_error_draws_jy``.
    """
    from scipy import ndimage

    if hasattr(sf, "solution") or not hasattr(sf, "aperture_uncertainty"):
        return None
    try:
        smooth = beam_mod.restore(model_image, np.zeros_like(model_image),
                                  beam, pixel_scale)
        above = smooth > SOURCE_REGION_SIGMA * rms
        if not above.any():
            return None
        labels, _ = ndimage.label(above)
        peak = np.unravel_index(np.nanargmax(np.where(above, smooth, -np.inf)),
                                smooth.shape)
        region = labels == labels[peak]
        flux = float(np.sum(model_image[region]))
        stat = float(sf.aperture_uncertainty(region))
        bayes = sf.aperture_bayesian(region) if mode == "bayesian" else None
    except Exception as e:                         # never let this kill a fit
        logger.debug("source flux failed: %s", e)
        return None
    record = {
        "region": f"model (x) restoring beam > {SOURCE_REGION_SIGMA:g} rms, "
                  "connected to the peak",
        "n_pixels": int(region.sum()),
        "area_arcsec2": float(region.sum() * pixel_scale ** 2),
        "flux_jy": flux,
        "flux_error_stat_jy": stat,
        "snr_stat": flux / stat if stat > 0 else None,
        "snr": flux / stat if stat > 0 else None,
        "uncertainty": mode,
    }
    if bayes is not None:
        # the marginal posterior's own flux and error: the errors belong to
        # the posterior mean (model_bayesian.fits), not to model.fits
        record["flux_bayesian_jy"] = bayes[0]
        record["flux_error_bayesian_jy"] = bayes[1]
        record["snr"] = bayes[0] / bayes[1] if bayes[1] > 0 else None
    if posterior:
        try:
            draws = _flux_over_draws(sf, model_image, posterior, beam, rms, pixel_scale)
        except Exception as e:                     # pragma: no cover - diagnostic
            logger.debug("flux over draws failed: %s", e)
            draws = None
        if draws is not None:
            lo, mid, hi = np.percentile(draws, [16, 50, 84])
            record["flux_draws_jy"] = float(mid)
            record["flux_error_draws_jy"] = float(0.5 * (hi - lo))
            record["n_draws"] = int(len(draws))
    logger.info(
        "source flux %.4g Jy in %.3g arcsec^2 (%s): +- %.2g statistical = "
        "%.1f sigma. Per-pixel S/N (snr.fits) is far lower on a model "
        "sampled finer than the beam -- neighbouring pixels are "
        "anticorrelated -- so quote fluxes from regions, not pixels.",
        flux, record["area_arcsec2"], record["region"], stat,
        record["snr_stat"] or float("nan"),
    )
    return record


def _flux_over_draws(sf, model_image, posterior, beam, rms, pixel_scale) -> np.ndarray:
    """The source flux of every posterior draw, each in its own region
    (model (x) beam > SOURCE_REGION_SIGMA x rms, connected to the peak)."""
    from scipy import ndimage

    delta, mapping, unmasked = posterior["delta"], posterior["mapping"], posterior["unmasked"]
    shape = model_image.shape
    base = np.asarray(model_image, float)
    flux = np.empty(delta.shape[0])
    for k in range(delta.shape[0]):
        img = np.zeros(shape[0] * shape[1])
        img[unmasked] = mapping @ delta[k].astype(float)
        draw = base + img.reshape(shape)
        smooth = beam_mod.restore(draw, np.zeros_like(draw), beam, pixel_scale)
        above = smooth > SOURCE_REGION_SIGMA * rms
        if not above.any():
            flux[k] = 0.0
            continue
        labels, _ = ndimage.label(above)
        peak = np.unravel_index(np.nanargmax(np.where(above, smooth, -np.inf)), shape)
        flux[k] = float(draw[labels == labels[peak]].sum())
    return flux


def _uncertainty_records(products, mode):
    """`fit_parameters.json`'s ``uncertainty``: the mode and what it measured."""
    recs = []
    for p in products:
        t = dict(p.uncertainty_terms or {})
        recs.append({k: v for k, v in t.items() if not isinstance(v, np.ndarray)})
    return {"mode": mode, "terms": recs[0] if len(recs) == 1 else recs}


def _source_flux_records(products):
    """`fit_parameters.json`'s ``source_flux``: one record, or one per plane."""
    records = [getattr(p, "source_flux", None) for p in products]
    return records[0] if len(records) == 1 else records


def _report_dynamic_range(
    p, n_data: int | None = None, criterion: str | None = None, region=None
) -> None:
    """Put the residual in proportion to how bright the source is.

    A residual quoted in sigma is meaningless on its own: the same 1% error on
    a 1000-sigma peak reads as 10 sigma and on a 50-sigma peak as 0.5 sigma.
    Regularised fits leave a residual roughly proportional to the source
    brightness, so on a bright, compact, high-dynamic-range source a
    double-digit sigma residual is normal and is not evidence of a bad fit.

    The *structure ratio* is the part that catches real trouble. If the
    residual visibilities were white with variance chi^2/N, the residual dirty
    image would have rms sqrt(chi^2/N) in sigma units, because incoherent
    residuals average down as 1/sqrt(N) in the image plane. A *coherent*
    residual -- sky the model failed to reproduce -- adds in phase instead and
    lands sqrt(N) higher. The ratio of measured to expected rms therefore says
    whether what is left over is noise or signal, which chi^2 alone cannot:
    chi^2 constrains the residual's total power, not its structure.

    On PJ0116 at 245 GHz this was the only diagnostic that caught a noise map
    inflated 1.4x by a bug in the export. chi^2/N read 1.0076 -- a perfect fit
    -- while the whole Einstein ring sat in the residual map at 26.8 sigma and
    the ratio read 4.3. With the noise corrected: chi^2/N 1.0073, residual
    3.7 sigma, ratio 0.93.
    """
    import numpy as np

    peak = float(np.nanmax(p.reconvolved))
    resid = float(np.nanmax(np.abs(p.residual_sigma)))
    if not (np.isfinite(peak) and np.isfinite(resid)) or p.rms <= 0:
        return
    dr = peak / p.rms
    logger.info(
        "peak brightness %.3g Jy/beam = %.0f sigma; largest residual %.1f "
        "sigma = %.2f%% of the peak (dynamic range %.0f:1)",
        peak, dr, resid, 100.0 * resid / max(dr, 1e-30), dr / max(resid, 1e-30),
    )

    if not n_data:
        return
    chi2_per_datum = float(p.chi_squared) / n_data
    expected = np.sqrt(chi2_per_datum)
    resid_sigma = np.asarray(p.residual_sigma, dtype=float)
    measured = float(np.nanstd(resid_sigma))
    if not (np.isfinite(expected) and expected > 0 and np.isfinite(measured)):
        return
    if region is not None and np.shape(region) == resid_sigma.shape:
        # a masked fit is judged where it can act; the rest is reported
        outside = float(np.nanstd(resid_sigma[~np.asarray(region, bool)]))
        measured = float(np.nanstd(resid_sigma[np.asarray(region, bool)]))
        logger.info(
            "residual map outside the mask (+1 beam): rms %.2f sigma -- what "
            "the mask leaves unmodelled", outside)
    ratio = measured / expected
    logger.info(
        "residual map rms %.2f sigma%s against %.2f expected for white noise "
        "at chi2/N = %.3f: structure ratio %.2f",
        measured, " inside the mask (+1 beam)" if region is not None else "",
        expected, chi2_per_datum, ratio,
    )
    if ratio > STRUCTURE_RATIO_WARN:
        logger.warning(
            "the residual map is %.1fx more structured than noise of the same "
            "total power (structure ratio %.2f). chi^2 only constrains the "
            "residual's total power, so a fit can pass it while leaving real "
            "emission unmodelled -- look at residual.fits before trusting "
            "anything. The usual cause is a noise map that overestimates the "
            "noise, which stops the fit early; also check --fov and whether "
            "the source has structure finer than the model pixel scale.",
            ratio, ratio,
        )
    elif ratio > STRUCTURE_RATIO_SUGGEST and criterion == "discrepancy":
        logger.info(
            "the residual map is somewhat more structured than noise "
            "(structure ratio %.2f, against 1 for white). Not alarming on its "
            "own, but on a dataset this size chi^2 is usually the reason: it "
            "constrains the residual's total power only, and its whole useful "
            "range in the coefficient can be a couple of sigma wide. "
            "--criterion structure selects on the residual map instead and "
            "will land on a weaker prior; it is worth comparing.",
            ratio,
        )
    elif ratio < STRUCTURE_RATIO_OVERFIT:
        logger.warning(
            "the residual map is quieter than the noise it should contain "
            "(structure ratio %.2f, %.0f%% of white): the model has absorbed "
            "noise, so its faint structure is not all real -- expect a "
            "speckled or fragmented model image. chi^2 cannot see this, "
            "because a model that fits the noise still lands near "
            "chi^2/N = 1. The usual cause is a noise map that "
            "*under*estimates the noise; a stronger prior (--coefficient, "
            "--criterion structure, or --criterion evidence) is the other "
            "lever.",
            ratio, 100.0 * ratio,
        )



CUBE_MESH_MODES = ("auto", "shared", "channel")
#: `--cube-prior`: mfs and channel share one prior across the channels (fitted
#: on every visibility, or on one channel's worth); per-channel lets each
#: channel choose its own strength
CUBE_PRIOR_MODES = ("mfs", "channel", "per-channel")


def _channel_mesh_spec(cube_mesh, geometry, mesh_type, mesh_points, hilbert_power,
                       hilbert_floor, allowed, beam_scale, hilbert_weighting="snr"):
    """What a cube channel needs to build its own mesh, or None to share the
    MFS fit's.

    ``auto`` gives Hilbert meshes per channel -- their point density follows
    the brightness, and in a line cube the emission moves from channel to
    channel -- and shares everything else (a rectangle, or a masked lattice,
    does not depend on the brightness).
    """
    if cube_mesh not in CUBE_MESH_MODES:
        raise ValueError(f"cube_mesh must be one of {CUBE_MESH_MODES}, not {cube_mesh!r}")
    if geometry.mesh is None:
        return None
    per_channel = (cube_mesh == "channel"
                   or (cube_mesh == "auto" and mesh_type == "hilbert"))
    if not per_channel or mesh_type != "hilbert":
        logger.info(
            "cube mode: every channel is fitted on the MFS fit's %s -- the "
            "mesh, like the prior, is built once from the MFS data and shared%s",
            geometry.mesh.describe(),
            ", so its point density follows the MFS brightness"
            if mesh_type == "hilbert" else "")
        return None
    import dataclasses

    logger.info(
        "cube mode: each channel gets its own Hilbert mesh (%d points), drawn "
        "from a quick first pass on that channel's data, so the points follow "
        "where that channel is bright; the prior's strength stays the MFS "
        "fit's", geometry.mesh.n_free)
    return {
        "base_geometry": dataclasses.replace(geometry, mesh=None),
        "mesh_type": mesh_type, "mesh_points": geometry.mesh.n_free,
        "hilbert_power": hilbert_power, "hilbert_floor": hilbert_floor,
        "hilbert_weighting": hilbert_weighting, "allowed": allowed, "beam_scale": beam_scale,
    }


def _channel_geometry(task, dataset, geometry, envelope):
    """The geometry one cube channel is fitted on: the shared one, or --
    under a per-channel mesh -- its own Hilbert mesh. (An adaptive prior's
    brightness map is the channel's own: `_log_channel_brightness`.)"""
    spec = task.get("channel_mesh")
    if not spec:
        return geometry, envelope
    g = _irregular_geometry(
        dataset, spec["base_geometry"], mesh_type=spec["mesh_type"],
        mesh_points=spec["mesh_points"], hilbert_power=spec["hilbert_power"],
        hilbert_floor=spec["hilbert_floor"], allowed=spec["allowed"],
        hilbert_weighting=spec.get("hilbert_weighting", "snr"),
        criterion=task["criterion"], beam_scale=spec["beam_scale"], nu=task["nu"],
        chi2_target=task["chi2_target"])
    return g, envelope


def _thin_purpose(cube_prior: str) -> str:
    if cube_prior == "per-channel":
        return ("fitting the MFS prior that gives every channel its "
                "correlation length and first-pass map (--cube-prior "
                "per-channel: each channel then chooses its own strength)")
    return ("fitting one prior for all channels at single-channel strength "
            "(--cube-prior channel)")


def _log_cube_prior(cube_prior: str, frozen: dict, criterion: str,
                    uncertainty: str = "none") -> None:
    if uncertainty == "statistical" and cube_prior != "per-channel":
        logger.warning(
            "cube mode with --uncertainty statistical: each channel's error is "
            "the posterior width at the strength the MFS fit chose, which on a "
            "line cube can be several times too strong for one channel (NGC "
            "4274: ~5x) -- those errors are then optimistic. --uncertainty "
            "bayesian re-centres the posterior on each channel's own evidence.")
    if cube_prior == "per-channel":
        shared = {k: v for k, v in frozen.items() if k != "coefficient"}
        logger.info(
            "cube mode: each channel chooses its own prior strength (%s)%s",
            criterion,
            "; from the MFS fit: " + ", ".join(f"{k}={v:.4g}" for k, v in shared.items())
            if shared else "")
    else:
        logger.info("cube mode: source prior frozen from the MFS fit (%s)",
                    ", ".join(f"{k}={v:.4g}" for k, v in frozen.items()))


def _channel_prior(task: dict) -> dict:
    """`fit_dataset` keywords for a channel's prior: the frozen one, or --
    `--cube-prior per-channel` -- its strength searched with the MFS fit's
    correlation length held."""
    frozen = task["frozen"]
    if task.get("per_channel_prior"):
        return {"prior": None, "fixed_scale": frozen.get("scale")}
    return {"prior": frozen}


def _coefficient_note(res: dict, cube_prior: str) -> str:
    if cube_prior != "per-channel" or res.get("coefficient") is None:
        return ""
    return f", prior coefficient {res['coefficient']:.3g}"


def _log_channel_brightness():
    """Cube channels and the adaptive prior's brightness map.

    The map used to be frozen from the MFS fit, like the coefficient. For a
    line cube that is wrong: the MFS model is the emission summed over
    velocity, normalised to its brightest knot, and with w = b^2 nearly all
    of one channel's emission sits at the 1% floor of that map -- a prior
    ~10^3 times stiffer there than the MFS fit was tuned for. On NGC 4274
    CO(2-1) that left 20-45 sigma residuals in every line channel; the
    channel's own map took one channel from 31 to 8 sigma at the same
    coefficient (docs/adaptive-mesh.md). So each channel now gets a first
    pass of its own, at the frozen prior: one extra solve, no search.
    """
    logger.info(
        "cube mode: each channel's adaptive brightness map comes from its "
        "own first pass at the frozen prior (one extra solve per channel, "
        "no search): an MFS map would pin line emission that moves between "
        "channels to the prior's floor")


def _fit_cube_channel(task: dict) -> dict:
    """Fit one cube channel at the frozen prior and build its products.

    Module-level, and given everything it needs in ``task`` (a dict of plain
    data), so that it can run in a worker process as well as in this one
    (`--workers`, `parallel.worker_pool`). Returns the channel's
    `ProductSet` and the numbers the caller logs.
    """
    from types import SimpleNamespace

    c = task["index"]
    parallel.set_task_label(f"channel {c + 1}/{task['n_chan']}")
    geometry = task["geometry"]
    uv_c, d_c, n_c = task["uv"], task["data"], task["noise"]
    ds_c = fitting.make_dataset(
        uv_c, d_c, n_c, geometry, task["transformer_cls"],
        mask_shape=task["mask_shape"],
    )
    if task["inversion"] == "sparse":
        # This channel's own kernel. `sparse_kernel_key` hashes the uv
        # coordinates and the noise, so the channels key apart on their own
        # and the cache needs no channel index.
        ds_c = fitting.with_sparse_operator(
            ds_c, uv_c, n_c, geometry, cache_dir=task["kernel_cache_dir"],
            reuse_cache=not task["reload"],
        )
    geometry, envelope = _channel_geometry(task, ds_c, geometry, task["envelope"])
    sf = fitting.fit_dataset(
        ds_c, geometry, reg_kind=task["reg"], **_channel_prior(task),
        positive_only=task["positive_only"],
        enforce_positive=task["enforce_positive"],
        criterion=task["criterion"], nu=task["nu"],
        envelope=envelope, first_pass_prior=task.get("first_prior") or task["frozen"],
        chi2_target=task["chi2_target"],
        # one summary line per channel from the caller; the per-fit warning
        # against a target the channels never chose was noise
        warn_on_chi2=False,
    )
    point_flux = None
    if task["cube_points"]:
        from .pointsource import PointAugmentedFit, fit_point_sources

        sol_c = fit_point_sources(
            sf.fit.inversion, ds_c, geometry, positions=task["cube_points"],
            refine=False, retune=False, beam_fwhm=task["beam_size"],
            chi2_target=task["chi2_target"], check_positions=False,
        )
        if sol_c.points:
            sf = PointAugmentedFit(sf, sol_c)
        point_flux = float(sum(p.flux for p in getattr(sf, "points", None) or []))
    chi2_n = float(sf.chi_squared) / (2 * len(d_c))
    products = _products_for(
        sf, ds_c, geometry, SimpleNamespace(meta=task["meta"]), task["frequency"],
        task["pb_correction"], task["dish"], task["pb_factor"],
        task["oversample"], task["uncertainty"],
        posterior_samples=task.get("posterior_samples", 0),
    )
    return {"index": c, "products": products, "chi2_per_datum": chi2_n,
            "point_flux": point_flux, "coefficient": float(products.coefficient)}


def _fit_streamed_channel(task: dict) -> dict:
    """`_fit_cube_channel` for the streamed path: one channel's fit from its
    accumulated terms (`streaming.SparseTerms`), no visibilities held."""
    from types import SimpleNamespace

    from . import streaming as stm

    c = task["index"]
    parallel.set_task_label(f"channel {c + 1}/{task['n_chan']}")
    geometry, terms_c = task["geometry"], task["terms"]
    stub_c = stm.stub_dataset_from_terms(terms_c, geometry, task["mask"])
    imager_c = fitting.imager_for(stub_c)
    if task.get("matrix_free"):
        from . import matfree

        frozen = task["frozen"]
        sf = matfree.fit_matrix_free(
            terms_c, geometry, task["mask"], stub_c, imager_c, reg_kind=task["reg"],
            criterion=task["criterion"], scale=frozen["scale"], nu=task["nu"],
            envelope=task["envelope"],
            coefficient=None if task.get("per_channel_prior") else frozen["coefficient"],
            chi2_target=task["chi2_target"], positive_only=task["positive_only"],
        )
    else:
        geometry, envelope = _channel_geometry(task, stub_c, geometry, task["envelope"])
        sf = fitting.fit_dataset(
            stub_c, geometry, reg_kind=task["reg"], **_channel_prior(task),
            positive_only=task["positive_only"],
            enforce_positive=task["enforce_positive"],
            criterion=task["criterion"], nu=task["nu"], envelope=envelope,
            first_pass_prior=task.get("first_prior") or task["frozen"],
            chi2_target=task["chi2_target"], warn_on_chi2=False,
        )
    chi2_n = float(sf.chi_squared) / (2 * int(terms_c.n_vis))
    products = _products_for(
        sf, stub_c, geometry, SimpleNamespace(meta=task["meta"]),
        task["frequency"], task["pb_correction"], task["dish"],
        task["pb_factor"], task["oversample"], task["uncertainty"],
        imager=imager_c, posterior_samples=task.get("posterior_samples", 0),
    )
    return {"index": c, "products": products, "chi2_per_datum": chi2_n,
            "coefficient": float(products.coefficient)}


def _posterior_draws(sf, n: int, uncertainty_mode: str) -> dict | None:
    """`--posterior-samples`: n draws from the posterior (`posterior_deltas`)
    for `posterior_samples.npz`, or None."""
    if not n:
        return None
    if getattr(sf, "points", None) or not hasattr(sf, "posterior_deltas"):
        logger.warning(
            "posterior samples are not available for this fit (%s): skipped",
            "point components" if getattr(sf, "points", None) else "matrix-free solve")
        return None
    mode = "bayesian" if uncertainty_mode == "bayesian" else "statistical"
    started = time.time()
    try:
        out = sf.posterior_deltas(int(n), mode=mode)
    except Exception as e:              # never let the draws kill a fit
        logger.warning("posterior samples failed: %s: %s", type(e).__name__, e)
        return None
    out["mode"] = mode
    logger.info("posterior samples: %d draws (%s covariance), %.0f s", int(n), mode,
                time.time() - started)
    return out


def _products_for(
    sf: fitting.SingleFit,
    dataset,
    geometry: ImageGeometry,
    uvd: UVData,
    frequency_hz: float,
    pb_correction: bool,
    dish: float | None,
    pb_factor: float,
    oversample: int,
    uncertainty_mode: str = "statistical",
    imager: "beam_mod.DirtyImager | None" = None,
    posterior_samples: int = 0,
) -> ProductSet:
    if imager is None or imager.dataset is not dataset:
        imager = fitting.imager_for(dataset)
    streamed = fitting.streamed_terms_of(dataset) is not None
    model_mesh = sf.model_mesh_image
    model_image = sf.model_image  # exact: via the mapping matrices
    if streamed:
        # no visibilities are held: the model's dirty image is the w-tilde
        # kernel applied to the model image, exactly (see
        # `LinearSystem.residual_dirty_image`)
        dirty_image = imager.dirty_image_of_data()
        dirty_model = imager.dirty_image_of_model(model_image)
        solution = getattr(sf, "solution", None)
        if solution is not None and len(solution.grid_positions):
            # the points' own dirty image, K(x - p) per point, off the grids
            dirty_model = dirty_model + solution.system.point_dirty_image(
                solution.grid_positions, solution.amplitudes) / imager._norm
        resid_dirty = dirty_image - dirty_model
    else:
        data = np.asarray(dataset.data)
        model_vis = sf.model_visibilities
        resid_vis = data - model_vis
        dirty_image = imager.dirty_image(data)
        dirty_model = imager.dirty_image(model_vis)
        resid_dirty = imager.dirty_image(resid_vis)
    uncertainty = None
    uncertainty_terms = None
    model_bayesian = None
    started = time.time()
    try:
        if uncertainty_mode == "statistical":
            uncertainty, uncertainty_terms = sf.model_uncertainty_statistical()
            logger.info("model uncertainty (statistical only): median %.3g Jy/pixel",
                        uncertainty_terms["total_median"])
        elif uncertainty_mode == "bayesian":
            uncertainty, uncertainty_terms = sf.model_uncertainty_bayesian()
            # extended mean plus the points at their Bayesian fluxes, as
            # model.fits carries the points at theirs
            from .products import add_points

            model_bayesian = add_points(sf.bayesian_mean_image,
                                        getattr(sf, "points", None),
                                        geometry.pixel_scale, "flux_bayesian")
            logger.info("model uncertainty (Bayesian, marginalised over the prior "
                        "strength): median %.3g Jy/pixel", uncertainty_terms["total_median"])
    except Exception as e:  # never let the error bar kill the fit
        logger.warning("uncertainty map failed: %s: %s", type(e).__name__, e)
    if uncertainty_terms is not None:
        uncertainty_terms["seconds_map"] = time.time() - started
    rms = imager.rms
    bf = beam_mod.fit_beam(imager.dirty_beam, geometry.pixel_scale)
    reconvolved = beam_mod.restore(
        model_image, resid_dirty, bf, geometry.pixel_scale)
    points = list(getattr(sf, "points", []) or [])
    if points:
        # points are restored analytically at their fitted sub-pixel position,
        # which is exact: the restoring beam is smooth
        from .pointsource import restore_points

        reconvolved = restore_points(
            reconvolved.shape, geometry.pixel_scale, points, bf,
            existing=reconvolved,
        )

    pb = model_pbcor = reconvolved_pbcor = None
    if pb_correction and dish:
        # The PB belongs to the instrument, so it is centred on the phase
        # centre of the data -- not on the image centre, which --image-centre
        # may have moved several arcsec away from it.
        pb = primary_beam.primary_beam_map(
            geometry.shape_native, geometry.pixel_scale, frequency_hz, dish,
            pb_factor,
            image_centre_offset_arcsec=uvd.meta.get("image_centre_offset_arcsec"),
        )
        model_pbcor = primary_beam.pb_correct(model_image, pb)
        reconvolved_pbcor = primary_beam.pb_correct(reconvolved, pb)

    posterior = _posterior_draws(sf, posterior_samples, uncertainty_mode)
    source_flux = _source_flux(sf, model_image, bf, rms, geometry.pixel_scale,
                               mode=uncertainty_mode if uncertainty is not None else "none",
                               posterior=posterior)
    snr = None
    if uncertainty is not None and hasattr(sf, "beam_snr"):
        started = time.time()
        try:
            snr, _ = sf.beam_snr(bf, mode=uncertainty_mode)
            logger.info(
                "S/N map at the restoring beam's resolution: peak %.1f (%.0f s)",
                float(np.nanmax(snr)), time.time() - started)
        except Exception as e:          # never let the S/N map kill a fit
            logger.warning("S/N map failed: %s: %s", type(e).__name__, e)
        if uncertainty_terms is not None:
            uncertainty_terms["seconds_snr"] = time.time() - started
    return ProductSet(
        posterior=posterior,
        snr=snr,
        source_flux=source_flux,
        model_mesh=model_mesh,
        model_image=model_image,
        uncertainty=uncertainty,
        uncertainty_terms=uncertainty_terms,
        model_bayesian=model_bayesian,
        dirty_image=dirty_image,
        dirty_model=dirty_model,
        residual_sigma=resid_dirty / rms,
        reconvolved=reconvolved,
        pb=pb,
        model_pbcor=model_pbcor,
        reconvolved_pbcor=reconvolved_pbcor,
        beam=bf,
        points=points,
        rms=rms,
        log_evidence=sf.log_evidence,
        chi_squared=sf.chi_squared,
        coefficient=sf.coefficient,
    )
