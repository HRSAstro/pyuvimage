"""Command-line interface.

    pyuvimage import obs.ms mydata/            # MS -> dataset (needs casacore)
    pyuvimage fit mydata/ --fov 3.0            # reconstruct
    pyuvimage disc mydata/ --radius 0.035      # uniform disc + polar perturbations
    pyuvimage convert export.npz mydata/       # CASA-script export -> dataset
    pyuvimage demo demo_out/                   # self-contained demo run
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np



def _parse_pair(text: str, flag: str) -> tuple[float, float]:
    parts = [
        q for q in text.replace("(", "").replace(")", "").split(",") if q.strip()
    ]
    if len(parts) != 2:
        raise SystemExit(
            f"{flag}: expected 'x,y' in arcsec from the phase centre, "
            f"got {text!r}"
        )
    try:
        return (float(parts[0]), float(parts[1]))
    except ValueError:
        raise SystemExit(f"{flag}: {text!r} is not a pair of numbers in arcsec")


def _grid_from_image(xy: tuple[float, float]) -> tuple[float, float]:
    """Image (x, y) arcsec -> the grid (y, x) pair `api.run` takes for the
    envelope centre, through the same two conversions every other position
    uses."""
    from .pointsource import image_to_sky, sky_to_grid

    return sky_to_grid(*image_to_sky(*xy))


def _parse_centre(text):
    """"centre" / "auto" pass through; "x,y" becomes a (float, float).

    Image axes, +x right and +y up, arcsec from the phase centre -- the same
    convention as `--point` and as `api.run`, which converts to sky
    coordinates via `pointsource.image_to_sky`.
    """
    if not isinstance(text, str):
        return text
    t = text.strip().lower()
    if t in ("centre", "center", "none", ""):
        return "centre"
    if t == "auto":
        return "auto"
    return _parse_pair(t, "--image-centre")


def _parse_spw(text: str):
    """"0" -> 0;  "all" -> "all";  "0,2" / "0-3" / "0-1,4" -> [0, 2] / ... ."""
    text = str(text).strip()
    if text.lower() == "all":
        return "all"
    ids: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part[1:]:  # allow a leading minus to fail as an int instead
            lo, hi = part.split("-", 1)
            ids.extend(range(int(lo), int(hi) + 1))
        else:
            ids.append(int(part))
    if not ids:
        raise ValueError(f"could not parse --spw {text!r}")
    return ids[0] if len(ids) == 1 else sorted(set(ids))


def _parse_gaussian(text: str) -> tuple:
    """--gaussian x,y[,fwhm[,fwhm_min,pa]] -> (x, y, fwhm_maj, fwhm_min, pa)."""
    parts = [q for q in text.replace("(", "").replace(")", "").split(",") if q.strip()]
    try:
        vals = [float(q) for q in parts]
    except ValueError:
        raise SystemExit(f"--gaussian: {text!r} is not x,y[,fwhm[,fwhm_min,pa]]")
    if len(vals) not in (2, 3, 5):
        raise SystemExit(f"--gaussian: {text!r}: give x,y, x,y,fwhm or "
                         "x,y,fwhm_major,fwhm_minor,pa")
    if len(vals) == 3:
        vals += [vals[2], None]
    return tuple(vals) + (None,) * (5 - len(vals))


def _hint_negative_centre(argv: list[str]) -> None:
    """argparse reads `--image-centre -2.3,0.3` as a missing argument.

    A leading minus makes argparse treat the value as another option flag, and
    the resulting "expected one argument" says nothing about the fix. Negative
    offsets are entirely normal -- half the sky is at negative dRA -- so catch
    it before argparse does.
    """
    for i, a in enumerate(argv):
        if a in ("--image-centre", "--point", "--gaussian", "--envelope-centre",
                 "--centre") and i + 1 < len(argv):
            nxt = argv[i + 1]
            if nxt.startswith("-") and "," in nxt:
                raise SystemExit(
                    f'{a}: write {a}="{nxt}" (with the "=") when the '
                    f"offset starts with a minus sign, or argparse reads it "
                    f"as another flag."
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pyuvimage",
        description="Image reconstruction of radio interferometric data by "
        "forward modelling in the uv-plane.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_imp = sub.add_parser("import", help="convert a CASA MS to a dataset")
    p_imp.add_argument("ms")
    p_imp.add_argument("out")
    p_imp.add_argument("--field", type=int, default=0)
    p_imp.add_argument(
        "--spw", default="0",
        help='spectral window(s): a DATA_DESC_ID ("0"), a comma-separated '
             'list or range ("0,2", "0-3"), or "all". Several windows are '
             "imaged together by MFS.",
    )
    p_imp.add_argument(
        "--column", default="auto", choices=["auto", "data", "corrected"]
    )
    p_imp.add_argument(
        "--noise", default="difference",
        choices=["difference", "hybrid", "scaled", "sigma"],
        help="how to set the per-visibility noise. MS weights are relative, "
        "not absolute, so the scale is always recomputed from the data. "
        '"difference" (default) times-differences the visibilities and uses '
        'no weights; "hybrid" adds the weight column\'s time profile; '
        '"scaled" takes the whole shape from the weights; "sigma" trusts the '
        "SIGMA column and warns. See docs/noise.md",
    )
    p_imp.add_argument(
        "--noise-chunk", type=float, default=600.0,
        help="how finely --noise difference resolves the noise in time, in "
        "seconds (default 600). Blocks with too few integrations fall back to "
        "one sigma per baseline automatically; 0 forces that everywhere. "
        "See docs/noise.md",
    )
    p_imp.add_argument("--overwrite", action="store_true")

    p_conv = sub.add_parser(
        "convert", help="convert a casa_export.py .npz to a dataset directory"
    )
    p_conv.add_argument("npz")
    p_conv.add_argument("out")
    p_conv.add_argument("--overwrite", action="store_true")
    p_conv.add_argument(
        "--noise", default="keep",
        choices=["keep", "difference", "hybrid", "scaled"],
        help="re-estimate the noise while converting, and store the result so "
        "no later run pays for it again. Default 'keep' uses the map already "
        "in the .npz. Needs the antenna/time columns the export stores; "
        "'hybrid' and 'scaled' additionally need the weight column",
    )
    p_conv.add_argument(
        "--noise-chunk", type=float, default=None,
        help="how finely --noise difference resolves the noise in time, in "
        "seconds (default 600); 0 for one sigma per baseline",
    )

    p_fit = sub.add_parser("fit", help="reconstruct an image or cube")
    p_fit.add_argument(
        "dataset", nargs="?", default=None,
        help="dataset directory or .npz",
    )
    p_fit.add_argument(
        "--config", default=None, metavar="FILE",
        help="read the options below from a JSON file instead of the command "
        "line: one key per flag, without the dashes (\"fov\": 5, "
        '"reg": "gibbs"). Anything also given on the command line wins, so a '
        "saved configuration can be re-run with one value changed. The "
        "dataset and --fov may come from the file, which makes "
        "`pyuvimage fit --config params.json` a complete command. "
        "docs/fit-config-template.json is a template carrying every key at "
        "its default, and every run writes input_parameters.json in this "
        "form, so `--config <out>/input_parameters.json` repeats it",
    )
    p_fit.add_argument(
        "--fov", type=float, required=True,
        help="full field of view [arcsec]; must cover all emission",
    )
    p_fit.add_argument("--mode", default="mfs", choices=["mfs", "cube"])
    p_fit.add_argument("--out", default="pyuvimage_out")
    p_fit.add_argument(
        "--pixel-scale", default="auto",
        help='model-mesh scale: "auto" (Nyquist of the baseline 95%% of '
        'samples fall within -- what the bulk of the data supports), '
        '"nyquist" (Nyquist of the *longest* baseline: finer, much slower, '
        'and more mesh than a sparse long-baseline tail constrains), '
        '"fine" (half that again), or a value in arcsec. Products are '
        'written on a grid --oversample times finer.',
    )
    p_fit.add_argument(
        "--reg", default="adaptive",
        choices=["adaptive", "gibbs", "matern", "gaussian", "exponential",
                 "constant"],
        help="source prior. adaptive (default): two-stage, prior amplitude "
        "tracks a first-pass model as b^power — best overall on extended "
        "emission. gibbs: non-stationary GP whose correlation *length* "
        "shortens where the source is bright — sharpest on compact features. "
        "matern/exponential: stationary GP (PyAutoLabs' default). gaussian: "
        "matern with a spatial envelope, for sparse visibilities. constant: "
        "nearest-neighbour gradient (rank-deficient; evidence ill-behaved).",
    )
    p_fit.add_argument(
        "--adapt-power", type=float, default=None,
        help="exponent in the adaptive/gibbs brightness weighting (default 2)",
    )
    p_fit.add_argument(
        "--envelope-fwhm", default="auto",
        help='for --reg gaussian: FWHM [arcsec] of the Gaussian envelope, '
        '"auto" to size it from the dirty image, or "optimise" to fit it',
    )
    p_fit.add_argument(
        "--envelope-centre", default="auto",
        help='for --reg gaussian: "auto" (the dirty-image peak), "centre" '
        '(the phase centre), or "x,y" in arcsec from the phase centre -- '
        'image axes, +x right and +y up, the same as --image-centre and '
        '--point',
    )
    p_fit.add_argument(
        "--envelope-floor", type=float, default=1e-2,
        help="for --reg gaussian: prior width far from the centre relative "
        "to the centre (default 0.01)",
    )
    p_fit.add_argument(
        "--scale", dest="reg_scale", default="auto",
        help='kernel correlation length: "auto" (the synthesised beam size, '
        'recommended), a value in arcsec, or "optimise" to fit it',
    )
    p_fit.add_argument(
        "--nu", type=float, default=1.5,
        help="Matern smoothness (0.5 = exponential, higher = smoother)",
    )
    p_fit.add_argument(
        "--lambda", dest="coefficient", default="auto",
        help='regularisation strength: "auto" or a value',
    )
    p_fit.add_argument(
        "--criterion", default="auto",
        choices=["auto", "discrepancy", "structure", "evidence"],
        help="how the source-prior hyperparameters are optimised. auto "
        "(default) chooses between the first two on data per model pixel and "
        "says which it took; discrepancy fits to the noise level "
        "(chi^2 = N); structure makes the residual map look like noise "
        "(structure ratio = 1); evidence maximises the Bayesian evidence",
    )
    p_fit.add_argument(
        "--chi2-target", type=float, default=1.0,
        help="target chi^2/N for the discrepancy criterion (default 1.0)",
    )
    p_fit.add_argument(
        "--enforce-positive", action="store_true",
        help="keep positivity even if the non-negative solver looks "
        "unreliable. By default pyuvimage probes the solver and falls back to "
        "the unconstrained solve when it is ignoring the prior or fitting far "
        "worse -- right for a good image, wrong when a strictly non-negative "
        "model is the point. The fit logs which solver actually ran, and "
        "fit_parameters.json records it.",
    )
    p_fit.add_argument(
        "--no-positive", action="store_true",
        help="allow negative flux in the model (faster, less robust)",
    )
    p_fit.add_argument(
        "--dish-diameter", type=float, default=None,
        help="antenna diameter [m] for the primary beam (default: from MS)",
    )
    p_fit.add_argument("--no-pb", action="store_true", help="skip primary-beam products")
    p_fit.add_argument(
        "--pb-in-model", action="store_true",
        help="put the primary beam in the forward model, so the source prior "
             "acts on the true sky rather than the apparent (PB-dimmed) sky; "
             "for emission that reaches the outer primary beam",
    )
    p_fit.add_argument(
        "--transformer", default="auto",
        choices=["auto", "dft", "nufft", "pynufft"],
        help=(
            "Fourier transform backend. auto: the direct DFT while it is "
            "affordable, then pynufft or the JAX NUFFT, whichever fits in "
            "memory -- on large datasets that is pynufft, because the JAX "
            "one transforms the whole mapping matrix in one batch (see "
            "docs/parameters.md)"
        ),
    )
    p_fit.add_argument(
        "--inversion", default="auto", choices=["auto", "dense", "sparse"],
        help=(
            "how the curvature matrix is built. auto (default) takes sparse "
            "above 5000 visibilities and dense below, and falls back to dense "
            "whenever sparse cannot deliver the same answer -- no JAX, point "
            "components requested, or unequal real/imaginary sigmas -- saying "
            "which and why. dense forms the n_vis x n_mesh mapping matrix, "
            "which is what limits large datasets. sparse uses the w-tilde "
            "formalism: one streaming pass over the visibilities builds a "
            "small translation-invariant kernel, and the fit then costs the "
            "same whether the dataset has 10^5 visibilities or 10^8. Works in "
            "cube mode, building one kernel per channel for the same total "
            "work as one MFS kernel. Asking for sparse by name raises rather "
            "than falling back"
        ),
    )
    p_fit.add_argument(
        "--kernel-cache", default=None, metavar="DIR",
        help="--inversion sparse only: where to keep w-tilde kernels "
        "(default: beside the output). The kernel depends only on the uv "
        "coverage, the noise and the geometry, so re-fitting the same field "
        "with different regularisation reuses it and skips the one expensive "
        "step -- the same trick as CASA's cfcache",
    )
    p_fit.add_argument(
        "--streaming", dest="streaming", action="store_const", const=True,
        default="auto",
        help="read the visibilities once, in chunks, and hold nothing per "
        "visibility: the w-tilde kernel, the dirty images and the chi^2 "
        "constants are accumulated in one pass (cached beside the output, or "
        "in --kernel-cache) and the fit runs on them alone, so memory does "
        "not depend on the number of visibilities -- a 200-million-sample "
        "MFS cube fits in about a gigabyte. The cost is time: one pass over "
        "every sample, and a cached re-fit reads none. This is the DEFAULT "
        "whenever it applies (a dataset on disk, the sparse inversion, no "
        "--point-sources in cube mode); cube mode, --image-centre and MFS "
        "--point-sources stream too. Naming it "
        "makes an unsupported combination refuse rather than fall back to the "
        "in-memory path",
    )
    p_fit.add_argument(
        "--no-streaming", dest="streaming", action="store_const", const=False,
        help="hold the visibilities in memory for the whole run (the path "
        "every result before 2026-09 came from)",
    )
    p_fit.add_argument(
        "--reload", action="store_true",
        help="read the visibilities again even when the w-tilde terms (or "
        "kernel) for this file and geometry are already cached, and replace "
        "the cache. The cache is keyed on the file's path, size and "
        "modification time, so this is only needed when a file was rewritten "
        "in place with the same size and mtime, or to rule the cache out",
    )
    p_fit.add_argument(
        "--no-pynufft-shift", action="store_true",
        help="do not apply the half-pixel phase ramp that aligns the pynufft "
        "transformer with the DFT. Reproduces the uncorrected upstream "
        "behaviour: self-consistent, but the sky lands half a pixel from the "
        "WCS in both axes. pynufft backend only; for comparison, not for use",
    )
    p_fit.add_argument(
        "--chunk-k", type=int, default=None, metavar="N",
        help="streaming only: visibilities per chunk (default 4096). "
        "Larger is faster and uses more memory per chunk; the per-chunk DFT "
        "is n_image_pixels x N complex",
    )
    p_fit.add_argument(
        "--workers", default="1", metavar="N",
        help="cube mode: fit N channels at once, each in its own process "
             "(default 1). 0 or auto: one per core. Capped by the number of "
             "channels and by the memory N channel fits need; BLAS threads "
             "are shared out between the workers",
    )
    p_fit.add_argument(
        "--cube-prior", default="mfs", choices=["mfs", "channel", "per-channel"],
        help="cube mode only: the channels' prior strength. mfs (default) "
        "shares one, fitted on every channel's visibilities at once; channel "
        "shares one fitted on a random 1-in-n_chan subset, the amount of data "
        "one channel has; per-channel lets each channel choose its own (a "
        "search per channel, with the MFS fit's correlation length) -- for "
        "line cubes, where no single strength suits every channel",
    )
    p_fit.add_argument("--mesh", type=int, default=None, help="mesh pixels per side")
    p_fit.add_argument(
        "--mesh-type", default="rectangular", choices=["rectangular", "hilbert"],
        help="rectangular (default): an even grid, --mesh per side. hilbert: "
        "a Delaunay mesh whose points follow the brightness of a quick first "
        "pass (negatives clipped), so a compact source in a wide field needs "
        "far fewer of them; --mesh still sets the image grid and the nominal "
        "resolution. Runs on the w-tilde path at any size. See "
        "docs/adaptive-mesh.md",
    )
    p_fit.add_argument(
        "--mesh-points", type=int, default=None, metavar="N",
        help="--mesh-type hilbert: the number of mesh points (default a "
        "quarter of the nominal mesh's pixels)",
    )
    p_fit.add_argument(
        "--hilbert-weighting", default="snr", choices=["snr", "peak"],
        help="--mesh-type hilbert: how the points are shared out. snr "
        "(default): by the first pass's S/N, with a quarter spread evenly and "
        "a soft S/N that ignores noise below S/N 2 and saturates on bright "
        "emission (autoarray's HilbertSNR); peak: by (brightness / peak)^power "
        "floored, with --hilbert-power and --hilbert-floor",
    )
    p_fit.add_argument(
        "--hilbert-power", type=float, default=1.0,
        help="--mesh-type hilbert --hilbert-weighting peak: point density goes as (brightness / "
        "peak)^power; below 1 spreads points from the peaks across fainter "
        "emission (default 1)",
    )
    p_fit.add_argument(
        "--hilbert-floor", type=float, default=0.02,
        help="--hilbert-weighting peak: the density floor, relative to the peak, "
        "that keeps some points in faint regions (default 0.02)",
    )
    p_fit.add_argument(
        "--cube-mesh", default="auto", choices=["auto", "shared", "channel"],
        help="cube mode with --mesh-type hilbert: channel gives every channel "
        "its own Hilbert mesh, from a quick first pass on that channel, so the "
        "points follow where each channel is bright (a line moving across the "
        "source); shared fits every channel on the MFS fit's mesh. auto "
        "(default) is channel for hilbert, shared otherwise",
    )
    p_fit.add_argument(
        "--mask", default=None, metavar="FILE",
        help="an emission mask: a CASA region file (.crtf), a DS9 region file "
        "(.reg) or a FITS mask (non-zero = emission; e.g. from `pyuvimage "
        "mask`). The model is held at zero outside it, which keeps the "
        "large-scale sidelobes of bright extended emission from being "
        "absorbed as broad flux across the field. Implies positivity. See "
        "docs/adaptive-mesh.md",
    )
    p_fit.add_argument(
        "--image-centre", default="0,0", metavar="x,y|auto",
        help='where to centre the reconstruction, as an offset in arcsec '
        'from the phase centre: "0,0" (the phase centre) is the default and '
        '"centre" is a synonym for it; "auto" takes the brightest peak in a '
        'wide-field dirty image; or give "x,y" in '
        "image axes -- +x right and +y up, as you would read it off "
        "summary.png (RA increases leftward, so x = -dRA), the same "
        "convention as --point. A negative x needs the "
        '"=" form -- --image-centre="-2.3,0.3" -- because argparse reads a '
        "leading minus as a flag. Cost goes as the square of --fov, so "
        "recentring on a source a few arcsec off the phase centre is much "
        "cheaper than growing the field to reach it. The output WCS follows.",
    )
    p_fit.add_argument(
        "--uncertainty", default="none",
        choices=["none", "statistical", "bayesian"],
        help="what the uncertainty products contain (default none: no "
             "uncertainty.fits or snr.fits). statistical: the posterior width "
             "at the fitted prior strength. "
             "bayesian: the posterior marginalised over the prior strength, "
             "weighted by the evidence (also model_bayesian.fits, the "
             "posterior mean those errors belong to). See docs/uncertainty.md "
             "for how far each can be trusted.",
    )
    p_fit.add_argument(
        "--posterior-samples", type=int, default=0, metavar="N",
        help="write N draws from the posterior to posterior_samples.npz (default "
             "0: none), from the covariance --uncertainty names (statistical if "
             "none). Read them with pyuvimage.posterior.PosteriorSamples, or let "
             "scripts/moment_maps.py turn them into error maps for the moments",
    )
    p_fit.add_argument(
        "--point-sources", action="store_true",
        help="fit analytic point components; auto-detect their positions",
    )
    p_fit.add_argument(
        "--point", action="append", metavar="x,y", default=None,
        help="fit a point at this offset [arcsec] from the phase centre, in "
             "image axes: +x right and +y up, as you would read it off "
             "summary.png. (RA increases leftward, so x = -dRA; products are "
             "written in dRA/dDec.) The position is refined. Repeatable. "
             "Implies --point-sources and disables auto-detection. A negative "
             'x needs the "=" form: --point="-1.2,0.4"',
    )
    p_fit.add_argument(
        "--point-significance", type=float, default=5.0,
        help="keep auto-detected points above this significance (default 5)",
    )
    p_fit.add_argument(
        "--no-point-retune", action="store_true",
        help="keep the mesh-only regularisation when point components are "
             "fitted, instead of re-tuning it with the points present (to "
             "chi^2 = N under --criterion discrepancy, to a structure ratio "
             "of 1 under structure). Without the retune the mesh keeps "
             "freedom the point has taken over and fits noise",
    )
    p_fit.add_argument(
        "--max-points", type=int, default=5,
        help="most auto-detected point components to keep (default 5)",
    )
    p_fit.add_argument(
        "--points-only", action="store_true",
        help="fit point components alone, with no mesh and no prior: the "
             "--point positions, or peaks detected above --point-significance "
             "(at most --max-points). Flux and position get statistical "
             "errors (inverse Fisher matrix, inflated by chi^2/N when above "
             "1). MFS only",
    )
    p_fit.add_argument(
        "--gaussian", action="append", metavar="x,y[,fwhm[,fwhm_min,pa]]", default=None,
        help="with --points-only: an elliptical Gaussian component starting at "
             "image offset x,y [arcsec] (axes as --point), optionally with a "
             "FWHM, or major and minor FWHM [arcsec] and PA [deg east of "
             "north]. Position, size, PA and flux are all fitted, with "
             "statistical errors; fitted in memory. Repeatable. Points are "
             "detected too only with --point-sources",
    )
    p_fit.add_argument(
        "--fixed-points", action="store_true",
        help="with --points-only and --point: keep the given positions fixed "
             "(flux errors only)",
    )

    p_mask = sub.add_parser(
        "mask", help="paint an emission mask over a FITS image (for --mask)")
    p_mask.add_argument("image", help="a FITS image to draw over, e.g. a "
                        "fit's dirty_image.fits or a CASA image")
    p_mask.add_argument("--out", default="mask.fits", help="the FITS mask to "
                        "write (default mask.fits)")
    p_mask.add_argument("--start", default=None, metavar="FILE",
                        help="start from this mask or region file and refine it")
    p_mask.add_argument("--backend", default="TkAgg",
                        help="matplotlib backend for the window (default TkAgg; "
                        "MacOSX also works on a Mac)")

    p_disc = sub.add_parser(
        "disc",
        help="fit a uniform disc plus polar-grid surface-brightness perturbations",
    )
    p_disc.add_argument(
        "dataset", nargs="?",
        help="dataset directory or .npz (omit with --demo)",
    )
    p_disc.add_argument(
        "--config", default=None, metavar="FILE",
        help="read the options below from a JSON file, one key per flag "
        "without the dashes (\"radius\": 0.035, \"n-rings\": 6); anything "
        "also given on the command line wins, and the dataset may come from "
        "the file. docs/disc-config-template.json carries every key",
    )
    p_disc.add_argument(
        "--demo", action="store_true",
        help="fit an R Dor-like mock (disc + two spots) instead of a dataset",
    )
    p_disc.add_argument("--out", default="pyuvimage_disc_out")
    p_disc.add_argument(
        "--radius", type=float, default=None,
        help="starting angular radius [arcsec]. Guessed from the first |V| "
             "null if omitted",
    )
    p_disc.add_argument(
        "--flux", type=float, default=None,
        help="starting total flux [Jy]. Guessed from the shortest baselines "
             "if omitted",
    )
    p_disc.add_argument(
        "--centre", default="0,0", metavar="x,y",
        help="starting disc centre as image-plane x,y [arcsec] from the "
             "phase centre (+x right, +y up; same as --point). Default 0,0",
    )
    p_disc.add_argument(
        "--n-rings", type=int, default=None,
        help="radial rings on the polar grid (default: 3 with --demo, "
             "else 6). Cells are ~R/n_rings on a side",
    )
    p_disc.add_argument(
        "--az-oversample", type=float, default=1.0,
        help="azimuthal cells per ring relative to square cells (default 1)",
    )
    p_disc.add_argument(
        "--reg", default=None,
        choices=["matern", "exponential", "gaussian", "constant"],
        help="source prior on the polar cells (optional; default matern): "
             "matern, exponential (rougher Matérn ν=0.5), gaussian "
             "(Matérn × envelope on the disc), or constant (Tikhonov). "
             "Strength still set by --lambda",
    )
    p_disc.add_argument(
        "--lambda", dest="coefficient", default="evidence",
        help='prior strength: "evidence" (default), "chi2", or a number',
    )
    p_disc.add_argument(
        "--chi2-target", type=float, default=1.0,
        help="target chi^2/N when --lambda chi2 (default 1)",
    )
    p_disc.add_argument(
        "--scale", type=float, default=None,
        help="Matern correlation length [arcsec]; default one ring width",
    )
    p_disc.add_argument("--nu", type=float, default=1.5)
    p_disc.add_argument(
        "--n-iter", type=int, default=2,
        help="alternations of disc refit and perturbation solve (default 2)",
    )
    p_disc.add_argument(
        "--no-refit-disc", action="store_true",
        help="hold the first-pass disc; do not alternate",
    )
    p_disc.add_argument(
        "--fov", type=float, default=None,
        help="rendered field of view [arcsec]; default 3 disc diameters",
    )
    p_disc.add_argument(
        "--pixel-scale", type=float, default=None,
        help="rendered pixel scale [arcsec]; default R / n_rings / 8",
    )

    p_demo = sub.add_parser("demo", help="run a self-contained mock demo")
    p_demo.add_argument("out", nargs="?", default="pyuvimage_demo")

    raw = list(sys.argv[1:] if argv is None else argv)
    _hint_negative_centre(raw)

    # The file's values become the parser's defaults, so an explicit flag
    # still wins and the file may supply the otherwise-required dataset and
    # --fov. Done before parsing, which is why --config is found by hand.
    from .config import (
        apply_config, config_from_args, config_path_from, load_config,
    )

    config_applied: list[str] = []
    config_file = None
    for token in raw:  # the subcommand is the first token naming one
        if token in sub.choices:
            config_parser = {"fit": p_fit, "disc": p_disc}.get(token)
            config_file = (
                config_path_from(raw) if config_parser is not None else None
            )
            break
    if config_file is not None:
        config_applied = apply_config(
            config_parser, load_config(config_file), str(config_file)
        )

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(message)s",
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    if config_applied:
        logging.getLogger(__name__).info(
            "read %d parameter(s) from %s: %s",
            len(config_applied), config_file, ", ".join(config_applied),
        )

    from ._jax_guard import report_if_disabled

    report_if_disabled()

    if args.command == "import":
        from .ms_import import import_ms

        import_ms(
            args.ms, args.out, data_column=args.column, field=args.field,
            spw=_parse_spw(args.spw), noise_estimate=args.noise,
            noise_chunk_seconds=args.noise_chunk,
            overwrite=args.overwrite,
        )
        return 0

    if args.command == "convert":
        from .uvdata import read_dataset, recompute_noise

        uvd = read_dataset(args.npz)
        if args.noise != "keep":
            before = float(np.median(np.asarray(uvd.noise).real))
            uvd = recompute_noise(uvd, args.noise, args.noise_chunk)
            after = float(np.median(np.asarray(uvd.noise).real))
            print(
                "noise re-estimated (%s): median sigma %.4g -> %.4g Jy "
                "(x%.3f); stored in the dataset, so fits do not repeat it"
                % (args.noise, before, after, after / max(before, 1e-30))
            )
        uvd.write(args.out, overwrite=args.overwrite)
        print(f"dataset written to {args.out}")
        return 0

    if args.command == "fit":
        from .api import run

        if not args.dataset:
            p_fit.error(
                "a dataset is required: give it on the command line or as "
                '"dataset" in the --config file'
            )
        try:
            pixel_scale = float(args.pixel_scale)
        except ValueError:
            pixel_scale = args.pixel_scale
        try:
            coefficient = float(args.coefficient)
        except ValueError:
            coefficient = args.coefficient
        try:
            reg_scale = float(args.reg_scale)
        except ValueError:
            reg_scale = args.reg_scale
        # explicit positions win; otherwise --point-sources means auto-detect
        if args.point:
            # image x,y, straight through -- api.run converts
            point_sources = [_parse_pair(p, "--point") for p in args.point]
        else:
            point_sources = bool(args.point_sources)
        gaussians = [_parse_gaussian(g) for g in args.gaussian] if args.gaussian else None
        run(
            args.dataset,
            fov=args.fov,
            mode=args.mode,
            out=args.out,
            pixel_scale=pixel_scale,
            mesh_shape=(args.mesh, args.mesh) if args.mesh else None,
            reg=args.reg,
            coefficient=coefficient,
            reg_scale=reg_scale,
            nu=args.nu,
            envelope_fwhm=(
                args.envelope_fwhm
                if args.envelope_fwhm in ("auto", "optimise")
                else float(args.envelope_fwhm)
            ),
            # Every position on the command line is image "x,y"; the API's
            # envelope centre is grid (y, x), so convert here the way
            # --image-centre and --point are converted. Until 1 Sep 2026
            # this flag alone took "dy,dx", so a position copied from
            # --point had its axes swapped.
            envelope_centre=(
                args.envelope_centre
                if args.envelope_centre in ("auto", "centre")
                else _grid_from_image(
                    _parse_pair(args.envelope_centre, "--envelope-centre")
                )
            ),
            envelope_floor=args.envelope_floor,
            **({} if args.adapt_power is None
               else {'adapt_power': args.adapt_power}),
            criterion=args.criterion,
            cube_prior=args.cube_prior,
            inversion=args.inversion,
            kernel_cache=args.kernel_cache,
            streaming=args.streaming,
            chunk_k=args.chunk_k,
            workers=args.workers,
            mesh_type=args.mesh_type,
            mesh_points=args.mesh_points,
            hilbert_power=args.hilbert_power,
            hilbert_floor=args.hilbert_floor,
            hilbert_weighting=args.hilbert_weighting,
            emission_mask=args.mask,
            cube_mesh=args.cube_mesh,
            reload=args.reload,
            pynufft_shift=not args.no_pynufft_shift,
            chi2_target=args.chi2_target,
            positive_only=not args.no_positive,
            enforce_positive=args.enforce_positive,
            transformer=args.transformer,
            image_centre=_parse_centre(args.image_centre),
            pb_correction=not args.no_pb,
            dish_diameter=args.dish_diameter,
            pb_in_model=args.pb_in_model,
            uncertainty=args.uncertainty,
            posterior_samples=args.posterior_samples,
            point_sources=point_sources,
            point_significance=args.point_significance,
            max_points=args.max_points,
            point_retune=not args.no_point_retune,
            points_only=args.points_only,
            gaussians=gaussians,
            point_refine=not args.fixed_points,
            # what was asked for, in --config form: written to
            # input_parameters.json so the run can be repeated exactly
            input_parameters=config_from_args(p_fit, args),
        )
        return 0

    if args.command == "mask":
        from .mask import draw

        print("Paint the emission: '1' add (green), '2' erase (red), '=' / '-' "
              "brush size, 'z' undo, Esc when done.")
        out = draw(args.image, args.out, proposal=args.start, backend=args.backend)
        print(f"mask written to {out}; use it with: pyuvimage fit ... --mask {out}")
        return 0

    if args.command == "disc":
        from .discmodel import make_rdor_mock, run_disc

        try:
            coefficient = float(args.coefficient)
        except ValueError:
            coefficient = args.coefficient
        if args.demo:
            uvd, true_disc, spots = make_rdor_mock()
            dataset = uvd
            truth_kw = {"truth_disc": true_disc, "truth_spots": spots}
        elif args.dataset:
            dataset = args.dataset
            truth_kw = {}
        else:
            raise SystemExit("disc: give a dataset path, or pass --demo")
        n_rings = (
            args.n_rings if args.n_rings is not None
            else (3 if args.demo else 6)
        )
        reg = args.reg if args.reg is not None else "matern"
        result = run_disc(
            dataset,
            radius_arcsec=args.radius,
            flux_jy=args.flux,
            centre=_parse_pair(args.centre, "--centre"),
            n_rings=n_rings,
            az_oversample=args.az_oversample,
            reg=reg,
            coefficient=coefficient,
            chi2_target=args.chi2_target,
            scale=args.scale,
            nu=args.nu,
            n_iter=args.n_iter,
            refit_disc=not args.no_refit_disc,
            out=args.out,
            fov=args.fov,
            pixel_scale=args.pixel_scale,
            **truth_kw,
        )
        d = result.as_dict()
        print(f"disc products written to {args.out}")
        print(
            f"  disc: F = {d['disc']['flux_jy']:.4g} Jy, "
            f"R = {d['disc']['radius_arcsec']*1e3:.2f} mas, "
            f"centre (dRA, dDec) = ({d['disc']['d_ra_arcsec']:+.4g}\", "
            f"{d['disc']['d_dec_arcsec']:+.4g}\")"
        )
        print(
            f"  chi2/N = {d['chi_squared_reduced']:.3f} "
            f"(disc alone {d['disc_only_chi_squared_reduced']:.3f}); "
            f"{d['n_cells']} polar cells; "
            f"max |dI/I| = {d['max_fractional_perturbation']:.3f}"
        )
        return 0

    if args.command == "demo":
        from .api import run
        from .mock import make_demo_dataset

        # 4800 visibilities: 16.7 data points per model pixel, so the run is in
        # the well-constrained regime real data are, `--criterion auto` takes
        # `structure`, and the residual map comes out white (ratio 1.06). At
        # the generator's default 1200 (4.2 per pixel) auto takes
        # `discrepancy`, and chi^2 = N is then reached by absorbing noise:
        # residual map 0.51 sigma, which looks like -- and is -- overfitting.
        uvd, truth, _, comps = make_demo_dataset(n_vis=4800, point_flux_jy=0.004)
        # the demo shows the tool as configured, point components included:
        # its mock contains one true point source that no pixel grid can hold
        res = run(uvd, fov=3.0, out=args.out, point_sources=True)
        pts = res.products[0].points or []
        truth_pt = comps["points"][0] if comps["points"] else None
        print(f"demo products written to {args.out}")
        if truth_pt:
            print(f"  true point source: {truth_pt['flux']:.4f} Jy at "
                  f"dRA {truth_pt['centre'][0]:+.2f}\", "
                  f"dDec {truth_pt['centre'][1]:+.2f}\"")
        for p in pts:
            print(f"  recovered:         {p.flux:.4f} +- {p.flux_error:.4f} Jy "
                  f"at dRA {p.d_ra:+.2f}\", dDec {p.d_dec:+.2f}\" "
                  f"({p.significance:.0f} sigma)")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
