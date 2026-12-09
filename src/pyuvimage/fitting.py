"""Core forward-modelling machinery built on PyAutoGalaxy.

The model is a freeform source on a uniform rectangular mesh, fitted to the
visibilities by a regularised linear inversion (normal equations
``(F + lam*H) s = D``).  The regularisation strength ``lam`` is chosen by the
Morozov discrepancy principle by default -- the strongest smoothing that
still fits the data to the noise level (chi^2 ~= N) -- so the model can
neither overfit the noise nor be needlessly smooth.  Bayesian-evidence
maximisation is available as an alternative criterion.
"""

from __future__ import annotations

import functools
import gc
import hashlib
import inspect
import logging
import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

import autogalaxy as ag

from .beam import DirtyImager
from .grids import ImageGeometry
from .uvdata import REIM_ASYMMETRY_WARN

logger = logging.getLogger("pyuvimage")

# The DFT is exact but O(n_vis * n_pix); beyond this many visibilities the
# NUFFT (JAX-based) is required for sane runtimes.
DFT_MAX_VIS = 20_000
# The direct DFT builds n_image_pixels x n_vis float64 temporaries, so its cost
# is the *product*, not either factor.
# Found the hard way on the first well-formed real dataset: 5158 visibilities
# (well under DFT_MAX_VIS) on a 30" field at 0.19" resolution is 384400 image
# pixels, and autoarray asked the OS for 14.8 GB.
#
# The first threshold was 2e8, reasoned from a single array being ~1.6 GB.
# That reasoning was wrong: autoarray holds several such temporaries at once,
# so the peak is a few times one array. Two measured points bracket it, both
# on J0116 (5158 visibilities) in a 7 GB container:
#
#   --pixel-scale auto     100x100 grid   5.2e7 elements (0.41 GB)  ran fine
#   --pixel-scale nyquist  168x168 grid   1.46e8 elements (1.17 GB) OOM-killed
#
# So the limit is somewhere between, and 1e8 (~0.8 GB per array) splits them.
# Below it nothing changes; above it `auto` reaches for a NUFFT, and if none
# is installed it warns and uses the DFT anyway -- so erring low costs little.
DFT_MAX_PRODUCT = 1e8

REGULARIZATIONS = ("gibbs", "adaptive", "matern", "gaussian", "exponential", "constant")

# Kernel (Gaussian-process) source priors carry a correlation length; these
# are the schemes for which `scale` is a free hyperparameter.
KERNEL_REGULARIZATIONS = ("matern", "exponential", "gaussian", "adaptive", "gibbs")

# Priors that additionally carry a spatial envelope (see envelope.py).
ENVELOPE_REGULARIZATIONS = ("gaussian",)

# Priors that need a first-pass model to adapt to (two-stage fits).
ADAPTIVE_REGULARIZATIONS = ("adaptive", "gibbs")

# Matern smoothness. nu=0.5 is the (rough) exponential kernel, nu=1.5 is once
# differentiable, nu->inf is a Gaussian. PyAutoLabs fit this with a
# Uniform(0.5, 5.5) prior; we fix it by default and expose it as a knob.
DEFAULT_NU = 1.5

# Hyperparameter search bounds, in log10. PyAutoLabs' shipped priors are
# LogUniform(1e-6, 1e6) on both coefficient and scale; the scale is bounded
# below by the pixel scale and above by the field of view at fit time, since
# values outside that range are meaningless for the image.
#: Where the coefficient search starts, in log10. The lower end is the
#: weakest prior, probed first in every search (the floor check needs it). Both
#: ends were PyAutoLabs' LogUniform(1e-6, 1e6) prior, set for optical/IR
#: imaging; interferometric fits land well above it: fitted coefficients on
#: real data run from 4e3 to 2e11, mostly 1e5-1e10, and the mocks sit at
#: 1e7-3e10 (claude/lambda-search-range.md). Starting at 1e9 saves the +3-dex
#: extension probes on most fits; 1e0 is still >3 decades below the weakest
#: fitted coefficient seen, and the evidence search extends past either end
#: when its best value sits there.
LOG_COEFFICIENT_BOUNDS = (0.0, 9.0)
# ...but the coefficient's meaningful magnitude depends on the data units, so
# the bracket is extended up to here when the shipped range is too narrow.
MAX_LOG_COEFFICIENT = 18.0

#: What the uncertainty products contain (`api.run(uncertainty=...)`,
#: `--uncertainty`):
#:   none        -- no uncertainty map or S/N map (fastest);
#:   statistical -- the posterior width at the fitted prior strength only;
#:   bayesian    -- the posterior marginalised over the prior strength, with
#:                  the evidence as its weight (`SingleFit.bayesian_posterior`).
#: A third mode, statistical + a "prior systematic" (the largest change of the
#: model across a window of admissible strengths), was removed in Oct 2026:
#: the Bayesian mode covered the truth better at every S/N tested, and the
#: window's edges had no calibration (docs/uncertainty.md).
UNCERTAINTY_MODES = ("none", "statistical", "bayesian")

#: The evidence grid of `SingleFit.bayesian_posterior`, in dex about the
#: fitted strength: a coarse pass finds the peak, a fine pass resolves it.
#: The posterior on log10(lambda) is 0.07-0.3 dex wide on the demo series and
#: 0.16 on REBELS-25 (claude/marginal-lambda-and-search-start.md), so 0.1 dex
#: steps resolve it and +-1 dex about the peak holds all its weight.
BAYES_COARSE_SPAN_DEX = 4.0
BAYES_COARSE_STEP_DEX = 0.5
BAYES_FINE_HALF_WIDTH_DEX = 1.0
BAYES_FINE_STEP_DEX = 0.1
#: grid points whose weight is below this fraction of the total are dropped
#: from the marginal covariance (each kept point costs one inverse)
BAYES_MIN_WEIGHT = 1e-6

#: How finely the chi^2 / structure bisections locate the coefficient, in dex.
#: Was 0.02. The data determine the coefficient far less finely than that:
#: MacKay's posterior width on log10(lambda), sqrt(2/gamma)/ln 10, is 0.08 dex
#: at a peak S/N of 300 on the demo and 0.7 dex at 5 (claude/mackay-lambda-
#: test.md), so the last two or three halvings bought nothing but solves. The
#: delivered coefficient is the bracket's midpoint, within half this of the
#: crossing.
BISECTION_TOLERANCE_DEX = 0.1

# chi^2 = N is not always reachable. Positivity raises chi^2, and a mesh has
# only so much freedom, so the *constrained* fit can floor above the target
# while the unconstrained solve reaches it (PJ0116 at 245 GHz: constrained
# floor chi^2/N = 1.024 against a target of 1.0). Bisecting towards a target
# that cannot be met is not a near miss -- every trial reads "still too high",
# so the search walks the coefficient down to its lower bound, switches the
# prior off and overfits. Instead, when the floor is within
# CHI2_UNREACHABLE_FACTOR of the target, aim just above the floor: the
# strongest prior that still fits essentially as well as this model can.
#
# "Essentially as well" has to be measured in units of how well chi^2 is
# determined, not as a fixed percentage. The standard error of chi^2/N is
# sqrt(2/N), so a flat 5% -- which is what this used to be -- means very
# different things at different dataset sizes:
#
#     PJ0116   N =  10,316   5% = 3.6 sigma   (a defensible knee)
#     Ruby     N = 296,954   5% =  19 sigma   (a thousand-fold over-smoothing)
#     9io9     N = 328,524   5% =  20 sigma
#
# On Ruby that let the discrepancy criterion pick a coefficient ~1000x too
# strong while chi^2/N still read 1.069, leaving the whole ring in the
# residual map at 60 sigma. CHI2_FLOOR_SIGMAS multiples of sqrt(2/N) instead:
# on both large datasets k=2 lands within 0.1% of where the independent
# `structure` criterion puts the coefficient (Ruby 1.0233 vs 1.0225,
# 9io9 1.0321 vs 1.0298), which is a strong sign it is the right scale.
#: Smallest relative change in the reconstruction, between regularisation
#: coefficients twelve decades apart, that counts as the prior having any
#: effect at all. Below this the non-negative solver is ignoring it. A working
#: prior changes the model by order 1 across that range -- on Ruby the
#: structure ratio runs 0.228 to 3.51 -- so 1% is far below anything healthy
#: and well above solver noise.
POSITIVITY_PRIOR_RESPONSE = 0.01

CHI2_FLOOR_SIGMAS = 2.0
# Fallback when the sample count is unknown, and a cap so that a very small
# dataset -- where sqrt(2/N) is large -- cannot be given unlimited slack.
CHI2_FLOOR_TOLERANCE = 0.05
CHI2_FLOOR_TOLERANCE_MAX = 0.10
CHI2_UNREACHABLE_FACTOR = 1.3
# How far the constrained fit's chi^2 may sit from the target before the
# coefficient is re-bisected with the constrained solver. Same argument as
# above -- a flat 3% is 11 sigma at N = 3x10^5 -- so it follows sqrt(2/N) too,
# with a small absolute floor so the gate does not chase numerical noise on a
# very large dataset.
CHI2_REBISECT_TOLERANCE = 0.03
CHI2_REBISECT_FLOOR = 0.005

# The residual-structure criterion drives the residual map's rms to exactly
# what white noise of the same total power would give.
STRUCTURE_TARGET = 1.0

CRITERIA = ("discrepancy", "structure", "evidence")

# `--criterion auto` picks between the two chi^2-free-of-charge options on the
# one thing that decides which of them works: how much data there is per model
# parameter.
#
# `structure` is the better criterion wherever it is calibrated -- it drives
# the residual *map* to white, which is what "the fit is done" actually means,
# and on all three real datasets at ratio 1.0 the residual lands at 3.9-5.0
# sigma. But it is only calibrated where the residual map really would be
# white at chi^2 = N, and on a weakly constrained fit it is not: the demo mock
# (400 data points, 144 mesh pixels) sits at ratio 0.49 with chi^2/N = 0.999,
# and driving that to 1 over-smooths to chi^2/N = 1.59.
#
# The two regimes separate cleanly on data per parameter:
#
#     demo mock     2.8:1   discrepancy (structure over-smooths)
#     PJ0116        4.1:1   either -- 3.9 sigma both ways
#     Ruby        439:1     structure (discrepancy 6.3 sigma at ratio 1.43)
#     9io9        486:1     structure
#
# so a threshold of 10 selects `structure` exactly where `discrepancy` fails
# and leaves the small and marginal cases on the faster criterion, where it
# costs nothing.
CRITERION_AUTO_DATA_PER_PARAMETER = 10.0


def resolve_criterion(
    criterion: str, n_data: int | None = None, n_mesh_pixels: int | None = None
) -> str:
    """Turn ``"auto"`` into a concrete criterion; pass anything else through.

    Resolved once, early, so that everything downstream -- including the
    point-source retune, which only fires under `discrepancy` -- sees a
    concrete choice rather than having to re-derive it.
    """
    if criterion != "auto":
        return criterion
    if not n_data or not n_mesh_pixels:
        return "discrepancy"
    per_parameter = float(n_data) / float(n_mesh_pixels)
    if per_parameter >= CRITERION_AUTO_DATA_PER_PARAMETER:
        logger.info(
            "criterion auto -> structure: %.0f data points per model pixel "
            "(%d / %d), comfortably enough for the residual map to be white "
            "at chi^2 = N, and chi^2 is a weak discriminant at this size. "
            "Pass --criterion discrepancy to override.",
            per_parameter, n_data, n_mesh_pixels,
        )
        return "structure"
    logger.info(
        "criterion auto -> discrepancy: only %.1f data points per model pixel "
        "(%d / %d). The structure ratio is not calibrated on a fit this "
        "weakly constrained -- it reads well below 1 even at chi^2 = N -- so "
        "chi^2 is the safer selector here. Pass --criterion structure to "
        "override.",
        per_parameter, n_data, n_mesh_pixels,
    )
    return "discrepancy"

# Brightness-adaptive regularisation: ratio of the smoothing strength in
# bright (inner) vs faint (outer) regions, and the brightness contrast scale.
ADAPT_FLOOR = 1e-2   # prior width in the faintest regions, relative to the peak
#: what the adaptive prior's width follows: "model" -- the first-pass model
#: (default); "soft_snr" -- autoarray's soft S/N transform of the first
#: pass's S/N map (`soft_snr_map_from`), sampled at the mesh points
#: (experimental, branch hilbert-snr; irregular meshes only)
ADAPT_BRIGHTNESS = "model"


def _adaptive_brightness(first, dataset, geometry) -> np.ndarray:
    if ADAPT_BRIGHTNESS == "model" or geometry.mesh is None:
        return np.clip(first.model_mesh_image.ravel(), 0.0, None)
    from scipy.ndimage import map_coordinates
    from autoarray.inversion.mesh.image_mesh.snr_transform import soft_snr_map_from

    from .adaptive_mesh import HILBERT_SNR, snr_map

    snr = snr_map(first.model_image, dataset, geometry.pixel_scale)
    ny, nx = snr.shape
    pts = np.asarray(geometry.mesh.points)
    rows = (ny - 1) / 2.0 - pts[:, 0] / geometry.pixel_scale
    cols = pts[:, 1] / geometry.pixel_scale + (nx - 1) / 2.0
    at = map_coordinates(snr, [rows, cols], order=1, mode="constant", cval=0.0)
    return soft_snr_map_from(at, snr_noise=HILBERT_SNR["snr_noise"],
                             snr_soft=HILBERT_SNR["snr_soft"],
                             soft_power=HILBERT_SNR["soft_power"])


# How strongly the adaptive prior's width tracks brightness, w = b^power.
# 2.0 is the default: measured against p=1 on the extended+compact mock it
# gives the better extended model without overfitting, which is why `adaptive`
# is the default prior.
ADAPT_POWER = 2.0
GIBBS_ELL_FLOOR = 0.25  # shortest correlation length, as a fraction of the beam


def pynufft_available() -> bool:
    try:  # pragma: no cover - environment dependent
        import pynufft  # noqa: F401

        return True
    except Exception:
        return False


_PYNUFFT_CLASS = None

#: Whether the vendored pynufft transformer applies the half-pixel phase ramp
#: that aligns it with `TransformerDFT` (see `pynufft_transformer_class`).
#: On by default; `run(pynufft_shift=False)` / `--no-pynufft-shift` turns it
#: off for comparison with the uncorrected upstream behaviour, in which case
#: everything that passes through the transformer -- dirty images, beam,
#: model visibilities, F and D -- stays self-consistent, and the reconstructed
#: sky sits half a pixel from the DFT/WCS convention in both axes.
PYNUFFT_HALF_PIXEL_SHIFT = True


def pynufft_transformer_class():
    """A pynufft-backed transformer that agrees with `TransformerDFT`.

    Standalone rather than a subclass of autoarray's
    ``TransformerNUFFTPyNUFFT``, for two reasons:

    1. **That class no longer exists upstream.** PyAutoArray PR #475
       (2026.8.23.1) deleted it outright in favour of the JAX-native nufftax
       backend. Subclassing it made autoarray's optional legacy class a hard
       import-time dependency of this whole package, which is how one
       `pip install -U autoarray` produced an AttributeError before pyuvimage
       could even import. Vendoring the ~60 lines (it is MIT-licensed) keeps
       the no-JAX NUFFT path alive on every autoarray version.

    2. **It had a half-pixel bug.** It built ``self.shift`` -- the phase ramp
       aligning the NUFFT grid convention with the DFT's -- and never applied
       it, so it sat half a pixel from `TransformerDFT` in both axes. Measured:
       the discrepancy grows linearly with baseline length exactly as a phase
       error must (9% of the visibility rms at the shortest baselines, 38% at
       the longest), and applying ``shift`` once recovers the DFT to 1e-5. A
       fit built entirely on it still converges -- the offset is shared by the
       mapping matrix and the model -- but the sky lands half a pixel from
       where every DFT-computed product puts it. The vendored copy applies the
       shift in `visibilities_from` and its conjugate in `image_from`, so the
       adjoint identity <Rx, y> == <x, R^T y> is preserved.

    Built lazily so that importing pyuvimage never requires pynufft.
    `tests/test_pynufft_transformer.py` pins the agreement with the DFT, and
    `test_the_jax_nufft_agrees_with_the_dft` (skipped without JAX) asks the
    same question of nufftax.
    """
    global _PYNUFFT_CLASS
    if _PYNUFFT_CLASS is not None:
        return _PYNUFFT_CLASS
    try:  # pragma: no cover - environment dependent
        from pynufft.linalg.nufft_cpu import NUFFT_cpu
    except Exception:
        return None

    from astropy import units

    import autoarray as aa

    class TransformerPyNUFFT(NUFFT_cpu):
        #: marker `transformer_memory_gb` keys on, so it can be recognised
        #: (and tested) without importing pynufft
        pyuvimage_transformer = "pynufft"

        # After autoarray's removed TransformerNUFFTPyNUFFT (MIT licence),
        # with the half-pixel shift applied; see pynufft_transformer_class.

        def __init__(self, uv_wavelengths, real_space_mask, xp=np, **kwargs):
            super().__init__()
            self.uv_wavelengths = np.asarray(uv_wavelengths, dtype=float)
            self.real_space_mask = real_space_mask
            self.grid = aa.Grid2D.from_mask(mask=real_space_mask).in_radians

            # pynufft wants uv in radians per pixel, scaled to [-pi, pi) at
            # the image grid's Nyquist frequency, in (v, u) order
            pixel_rad = self.grid.pixel_scales[0] * units.arcsec.to(units.rad)
            nyquist = 1.0 / (2.0 * pixel_rad)
            om = np.array(
                [
                    self.uv_wavelengths[:, 1] / nyquist * np.pi,
                    self.uv_wavelengths[:, 0] / nyquist * np.pi,
                ]
            ).T
            shape = self.grid.shape_native
            self.plan(om=om, Nd=shape, Kd=(2 * shape[0], 2 * shape[1]), Jd=(6, 6))

            # the half-pixel phase ramp aligning pynufft's grid convention
            # with TransformerDFT's -- or unity, when the module flag turns
            # the correction off
            half_pix = self.grid.pixel_scales[0] / 2.0 * units.arcsec.to(units.rad)
            self.half_pixel_shift = bool(PYNUFFT_HALF_PIXEL_SHIFT)
            self.shift = np.exp(
                -2.0j * np.pi * half_pix
                * (self.uv_wavelengths[:, 1] + self.uv_wavelengths[:, 0])
            ) if self.half_pixel_shift else np.ones(len(self.uv_wavelengths), dtype=complex)

            # What `image_from(use_adjoint_scaling=True)` multiplies by, to put
            # pynufft's internally-normalised adjoint back on the plain
            # mathematical adjoint's scale -- the one TransformerDFT and the
            # nufftax TransformerNUFFT already use. Same expression as
            # autoarray's own `TransformerNUFFTPyNUFFT.adjoint_scaling`.
            self.adjoint_scaling = float(4 * shape[0] * shape[1])

        def visibilities_from(self, image, xp=np):
            vis = self.forward(np.asarray(image.native.array)[::-1, :])
            return ag.Visibilities(visibilities=vis * self.shift)

        def image_from(self, visibilities, use_adjoint_scaling=False, xp=np):
            """Adjoint transform, optionally on the common adjoint scale.

            `use_adjoint_scaling` is **load-bearing here and nowhere else**.
            pynufft's adjoint applies its own internal IFFT normalisation,
            which leaves the result a factor `4 * N_y * N_x` below the plain
            mathematical adjoint that `TransformerDFT` and the nufftax
            `TransformerNUFFT` both return. autoarray's
            `Interferometer.apply_sparse_operator` passes `use_adjoint_scaling
            =True` when it builds the w-tilde operator's dirty image, so that
            `D` is on the same scale as the kernel `W~` regardless of which
            transformer produced it.

            This signature used to end in `**kwargs`, which swallowed the
            argument silently. The result was not a crash but a plausible
            image: `D` came out `4 N_y N_x` too small while `F` did not, so
            the sparse reconstruction had the right morphology at ~1/10000 of
            the right amplitude, the residual map kept 99.99% of the source
            (231 sigma on Ruby), and -- because an `F` that large swamps any
            `H = lambda C^-1` in the search range -- chi^2 was identical to
            eleven significant figures across twelve orders of magnitude of
            `lambda`, so the hyperparameter search had nothing to bisect and
            ran to the ceiling. Never accept this argument into `**kwargs`.
            """
            shifted = np.asarray(visibilities) * np.conj(self.shift)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                image = np.real(self.adjoint(shifted))[::-1, :]
            if use_adjoint_scaling:
                image = image * self.adjoint_scaling
            return aa.Array2D(values=image, mask=self.real_space_mask)

        def transform_mapping_matrix(self, mapping_matrix, xp=np):
            out = np.zeros(
                (self.uv_wavelengths.shape[0], mapping_matrix.shape[1]),
                dtype=complex,
            )
            native_index = (
                self.real_space_mask.derive_indexes.native_for_slim.astype(int)
            )
            shape = self.grid.shape_native
            for j in range(mapping_matrix.shape[1]):
                image_2d = np.zeros(shape, dtype=mapping_matrix.dtype)
                image_2d[native_index[:, 0], native_index[:, 1]] = (
                    mapping_matrix[:, j]
                )
                out[:, j] = self.forward(image_2d[::-1, :]) * self.shift
            return out

    _PYNUFFT_CLASS = TransformerPyNUFFT
    return _PYNUFFT_CLASS


_CHUNKED_NUFFT_CLASS = None


def chunked_nufft_transformer_class():
    """`TransformerNUFFT` with the mapping-matrix transform split into blocks.

    Upstream passes every mesh pixel through one batched `nufft2d2`, and
    nufftax materialises a `n_mesh x n_vis x nspread^2` complex gather buffer
    for it (see `nufftax_gather_gb`). On any real dataset that is tens to
    hundreds of GB, and the process is killed with no traceback -- `Killed: 9`
    and nothing else. autoarray's own `chunk_size` argument caps exactly this
    buffer, but `transform_mapping_matrix` is the one path that ignores it.

    Splitting by mesh pixel is the safe axis: the columns are independent, so
    the blocks concatenate with no accumulation and no change to the result.
    The cost is one nufft2d2 call per block instead of one in total.

    Built lazily, and never used unless the whole-stack call would not fit --
    `nufftax_block_columns` returns the full width whenever it would.
    """
    global _CHUNKED_NUFFT_CLASS
    if _CHUNKED_NUFFT_CLASS is not None:
        return _CHUNKED_NUFFT_CLASS

    class TransformerNUFFTChunked(ag.TransformerNUFFT):
        def transform_mapping_matrix(self, mapping_matrix, xp=np):
            n_src = int(mapping_matrix.shape[1])
            block = nufftax_block_columns(
                int(self.total_visibilities), n_src, eps=self.eps
            )
            if block >= n_src:
                return super().transform_mapping_matrix(mapping_matrix, xp=xp)
            if not getattr(self, "_chunk_reported", False):
                self._chunk_reported = True
                logger.warning(
                    "the JAX NUFFT would need %.0f GB to transform this "
                    "mapping matrix in one batch, so it is being split into "
                    "%d blocks of %d mesh pixel(s) -- correct, but %d times "
                    "the NUFFT calls, on every trial of the hyperparameter "
                    "search. `--transformer pynufft` avoids the batching "
                    "entirely and is the faster path at this size.",
                    nufftax_gather_gb(
                        int(self.total_visibilities), n_src, self.eps
                    ),
                    -(-n_src // block), block, -(-n_src // block),
                )
            parts = [
                super(TransformerNUFFTChunked, self).transform_mapping_matrix(
                    mapping_matrix[:, j : j + block], xp=xp
                )
                for j in range(0, n_src, block)
            ]
            return xp.concatenate(parts, axis=1)

    _CHUNKED_NUFFT_CLASS = TransformerNUFFTChunked
    return _CHUNKED_NUFFT_CLASS


_VIS_CHUNKED_NUFFT_CLASSES: dict[int, type] = {}


def visibility_chunked_nufft_class(chunk_size: int):
    """`TransformerNUFFT` with the *visibility* axis split into `chunk_size`.

    The other chunked class above splits the mapping-matrix transform by mesh
    pixel, which bounds the dense path's batched call but can never get below
    one image's worth -- `n_vis x nspread^2` -- because that is one column.
    On the sparse path the mapping matrix is never transformed at all and the
    single-image forward/adjoint is the only NUFFT that runs, so the mesh axis
    is not there to split. The visibility axis is, and autoarray already
    supports splitting it: `TransformerNUFFT(chunk_size=...)` runs the
    forward and adjoint in `chunk_size` pieces (a `jax.lax.scan` on the JAX
    path), capping the gather buffer at `~2 x chunk_size x nspread^2 x 16 B`
    whatever `n_vis` is. Its own docstring calls this "required for
    visibility counts above ~5M". pyuvimage never set it, so every transform
    ran one-shot and `resolve_transformer` vetoed JAX on the sparse path for
    a buffer that a single keyword would have bounded -- and fell back to
    pynufft, whose plan costs 1440 B/visibility and is the one thing *less*
    affordable at that size.

    `autoarray` instantiates transformers as `cls(uv_wavelengths=...,
    real_space_mask=...)`, so the chunk has to ride in on the class.
    """
    chunk_size = int(chunk_size)
    if chunk_size in _VIS_CHUNKED_NUFFT_CLASSES:
        return _VIS_CHUNKED_NUFFT_CLASSES[chunk_size]

    class TransformerNUFFTVisChunked(ag.TransformerNUFFT):
        pyuvimage_chunk_size = chunk_size

        def __init__(self, *args, chunk_size=None, **kwargs):
            super().__init__(
                *args,
                chunk_size=chunk_size or self.pyuvimage_chunk_size,
                **kwargs,
            )

    TransformerNUFFTVisChunked.__name__ = f"TransformerNUFFTVisChunked{chunk_size}"
    _VIS_CHUNKED_NUFFT_CLASSES[chunk_size] = TransformerNUFFTVisChunked
    return TransformerNUFFTVisChunked


def _require_pynufft():
    cls = pynufft_transformer_class()
    if cls is None:
        raise RuntimeError(
            "--transformer pynufft needs the pynufft package: "
            "`pip install pynufft`."
        )
    return cls


# Peak resident memory of one inversion, per (visibility x mesh pixel).
#
# The inversion builds a transformed mapping matrix of n_vis x n_mesh complex
# entries -- 16 bytes each -- and holds roughly three of them at once (the
# matrix, its real/imaginary split, and the curvature product). Measured on
# Ruby (148,477 visibilities) on the NumPy/pynufft path:
#
#     mesh 16 (256 px)    3.8e7 elements    1.90 GB    50 B/element
#     mesh 24 (576 px)    8.6e7 elements    3.78 GB    44 B/element
#     mesh 32 (1024 px)   1.5e8 elements    OOM >7 GB  (~46 B/element)
#
# so ~44 B/element plus a fixed overhead. This is a floor, not a guarantee:
# JAX holds its own buffers and can need more.
BYTES_PER_MAPPING_ELEMENT = 44
MEMORY_BASE_GB = 0.4

# The *untransformed* mapping matrix -- mesh pixels onto the image grid --
# is a separate float64 array of n_image_pixels x n_mesh_pixels, and it is
# the one thing here that does not scale with n_vis at all.
BYTES_PER_IMAGE_MAPPING_ELEMENT = 8

#: Image pixels per mesh pixel, for `_mesh_that_fits`, which has to guess a
#: mesh before a geometry exists. `oversample=2` is the default and the grid
#: trap is the reason it is not 1 (see docs/design-notes.md).
DEFAULT_PIXELS_PER_MESH = 4

# What one visibility costs just by being *held* through a fit, independent
# of the inversion or the transformer. Counted from the arrays, not measured
# -- the mock generator's own DFT temporaries make a clean measurement of the
# resident delta unreliable, and this is arithmetic rather than a calibration:
#
#     UVData                 uv (2 x f64) + data (c128) + noise (f64)   40
#     UVData.flattened()     copies all three (flatten/concatenate)     40
#     ag.Interferometer      noise cast to complex; data and uv shared  16
#     per likelihood call    model visibilities + residual (c128 each)  32
#     chi^2 temporaries      |r|^2 / sigma^2 as float64                  8
#                                                                      ---
#                                                                      136
#
# On a 5000-visibility dataset that is 0.7 MB and invisible. On a 200-million
# visibility MFS cube it is 27 GB, and it is the reason a fit whose *model* is
# a few hundred pixels was killed on a 24 GB laptop while the memory report
# said the inversion was "independent of the visibilities". The inversion is;
# holding the visibilities is not.
BYTES_PER_VISIBILITY_HELD = 136

# pynufft's plan. `TransformerPyNUFFT` plans with Jd=(6, 6), so pynufft builds
# a CSR interpolation matrix with 36 complex128 entries per visibility
# (16 B value + 4 B column index = 720 B/vis) and keeps its adjoint as a second
# copy: 1440 B/vis, before the plan's own transients. Nothing in the fit is
# more expensive per visibility, and it is what the JAX veto used to fall
# back to for datasets too large for the JAX gather buffer -- i.e. exactly the
# datasets it cannot afford either.
PYNUFFT_PLAN_BYTES_PER_VISIBILITY = 2 * 36 * (16 + 4)


def visibility_storage_gb(n_vis: int) -> float:
    """GB resident just to hold `n_vis` visibilities through a fit."""
    return float(n_vis) * BYTES_PER_VISIBILITY_HELD / 1e9


def pynufft_plan_gb(n_vis: int) -> float:
    """GB pynufft's interpolation matrix and its adjoint occupy."""
    return float(n_vis) * PYNUFFT_PLAN_BYTES_PER_VISIBILITY / 1e9


def estimate_peak_memory_gb(
    n_vis: int, n_mesh_pixels: int, n_image_pixels: int | None = None
) -> float:
    """Rough peak RSS for one inversion, in GB.

    Two terms, and which one dominates is not obvious:

    * **n_vis x n_mesh** -- the transformed mapping matrix, at ~44 B/element.
      This is usually the whole story, and it is why a small field over a
      large dataset can need far more memory than a large field over a small
      one: Ruby at a 26x26 mesh needs ~8x what PJ0116 needs at 50x50, because
      Ruby has 29x the visibilities.
    * **n_image x n_mesh** -- the mapping matrix itself, mesh pixels onto the
      image grid, float64 and independent of n_vis. With `oversample=2` the
      image grid is 4x the mesh, so this term is ~32 x n_mesh^2 bytes: 0.2 GB
      at a 50x50 mesh, invisible next to the first term on any real dataset.

    Leaving the second term out was a real blind spot, not a rounding error.
    It dominates whenever the mesh is fine and the visibilities are few --
    which is exactly the sparse-long-tail case the geometry code warns about.
    A 200-visibility set forced onto a 222x222 mesh by `--pixel-scale nyquist`
    estimated at 1.0 GB and asked NumPy for a 72 GiB array; on Linux that is a
    clean MemoryError and on macOS it is `Killed: 9`, which is precisely the
    outcome `check_memory` exists to prevent.

    `n_image_pixels=None` keeps the old n_vis-only estimate for callers that
    genuinely do not know the image grid.
    """
    elements = float(n_vis) * float(n_mesh_pixels)
    total = MEMORY_BASE_GB + elements * BYTES_PER_MAPPING_ELEMENT / 1e9
    if n_image_pixels:
        total += (
            float(n_image_pixels) * float(n_mesh_pixels)
            * BYTES_PER_IMAGE_MAPPING_ELEMENT / 1e9
        )
    return total


# --------------------------------------------------------------------------
# The nufftax (JAX) path is a different memory regime entirely
# --------------------------------------------------------------------------
#
# `TransformerNUFFT.transform_mapping_matrix` scatters every mesh pixel into
# its own image and passes the whole stack through one batched `nufft2d2`
# call. Inside nufftax the type-2 interpolation materialises its gather
# buffer in full (`core/spread.py::interp_2d_impl`):
#
#     fw_gathered = fw_flat[:, indices_flat].reshape(-1, M, nspread, nspread)
#     c = jnp.sum(fw_gathered * weights_2d[None], axis=(-2, -1))
#
# so the peak is `n_mesh x n_vis x nspread^2` complex128, twice over -- the
# gather and the weighted product are separate arrays, and nufftax is not
# jitted, so nothing fuses them away. autoarray knows about this buffer (its
# `chunk_size` argument exists to cap it) but `transform_mapping_matrix`
# never uses `chunk_size`; only the plain forward/adjoint calls do.
#
# `nspread` follows the requested precision, and autoarray asks for
# `eps=1e-12` by default, which is the widest kernel nufftax will build.
NUFFTAX_DEFAULT_EPS = 1e-12
NUFFTAX_MAX_KERNEL_WIDTH = 16
# Fraction of available memory the gather buffer may occupy before the
# batched call is split (or another transformer preferred).
NUFFTAX_GATHER_BUDGET = 0.25


def nufftax_kernel_width(eps: float = NUFFTAX_DEFAULT_EPS) -> int:
    """`nspread` for a requested precision -- nufftax's own heuristic.

    From `nufftax.core.kernel.compute_kernel_params`: `ceil(log10(1/eps) + 1)`,
    rounded up to even and capped at 16. eps=1e-12 gives 14, so 196 grid taps
    per visibility per mesh pixel; eps=1e-6 gives 8, so 64.
    """
    width = int(math.ceil(math.log10(1.0 / float(eps)) + 1.0))
    width = max(2, min(width, NUFFTAX_MAX_KERNEL_WIDTH))
    return width + 1 if width % 2 else width


def nufftax_gather_gb(
    n_vis: int, n_mesh_pixels: int, eps: float = NUFFTAX_DEFAULT_EPS
) -> float:
    """Peak GB of the batched nufft2d2 gather buffer, in one call.

    This dwarfs everything else in the inversion. Ruby at a 20x20 mesh --
    148,477 visibilities, 400 mesh pixels, the fit whose mapping matrix is a
    harmless 0.5 GB -- needs 186 GB here.
    """
    width = nufftax_kernel_width(eps)
    elements = float(n_mesh_pixels) * float(n_vis) * width * width
    return 2.0 * elements * 16.0 / 1e9


def nufftax_block_columns(
    n_vis: int,
    n_mesh_pixels: int,
    eps: float = NUFFTAX_DEFAULT_EPS,
    available_gb: float | None = None,
) -> int:
    """Mesh pixels per batched nufft2d2 call that keep the gather buffer down.

    Returns `n_mesh_pixels` when the whole stack already fits, so the
    unchunked upstream call is used unchanged wherever it is affordable.
    """
    if available_gb is None:
        available_gb = available_memory_gb()
    if not available_gb or available_gb <= 0:
        return n_mesh_pixels
    per_column = nufftax_gather_gb(n_vis, 1, eps)
    if per_column <= 0:
        return n_mesh_pixels
    budget = NUFFTAX_GATHER_BUDGET * available_gb
    return int(max(1, min(n_mesh_pixels, math.floor(budget / per_column))))


def nufftax_visibility_chunk(
    available_gb: float | None = None, eps: float = NUFFTAX_DEFAULT_EPS
) -> int:
    """Visibilities per NUFFT call that keep one image's gather buffer in budget.

    `NUFFTAX_GATHER_BUDGET` of what is available, over the per-visibility cost
    `2 x nspread^2 x 16 B`. On an 18.8 GB machine at the default precision
    that is ~750,000 visibilities per chunk -- 270 calls for a 200-million
    visibility transform, against one call that would have needed 1268 GB.
    """
    if available_gb is None:
        available_gb = available_memory_gb()
    if not available_gb or available_gb <= 0:
        return 0                        # unknown: leave the call one-shot
    per_vis = nufftax_gather_gb(1, 1, eps) * 1e9
    return int(max(1, math.floor(NUFFTAX_GATHER_BUDGET * available_gb * 1e9 / per_vis)))


def available_memory_gb() -> float | None:
    """Usable memory in GB, or None if it cannot be determined.

    Deliberately best-effort: a wrong number here must never stop a fit that
    would have worked.
    """
    try:  # pragma: no cover - platform dependent
        import psutil

        return float(psutil.virtual_memory().available) / 1e9
    except Exception:
        pass
    try:  # pragma: no cover - Linux
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) * 1024 / 1e9
    except Exception:
        pass
    try:  # pragma: no cover - macOS: vm_stat, which reports pages not bytes
        return _macos_available_gb()
    except Exception:
        pass
    try:  # pragma: no cover - other POSIX: total, not available
        import os

        return (
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
        )
    except Exception:
        return None


def _macos_available_gb() -> float | None:  # pragma: no cover - macOS only
    """Free memory on macOS, from `vm_stat`.

    Without this the POSIX fallback below returns *total* physical memory,
    which on a laptop with a browser open overstates what is free several
    times over -- so `check_memory` says a fit fits, the allocation succeeds
    (macOS overcommits), and the kernel kills the process when the pages are
    touched. `Killed: 9` with no traceback is exactly what that function
    exists to prevent, and on macOS it could not.

    Free + inactive + speculative is the usual reading of "available": macOS
    reclaims inactive pages under pressure, and counting only `free` would
    understate it just as badly in the other direction.
    """
    import re
    import subprocess

    out = subprocess.run(
        ["vm_stat"], capture_output=True, text=True, timeout=5,
    ).stdout
    page = re.search(r"page size of (\d+) bytes", out)
    page_bytes = int(page.group(1)) if page else 4096
    pages = 0
    for name in ("Pages free", "Pages inactive", "Pages speculative"):
        m = re.search(rf"^{name}:\s+(\d+)\.", out, re.MULTILINE)
        if m:
            pages += int(m.group(1))
    return float(pages) * page_bytes / 1e9 if pages else None


def transformer_memory_gb(transformer_cls, n_vis: int, n_mesh_pixels: int) -> float:
    """Extra GB the chosen transformer needs on top of the mapping matrix.

    Two transformers have one worth counting. The nufftax-backed
    `TransformerNUFFT`'s gather buffer is not a correction -- it is usually
    the whole bill -- and chunking bounds it, so the figure follows the block
    size the transform will actually use. pynufft's is its plan: 1440 B per
    visibility whatever the mesh (`PYNUFFT_PLAN_BYTES_PER_VISIBILITY`), which
    is nothing at 5000 visibilities and 290 GB at 200 million.
    """
    if transformer_cls is None:
        return 0.0
    if getattr(transformer_cls, "pyuvimage_transformer", None) == "pynufft":
        return pynufft_plan_gb(n_vis)
    try:
        is_nufftax = issubclass(transformer_cls, ag.TransformerNUFFT)
    except TypeError:
        return 0.0
    if not is_nufftax:
        return 0.0
    if _VIS_CHUNKED_NUFFT_CLASSES and any(
        issubclass(transformer_cls, c) for c in _VIS_CHUNKED_NUFFT_CLASSES.values()
    ):
        # the visibility axis is chunked, so the buffer is the chunk's
        return nufftax_gather_gb(transformer_cls.pyuvimage_chunk_size, 1)
    chunked = _CHUNKED_NUFFT_CLASS is not None and issubclass(
        transformer_cls, _CHUNKED_NUFFT_CLASS
    )
    block = (
        nufftax_block_columns(n_vis, n_mesh_pixels)
        if chunked else n_mesh_pixels
    )
    return nufftax_gather_gb(n_vis, block)


def current_memory_gb() -> float:
    """Resident memory this process is already holding, in GB.

    It belongs in the budget. By the time a fit allocates, the interpreter,
    numpy, autoarray and -- if it is installed -- JAX with its own arena are
    already resident, and on one 8 GB laptop that was around a gigabyte before
    the first mapping matrix existed. Comparing the *allocation* against total
    available memory ignores it and reports a comfortable margin that is not
    there: a fit estimated at 2.1 GB against 6.9 GB available was killed.

    This is the *current* resident set where the platform exposes it
    (`/proc/self/statm` on Linux), not the high-water mark. `ru_maxrss` is the
    peak over the process's lifetime, and after the first-pass fit of an
    adaptive prior has been freed -- which `fit_dataset` does deliberately,
    with a `gc.collect()`, before the second pass allocates -- the peak still
    reads as if it were held. That double-counted the released mapping matrix
    against the budget and refused fits that would have run.

    macOS has no `/proc`, and for a while this fell straight through to
    `ru_maxrss` there -- so on the platform Hannah actually runs on, the
    budget was charged the high-water mark after all, and the test that
    guards against exactly that failed on her machine while passing on Linux.
    `psutil` gives the current RSS where it is installed; failing that, `ps`
    does, at the cost of a subprocess a few times per fit. `ru_maxrss` is the
    last resort only.
    """
    try:  # pragma: no cover - Linux
        with open("/proc/self/statm") as f:
            # fields: size resident shared text lib data dt, in pages
            resident_pages = int(f.read().split()[1])
        import os

        return resident_pages * os.sysconf("SC_PAGE_SIZE") / 1e9
    except Exception:
        pass
    try:  # pragma: no cover - any platform with psutil
        import psutil

        return float(psutil.Process().memory_info().rss) / 1e9
    except Exception:
        pass
    try:  # pragma: no cover - macOS and other BSDs: `ps` reports RSS in kB
        import os
        import subprocess

        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        if out:
            return float(out) * 1024 / 1e9
    except Exception:
        pass
    try:  # pragma: no cover - last resort: the peak, not the present
        import resource

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # ru_maxrss is kB on Linux and bytes on macOS
        return r / 1e9 if r > 1e8 else r / 1e6
    except Exception:
        return 0.0


def per_fit_memory_gb(n_vis: int, n_mesh_pixels: int, n_image_pixels: int | None,
                      transformer_cls=None, inversion: str = "dense") -> float:
    """Peak memory one fit of ``n_vis`` visibilities allocates [GB], resident
    baseline excluded: what `check_memory` estimates, per fit. `parallel`
    sizes its worker count with it."""
    if inversion == "sparse" and n_image_pixels:
        return sparse_peak_memory_gb(
            n_image_pixels, n_mesh_pixels,
            chunk_k=sparse_chunk_k_for_budget(n_image_pixels),
            n_vis=n_vis, transformer_cls=transformer_cls)
    return (estimate_peak_memory_gb(n_vis, n_mesh_pixels, n_image_pixels)
            + transformer_memory_gb(transformer_cls, n_vis, n_mesh_pixels))


def check_memory(
    n_vis: int,
    n_mesh_pixels: int,
    transformer_cls=None,
    n_chan: int | None = None,
    prior_thin: int = 1,
    inversion: str = "dense",
    n_image_pixels: int | None = None,
    kernel_cached: bool = False,
) -> None:
    """Say what the fit will need, and warn before it is killed.

    An OOM kill gives the user nothing -- `Killed: 9` and no traceback -- so
    the useful moment to speak is before the allocation, while a smaller
    --mesh or --fov is still an option.

    ``transformer_cls`` matters more than everything else put together on the
    JAX path: the mapping matrix for Ruby at a 20x20 mesh is 0.5 GB, and the
    batched nufft2d2 that transforms it asks for 186 GB.

    ``n_chan`` reports the cube case honestly. Cube mode fits each channel
    separately, which is cheap, but it first runs one MFS fit over *every*
    channel's visibilities to fix the prior -- and that pass is `n_chan` times
    the size of any single channel. On Ruby CO(7-6) at a 27x27 mesh the
    per-channel fits need 2.9 GB each and the MFS pass needs 20.1 GB, so the
    cube looks unaffordable when only one step of it is.
    """
    held = current_memory_gb()
    if inversion == "sparse":
        # A different regime entirely, and the reason it exists: nothing here
        # scales with n_vis, so the dense estimate would refuse fits that are
        # comfortable. Report what will actually be allocated.
        if n_image_pixels is None:
            return
        chunk_k = sparse_chunk_k_for_budget(n_image_pixels)
        model_only = sparse_peak_memory_gb(
            n_image_pixels, n_mesh_pixels, chunk_k=chunk_k,
            kernel_cached=kernel_cached,
        )
        need = sparse_peak_memory_gb(
            n_image_pixels, n_mesh_pixels, chunk_k=chunk_k,
            kernel_cached=kernel_cached, n_vis=n_vis,
            transformer_cls=transformer_cls,
        ) + held
        data_side = need - held - model_only
        have = available_memory_gb()
        logger.info(
            "sparse inversion: roughly %.1f GB (%.1f GB already resident). "
            "The inversion's own %.1f GB is independent of the %d "
            "visibilities -- the kernel build streams them %d at a time onto "
            "a fixed %d-pixel grid -- but holding them is not: %.1f GB for "
            "the visibility arrays and the transformer's per-visibility state.",
            need, held, model_only, n_vis, chunk_k, n_image_pixels, data_side,
        )
        if n_chan and n_chan > 1:
            # The dense path's cube warning is about one pass over every
            # channel dwarfing the per-channel fits. There is no such pass
            # here: the estimate above is already per channel, and it is the
            # same for every channel because it depends on the image and the
            # mesh, not on how many visibilities the channel holds.
            logger.info(
                "  and the same for each of the %d channels: on the sparse "
                "path the cube costs no more memory than one channel, only "
                "more time. Each channel's kernel streams only its own "
                "visibilities, so the %d builds total one pass over the "
                "dataset.", n_chan, n_chan,
            )
        if have is not None and need > have:
            if data_side > model_only:
                logger.warning(
                    "estimated peak memory (%.1f GB) exceeds what looks "
                    "available (%.1f GB), and it is the data, not the model: "
                    "%.1f GB of it is holding %d visibilities (%.0f B each "
                    "through the dataset, plus the transformer's plan or "
                    "gather buffer). No --mesh or --fov change helps here; "
                    "the levers are fewer visibilities -- average channels or "
                    "time before export -- or a machine with more memory.",
                    need, have, data_side, n_vis,
                    BYTES_PER_VISIBILITY_HELD,
                )
            else:
                logger.warning(
                    "estimated peak memory (%.1f GB) exceeds what looks "
                    "available (%.1f GB). On the sparse path the ceiling is "
                    "the model, not the data: reduce --mesh (F is n_mesh^2) "
                    "or the image size (--fov, --pixel-scale).",
                    need, have,
                )
        return

    def _need(nv):
        return (
            estimate_peak_memory_gb(nv, n_mesh_pixels, n_image_pixels)
            + transformer_memory_gb(transformer_cls, nv, n_mesh_pixels)
        )

    full = _need(n_vis) + held
    per_chan = (
        _need(max(n_vis // n_chan, 1)) + held
        if n_chan and n_chan > 1 else None
    )
    # What the run will actually peak at: in cube mode with a thinned prior
    # pass, nothing ever sees more than one channel's worth at a time.
    need = per_chan if (per_chan is not None and prior_thin > 1) else full
    have = available_memory_gb()
    if have is None:
        logger.info("this fit needs roughly %.1f GB of memory", need)
        return
    logger.info(
        "this fit needs roughly %.1f GB (%.1f GB already resident + %.1f GB "
        "to allocate); about %.1f GB is available",
        need, held, need - held, have,
    )
    if per_chan is not None:
        if prior_thin > 1:
            logger.info(
                "  one channel at a time, all the way through: the shared "
                "prior is fitted on a %d-fold thinned set too. A single pass "
                "over all %d channels would need %.1f GB (--cube-prior mfs).",
                prior_thin, n_chan, full,
            )
        else:
            logger.info(
                "  of which the per-channel fits need about %.1f GB each; "
                "the %.1f GB is the one MFS pass over all %d channels that "
                "fixes the prior", per_chan, full, n_chan,
            )
            if have is not None and full > have >= per_chan:
                logger.warning(
                    "the per-channel fits would fit (%.1f GB) but the MFS "
                    "pass that precedes them would not (%.1f GB against %.1f "
                    "GB available). --cube-prior channel fits the shared "
                    "prior on one channel's worth instead, which is the "
                    "default; a coarser --mesh or --pixel-scale shrinks both.",
                    per_chan, full, have,
                )
    if need > have:
        ratio = (
            float(n_image_pixels) / max(n_mesh_pixels, 1)
            if n_image_pixels else DEFAULT_PIXELS_PER_MESH
        )
        logger.warning(
            "estimated peak memory (%.1f GB) exceeds what looks available "
            "(%.1f GB), so this fit may be killed outright -- an OOM kill "
            "prints nothing useful. Memory scales as n_vis x n_mesh plus "
            "n_image x n_mesh, and --mesh (or a coarser --pixel-scale) is "
            "the lever on both. A mesh of %d per side would fit.",
            need, have, _mesh_that_fits(n_vis, have, ratio),
        )
    elif need > 0.8 * have:
        logger.info(
            "  that is most of the available memory; if it is killed, reduce "
            "--mesh or --fov"
        )


def _mesh_that_fits(
    n_vis: int,
    available_gb: float,
    pixels_per_mesh: float = DEFAULT_PIXELS_PER_MESH,
) -> int:
    """Largest square mesh whose estimate stays under 80% of `available_gb`.

    Both terms of `estimate_peak_memory_gb` are in here, so the advice is not
    self-defeating: the image grid grows with the mesh (`pixels_per_mesh` of
    them per mesh pixel), which makes the cost quadratic in n_mesh, and on a
    fine mesh with few visibilities that term is the binding one. Solving only
    the linear term would recommend a mesh that is still unaffordable.
    """
    budget = max(0.8 * available_gb - MEMORY_BASE_GB, 0.0) * 1e9
    # a.n + b.n^2 = budget, with n the mesh pixel count
    a = BYTES_PER_MAPPING_ELEMENT * max(n_vis, 1)
    b = BYTES_PER_IMAGE_MAPPING_ELEMENT * max(float(pixels_per_mesh), 0.0)
    if b <= 0:
        n_pix = budget / a
    else:
        n_pix = (-a + math.sqrt(a * a + 4.0 * b * budget)) / (2.0 * b)
    return max(int(np.sqrt(max(n_pix, 1.0))), 1)


def jax_available() -> bool:
    """Whether the JAX-native NUFFT (`TransformerNUFFT`) can actually run.

    Both halves are required and they fail independently -- see
    `jax_path_diagnosis` for why that distinction is worth reporting.
    """
    return not jax_path_diagnosis()


def jax_path_diagnosis() -> str | None:
    """Why the JAX NUFFT is unavailable, or None if it is available.

    ``nufftax`` is what `TransformerNUFFT` is actually built on, and since
    PyAutoLens#702 it is **not** part of a default install: JAX itself moved
    into autonerves' base dependencies, while nufftax stayed behind in
    autoarray's ``optional`` extra. So the common case on a freshly built
    environment is a perfectly good JAX and no nufftax -- and the symptom is
    silence, because `_jax_guard` only speaks up when JAX is *broken*.
    Distinguish the two, or the fast path is missing for a reason nothing
    reports.

    The version floor is ours to care about too: nufftax <0.6.1 cannot
    differentiate a batched ``nufft2d2``, and ``transform_mapping_matrix`` --
    the call the inversion makes for every mesh pixel -- relies on it.
    """
    try:  # pragma: no cover - environment dependent
        import jax  # noqa: F401
    except Exception as e:
        return (
            f"JAX cannot be imported ({type(e).__name__}: {e}). See the "
            "startup warning from pyuvimage._jax_guard for how to repair it."
        )
    try:  # pragma: no cover - environment dependent
        import nufftax  # noqa: F401
    except Exception:
        return (
            "JAX works but `nufftax` is not installed, and that is what the "
            "JAX NUFFT is built on. It is deliberately not part of a default "
            "install (it lives in autoarray's `optional` extra), so a fresh "
            "environment usually lacks it. Fix with:\n"
            "      pip install 'nufftax>=0.6.1,<0.7.0'\n"
            "  The 0.6.1 floor matters here: earlier versions cannot "
            "differentiate a batched nufft2d2, which is the call the "
            "inversion makes for every mesh pixel."
        )
    return None


def _jax_nufft_class(n_vis: int, n_mesh_pixels: int | None):
    """`TransformerNUFFT`, chunked if its one-shot gather buffer will not fit.

    The chunked subclass is a no-op wherever the plain call is affordable, so
    this is safe to return unconditionally -- but only return the chunked one
    when we have the mesh size to judge with.
    """
    if not n_mesh_pixels:
        return ag.TransformerNUFFT
    if nufftax_block_columns(n_vis, n_mesh_pixels) >= n_mesh_pixels:
        return ag.TransformerNUFFT
    return chunked_nufft_transformer_class()


def resolve_transformer(
    n_vis: int,
    transformer: str = "auto",
    n_image_pixels: int | None = None,
    n_mesh_pixels: int | None = None,
    inversion: str = "dense",
):
    """Pick the Fourier transform implementation.

    Three quantities decide this, and each one kills a different backend:

    * ``n_image_pixels x n_vis`` -- the direct DFT's float64 temporary. A
      modest number of visibilities on a large field is just as fatal as a
      large number on a small one.
    * ``n_mesh_pixels x n_vis x nspread^2`` -- the JAX/nufftax gather buffer
      in the batched mapping-matrix transform (`nufftax_gather_gb`). This is
      by far the largest of the three and the one nothing upstream guards, so
      when it will not fit we prefer pynufft, whose mapping-matrix transform
      is a per-column loop that never allocates more than one column.
    * everything else -- `estimate_peak_memory_gb`.

    ``n_mesh_pixels`` is optional only so that older callers keep working; pass
    it whenever it is known, or the nufftax check cannot be made.

    ``inversion`` matters because the gather buffer is a **dense-path** cost.
    `InversionInterferometerSparse` never calls `transform_mapping_matrix`: its
    data vector uses the plain mapping matrix, its curvature matrix comes from
    sparse triplets, and the transformer is asked only for the operator's
    dirty image once and one forward transform of the single reconstructed
    image per likelihood call. Those are `n_vis x nspread^2`, not
    `n_mesh x n_vis x nspread^2` -- on 9io9 that is 1.0 GB rather than 1488 GB.
    So on the sparse path the veto below is reasoning about a cost that will
    never be paid, and vetoing on it picks pynufft, whose adjoint then needs
    the `4 N_y N_x` repair that `repair_sparse_dirty_image` exists to apply.
    Skipping it puts us on the pairing upstream actually uses and tests --
    `apply_sparse_operator` with `TransformerNUFFT`.
    """
    if not isinstance(transformer, str):
        return transformer  # already a class: pass it through untouched
    if transformer == "dft":
        return ag.TransformerDFT
    if transformer == "nufft":
        return _jax_nufft_class(n_vis, n_mesh_pixels)
    if transformer == "pynufft":
        return _require_pynufft()
    if transformer != "auto":
        raise ValueError(f"unknown transformer {transformer!r}")

    product = n_vis * (n_image_pixels or 1)
    too_big = n_vis > DFT_MAX_VIS or product > DFT_MAX_PRODUCT
    if not too_big:
        return ag.TransformerDFT
    if jax_available():
        have = available_memory_gb()
        budget = NUFFTAX_GATHER_BUDGET * have if have else None
        if inversion == "sparse":
            # The mapping matrix is never transformed here, so the only NUFFT
            # that runs is the single-image forward/adjoint, whose gather
            # buffer is n_vis x nspread^2. That is bounded by chunking the
            # *visibility* axis, which autoarray supports and pyuvimage used
            # not to ask for -- it vetoed JAX instead and fell back to pynufft,
            # whose plan costs 1440 B/visibility and is the one transformer
            # that cannot afford a large dataset either. Nothing about this
            # choice depends on n_vis any more, which is the sparse path's
            # whole premise.
            one_shot = nufftax_gather_gb(n_vis, 1)
            if budget is None or one_shot <= budget:
                if n_mesh_pixels:
                    logger.info(
                        "the JAX NUFFT transforms one image at a time on the "
                        "sparse path (%.1f GB), not the whole mapping matrix "
                        "(%.0f GB): using it.",
                        one_shot, nufftax_gather_gb(n_vis, n_mesh_pixels),
                    )
                return ag.TransformerNUFFT
            chunk = nufftax_visibility_chunk(have)
            logger.info(
                "the JAX NUFFT would need a %.0f GB gather buffer to transform "
                "one image over all %d visibilities at once, against %.1f GB "
                "available: transforming in %d chunks of %d visibilities "
                "(%.1f GB each) instead. The inversion itself never sees the "
                "visibility count on the sparse path.",
                one_shot, n_vis, have, -(-n_vis // chunk), chunk,
                nufftax_gather_gb(chunk, 1),
            )
            return visibility_chunked_nufft_class(chunk)

        gather = nufftax_gather_gb(n_vis, n_mesh_pixels) if n_mesh_pixels else 0.0
        if budget is None or gather <= budget or not pynufft_available():
            return _jax_nufft_class(n_vis, n_mesh_pixels)
        logger.info(
            "the JAX NUFFT would need a %.0f GB gather buffer to transform "
            "the mapping matrix in one batch (%d mesh pixels x %d "
            "visibilities x a %d-tap kernel), against %.1f GB available: "
            "using the pynufft transformer instead, which loops over mesh "
            "pixels and never holds more than one at a time.",
            gather, n_mesh_pixels, n_vis, nufftax_kernel_width() ** 2, have,
        )
        return pynufft_transformer_class()
    if pynufft_available():
        # No JAX, but pynufft is a pure NumPy/SciPy NUFFT and is the
        # difference between "impossible" and "an hour": on 164k visibilities
        # over a 116x116 image the DFT cannot even allocate its 16.5 GB
        # temporary, while a pynufft transform takes 20 ms.
        logger.info(
            "%d visibilities on a %s-pixel image: using the pynufft "
            "transformer (no JAX installed).", n_vis, n_image_pixels,
        )
        return pynufft_transformer_class()
    if n_vis > DFT_MAX_VIS:
        why = f"{n_vis} visibilities"
    else:
        why = (
            f"{n_vis} visibilities on a {n_image_pixels}-pixel image "
            f"({product / 1e6:.0f}e6 DFT elements, ~{product * 8 / 1e9:.1f} GB "
            "per temporary)"
        )
    diagnosis = jax_path_diagnosis()
    if diagnosis:
        logger.info("the JAX NUFFT is unavailable: %s", diagnosis)
    warnings.warn(
        f"{why} with no NUFFT installed: falling back to the direct DFT, "
        "which will be slow and may run out of memory. `pip install pynufft` "
        "is the quickest fix and needs no JAX; pyuvimage[jax] is the fast "
        "path where JAX wheels exist. Reducing --fov also helps.",
        stacklevel=2,
    )
    return ag.TransformerDFT


# --------------------------------------------------------------------------
# The sparse (w-tilde) inversion: memory that does not scale with n_vis
# --------------------------------------------------------------------------
#
# The dense inversion builds an `n_vis x n_mesh` transformed mapping matrix
# and then throws it away, so peak memory scales with the number of
# visibilities: 21.6 GB for Ruby CO(7-6) at a 28x28 mesh, to produce an `F`
# that is 4.9 MB. CASA never does this -- tclean accumulates visibilities into
# a fixed-size uv grid and FFTs once, so its memory is set by the image.
#
# autoarray ships the equivalent for a regularised inversion. A
# translation-invariant kernel `W~` is accumulated over the visibilities in
# chunks -- shape (2 Ny, 2 Nx), sub-megabyte on every dataset we have -- and
# `F = A^T W~ A` is then assembled from sparse mapping triplets, a batch of
# source-pixel columns at a time, with no dense matrix anywhere.
#
# Verified against the dense path, 31 Aug 2026:
#
#     max|dense - sparse| / peak = 3e-08
#
# on `mock.make_sparse_test_dataset()` (8000 visibilities, 20x20 mesh, matern,
# coefficient 1e2 -- chosen because it moves the model 57% from unregularised,
# so this is not two nulled models agreeing). Run it with
# `scripts/compare_inversions.py --mock`.
#
# What that covers: the w-tilde algebra itself, on the **TransformerDFT** path
# that `auto` picks at this size. What it does not: the pynufft path, where
# `apply_sparse_operator` builds the operator's dirty image without adjoint
# scaling and `repair_sparse_dirty_image` has to correct a factor of
# 4 N_y N_x. That correction is exercised on Ruby and produces a healthy fit,
# but has not been compared against dense head-to-head.
#
# An earlier version of this comment claimed "identical to eight significant
# figures, ~85x faster" from a probe run at a coefficient of 1e8 -- above the
# search range, nulling the model on both paths, comparing two near-zero
# reconstructions. That claim was withdrawn and this one replaces it.
SPARSE_CHUNK_K = 4096       # visibilities per chunk while building W~
SPARSE_BATCH_SIZE = 128     # source-pixel columns per batch while assembling F
SPARSE_KERNEL_SUFFIX = ".wtilde.npy"
SPARSE_CHUNK_K_MIN = 64
# Concurrent (Ny, Nx, chunk_k) float64 temporaries inside the kernel build.
# `accum_from_corner_np` evaluates
#     phase = dx[..., None] * ku[k0:k1] + dy[..., None] * kv[k0:k1]
#     acc  += np.sum(np.cos(phase) * w[k0:k1], axis=2)
# which is two temporaries for `phase` (the product, then the sum), `cos(phase)`
# while `phase` is still referenced, and the weighted product. Four is the
# honest ceiling; numpy frees some of them earlier.
SPARSE_KERNEL_BUILD_ARRAYS = 4
# Concurrent (batch, 2Ny, 2Nx) complex128 temporaries in `apply_operator`:
# F_pad, Fhat, Ghat, G_pad.
SPARSE_OPERATOR_BATCH_ARRAYS = 4


#: the share of available memory the F-assembly batches may take
SPARSE_BATCH_MEMORY_SHARE = 0.25


def sparse_batch_size_for(n_image_pixels: int, available_gb: float | None = None) -> int:
    """Columns per batch while F is assembled, sized to memory.

    Each column in flight holds `SPARSE_OPERATOR_BATCH_ARRAYS` padded
    (2Ny, 2Nx) complex images: 9.4 MB apiece at a 384 x 384 image, so the
    default 128 columns are ~5 GB -- more than the whole fit needs otherwise,
    and more than a 7 GB machine has. Shrunk to `SPARSE_BATCH_MEMORY_SHARE` of
    what is available (never below 8); the batch costs only time.
    """
    per_column_gb = SPARSE_OPERATOR_BATCH_ARRAYS * 4.0 * float(n_image_pixels) * 16.0 / 1e9
    have = available_memory_gb() if available_gb is None else available_gb
    if have is None:
        return SPARSE_BATCH_SIZE
    fits = int(SPARSE_BATCH_MEMORY_SHARE * have / per_column_gb)
    return int(max(8, min(SPARSE_BATCH_SIZE, fits)))


def sparse_kernel_build_gb(n_image_pixels: int, chunk_k: int = SPARSE_CHUNK_K) -> float:
    """Peak GB of the one-off W~ kernel build.

    This is the whole point of the sparse path, so read the scaling carefully:
    **n_image_pixels x chunk_k**. The visibility count is not in it. The build
    streams the data in chunks of `chunk_k` and accumulates into a fixed
    (2Ny, 2Nx) array, exactly as tclean streams visibilities onto a fixed uv
    grid -- so a dataset ten times larger costs ten times the *time* and not
    one byte more memory, and `chunk_k` trades the two against each other.
    """
    return (
        SPARSE_KERNEL_BUILD_ARRAYS
        * float(n_image_pixels) * float(chunk_k) * 8.0 / 1e9
    )


def sparse_peak_memory_gb(
    n_image_pixels: int,
    n_mesh_pixels: int,
    chunk_k: int = SPARSE_CHUNK_K,
    batch_size: int | None = None,
    kernel_cached: bool = False,
    n_vis: int = 0,
    transformer_cls=None,
) -> float:
    """Rough peak RSS for one sparse inversion, in GB.

    Three terms belong to the *inversion*, and none of them involves n_vis:

    * the kernel build, `n_image x chunk_k` (skipped when a cached kernel is
      reused, which is why `--kernel-cache` is worth having);
    * the operator itself, a (2Ny, 2Nx) kernel and its FFT, plus the
      `batch_size` columns in flight while F is assembled;
    * F and the regularisation matrix, `n_mesh^2` each, plus the solver's copy.

    Two more belong to the *dataset*, and they scale with nothing else:

    * holding the visibilities at all -- `BYTES_PER_VISIBILITY_HELD`, 136 B
      each through the UVData, its flattened copy, autoarray's dataset and
      the per-likelihood model and residual vectors;
    * the transformer's own per-visibility state, if it has one: pynufft's
      plan is 1440 B/visibility, a chunked JAX NUFFT's gather buffer is one
      chunk's worth.

    This function used to have only the first three and to say so -- "none of
    which involves n_vis" -- which was true of the inversion and false of the
    fit. On a 200-million visibility MFS cube the model terms come to under a
    gigabyte and the data terms to 27 GB, and the memory report told the user
    the fit was "independent of the visibilities" as the kernel killed it. The
    sparse path moves the *inversion's* ceiling off the data and onto the
    model; the data still have to be somewhere.

    `n_vis=0` reproduces the model-only figure, for callers that only want to
    compare meshes.
    """
    if batch_size is None:          # as `stub_dataset_from_terms` will size it
        batch_size = sparse_batch_size_for(n_image_pixels)
    kernel = 0.0 if kernel_cached else sparse_kernel_build_gb(n_image_pixels, chunk_k)
    operator = (
        4.0 * float(n_image_pixels) * (8.0 + 16.0)              # W~ and Khat
        + SPARSE_OPERATOR_BATCH_ARRAYS
        * float(batch_size) * 4.0 * float(n_image_pixels) * 16.0  # padded FFTs
    ) / 1e9
    curvature = 3.0 * float(n_mesh_pixels) ** 2 * 8.0 / 1e9
    data = visibility_storage_gb(n_vis) if n_vis else 0.0
    transformer = (
        transformer_memory_gb(transformer_cls, n_vis, 1) if n_vis else 0.0
    )
    return MEMORY_BASE_GB + kernel + operator + curvature + data + transformer


def sparse_chunk_k_for_budget(
    n_image_pixels: int,
    available_gb: float | None = None,
    chunk_k: int = SPARSE_CHUNK_K,
    budget: float = 0.25,
) -> int:
    """Shrink `chunk_k` until the kernel build fits in `budget` of memory.

    A knob that tunes itself. `chunk_k` costs only time, so there is no reason
    to make the user discover it: pick the largest chunk that fits and say so
    in the log if it had to come down.
    """
    if available_gb is None:
        available_gb = available_memory_gb()
    if available_gb is None or available_gb <= 0:
        return int(chunk_k)
    allowance = budget * available_gb * 1e9 / (
        SPARSE_KERNEL_BUILD_ARRAYS * 8.0 * max(float(n_image_pixels), 1.0)
    )
    return int(max(SPARSE_CHUNK_K_MIN, min(float(chunk_k), math.floor(allowance))))


#: Visibility count at or above which `--inversion auto` prefers the sparse
#: w-tilde path. Below it the dense mapping matrix is small, already fast, and
#: the one path with a long track record; above it the dense build is what
#: costs the memory, and the sparse operator's cost stops depending on the
#: data at all.
SPARSE_AUTO_MIN_VISIBILITIES = 5000

# A re/im noise asymmetry is deliberately *not* a condition here any more.
#
# The W~ reduction assumes sigma_re == sigma_im, and `api.run` satisfies it by
# pooling the two in quadrature. Thermal noise has them equal by construction,
# so an ordinary measured difference is scatter in the estimator and pooling is
# the better estimate of both -- twice the sample size, total variance
# unchanged. That covered the everyday case, but the threshold above which
# `auto` refused sparse outright kept moving (5% -> 25%) as real datasets came
# in above whatever line was drawn, and each move silently changed which path a
# user's fit took. A wrong guess in that direction is expensive and invisible:
# the fit falls back to the dense mapping matrix, which on a large dataset is
# tens of GB and hours, and the log line explaining why scrolls past.
#
# So the asymmetry now only changes what is *said*. `api.run` pools either way
# and warns above `uvdata.REIM_ASYMMETRY_WARN`, where the difference is more
# than the estimator's own scatter usually explains -- naming the assumption,
# what pooling does to it, and `--inversion dense` as the path that makes no
# such assumption. The user decides; nothing is decided quietly for them.


def resolve_inversion(
    inversion: str,
    n_vis: int,
    point_sources=False,
    transformer_cls=None,
    noise=None,
) -> str:
    """Turn `auto` into `dense` or `sparse`, and say why.

    `auto` prefers sparse on anything big enough for the dense mapping matrix
    to be the thing that costs -- but only when sparse can actually deliver
    the same answer. Every condition below is a case where dense is either
    faster, better conditioned, or the only one that works, and an explicit
    `--inversion sparse` still raises rather than falling back, because a user
    who asked for it by name wants to know it could not be given.

    `noise` is accepted and ignored. It used to veto sparse when sigma_re and
    sigma_im disagreed by more than a threshold; that is now a warning from
    `api.run`, which pools them either way -- see the note above this function.
    The parameter stays so that call sites passing the post-recentring noise
    map keep working, and so this paragraph is where anyone looking for the
    old behaviour lands.
    """
    if inversion not in ("auto", "dense", "sparse"):
        raise ValueError(
            f"unknown inversion {inversion!r}: 'auto', 'dense' or 'sparse'"
        )
    if inversion != "auto":
        return inversion

    def _dense(why):
        logger.info("inversion auto -> dense: %s", why)
        return "dense"

    if n_vis < SPARSE_AUTO_MIN_VISIBILITIES:
        return _dense(
            f"only {n_vis} visibilities, below the {SPARSE_AUTO_MIN_VISIBILITIES} "
            "at which the w-tilde path starts to pay for its kernel build. "
            "Pass --inversion sparse to use it anyway"
        )
    reason = sparse_inversion_diagnosis()
    if reason is not None:
        return _dense(reason)
    if transformer_cls is not None:
        try:
            assert_adjoint_scale_consistent(transformer_cls)
        except Exception as e:
            return _dense(f"the transformer is not scale-consistent ({e})")
    logger.info(
        "inversion auto -> sparse: %d visibilities, above the %d at which the "
        "dense n_vis x n_mesh mapping matrix is the dominant cost. The "
        "w-tilde path's cost does not scale with the data at all. Pass "
        "--inversion dense to force the mapping-matrix path.",
        n_vis, SPARSE_AUTO_MIN_VISIBILITIES,
    )
    return "sparse"


def sparse_inversion_diagnosis() -> str | None:
    """Why the sparse inversion is unavailable, or None if it can run."""
    if not hasattr(ag.Interferometer, "apply_sparse_operator"):
        return (
            "this autoarray has no `Interferometer.apply_sparse_operator`; "
            "the sparse inversion needs a version that ships the w-tilde path."
        )
    diagnosis = jax_path_diagnosis()
    if diagnosis is not None and "nufftax" not in diagnosis:
        # nufftax is the NUFFT's problem, not the sparse operator's -- the
        # sparse path only needs jax.numpy
        return f"the sparse inversion needs JAX: {diagnosis}"
    try:  # pragma: no cover - environment dependent
        import jax.numpy  # noqa: F401
    except Exception as e:
        return (
            f"the sparse inversion needs JAX ({type(e).__name__}: {e}). "
            "`--inversion dense` is the fallback and needs nothing."
        )
    return None


def sparse_kernel_key(uv_wavelengths, noise, geometry) -> str:
    """A short hash identifying the (uv coverage, noise, geometry) a W~ kernel
    belongs to.

    Everything that changes the kernel is in it. The noise matters because the
    kernel is inverse-variance weighted -- and recentring the field pools the
    real and imaginary sigmas, so a recentred dataset needs its own kernel even
    though its uv coordinates are unchanged.
    """
    h = hashlib.blake2b(digest_size=8)
    for a in (np.ascontiguousarray(np.asarray(uv_wavelengths, dtype=np.float64)),
              np.ascontiguousarray(np.asarray(noise, dtype=np.complex128))):
        h.update(a.tobytes())
    h.update(
        f"{geometry.shape_native}|{geometry.pixel_scale!r}|"
        f"{geometry.mesh_shape}".encode()
    )
    return h.hexdigest()


def sparse_kernel_cache_path(cache_dir, key: str):
    """Where a W~ kernel for `key` lives, or None if caching is off."""
    if cache_dir is None:
        return None
    from pathlib import Path

    return Path(cache_dir) / f"pyuvimage-{key}{SPARSE_KERNEL_SUFFIX}"


def adjoint_image(transformer, visibilities):
    """`image_from`, on the plain mathematical adjoint's scale.

    `use_adjoint_scaling` is passed only when the transformer accepts it,
    because autoarray removed the argument from its own transformers in
    2026.8.29.1 -- `TransformerDFT.image_from()` there raises TypeError on it,
    and `apply_sparse_operator` no longer passes it either. That removal is
    consistent rather than careless: the flag was always a no-op for
    `TransformerDFT` and the nufftax `TransformerNUFFT`, whose adjoints are
    already the plain mathematical one.

    It is *not* a no-op for a pynufft-backed transformer, whose internal IFFT
    normalisation leaves its raw adjoint a factor `4 N_y N_x` low -- which is
    why ours still accepts it and why `assert_adjoint_scale_consistent`
    measures the result against the DFT rather than trusting any of this.
    """
    if _image_from_accepts_adjoint_scaling(type(transformer)):
        return transformer.image_from(
            visibilities=visibilities, use_adjoint_scaling=True)
    return transformer.image_from(visibilities=visibilities)


@functools.lru_cache(maxsize=None)
def _image_from_accepts_adjoint_scaling(transformer_cls) -> bool:
    """Whether `transformer_cls.image_from` takes `use_adjoint_scaling`.

    Resolved once per class: `adjoint_image` is called for every dirty image
    the structure criterion makes, and `inspect.signature` is not free.
    """
    import inspect

    try:
        return "use_adjoint_scaling" in inspect.signature(
            transformer_cls.image_from).parameters
    except (TypeError, ValueError, AttributeError):  # pragma: no cover
        return False


def assert_adjoint_scale_consistent(
    transformer_cls, n_pix: int = 16, tolerance: float = 1e-2
) -> None:
    """Check a transformer's adjoint is on the scale the w-tilde kernel assumes.

    `apply_sparse_operator` builds `D` from
    `transformer.image_from(..., use_adjoint_scaling=True)` while `W~` is
    accumulated directly from `1/sigma^2`. If the transformer ignores that
    argument, `D` and `F` end up on different scales and the reconstruction
    comes out uniformly too small -- with the right morphology, a plausible
    log-evidence, and no error anywhere. That is exactly what happened on
    Ruby: a 231 sigma residual and a chi^2 that did not move across twelve
    orders of magnitude of `lambda`.

    So check it, on a tiny synthetic problem where `TransformerDFT` is the
    reference. Milliseconds, and it makes the failure loud.

    `tolerance` is deliberately loose. A NUFFT is an approximation and its
    error grows as the grid shrinks -- on a 16x16 probe it is ~1e-5, on an 8x8
    one ~2e-3 -- while the failure this guards against is a factor of
    `4 * N_y * N_x`, i.e. a relative error of order 1. Four orders of magnitude
    separate the two, so there is no need to sit close to the noise floor.
    """
    mask = ag.Mask2D.all_false(shape_native=(n_pix, n_pix), pixel_scales=0.1)
    rng = np.random.default_rng(0)
    pixel_rad = 0.1 * math.pi / (180 * 3600)
    nyquist = 1.0 / (2.0 * pixel_rad)
    uv = rng.uniform(-0.4 * nyquist, 0.4 * nyquist, size=(64, 2))
    vis = ag.Visibilities(
        visibilities=rng.normal(size=64) + 1j * rng.normal(size=64)
    )

    reference = np.asarray(
        adjoint_image(
            ag.TransformerDFT(uv_wavelengths=uv, real_space_mask=mask), vis
        ).native
    )
    got = np.asarray(
        adjoint_image(
            transformer_cls(uv_wavelengths=uv, real_space_mask=mask), vis
        ).native
    )

    scale = np.abs(reference).max()
    error = np.abs(got - reference).max() / scale
    if error < tolerance:
        return

    ratio = np.median(
        reference[np.abs(got) > 0] / got[np.abs(got) > 0]
    ) if np.any(np.abs(got) > 0) else float("nan")
    raise RuntimeError(
        f"{transformer_cls.__name__}.image_from does not honour "
        f"use_adjoint_scaling: its adjoint sits a factor ~{ratio:.4g} off "
        f"TransformerDFT's (relative error {error:.2e}). The sparse "
        "inversion builds its data vector through this call, so the "
        "reconstruction would come out uniformly mis-scaled with no other "
        "symptom. Fix the transformer, or use --inversion dense."
    )


#: Build the w-tilde kernel through JAX when autoarray offers it.
#:
#: The kernel build streams every visibility onto the (2Ny, 2Nx) grid and is
#: the one sparse-path step whose cost scales with the data: on Ruby (148k
#: visibilities) it is minutes on NumPy. autoarray's
#: `psf_precision_operator_from(use_jax=...)` runs the same accumulation
#: through jax.numpy, and the sparse path already requires JAX
#: (`sparse_inversion_diagnosis`), so there is no environment in which the
#: NumPy build is available and the JAX one is not. It was nevertheless being
#: called with `use_jax=False`. The JAX build could not be timed here -- this
#: container has no JAX -- so the speedup is to be measured on Ruby; if the
#: JAX build raises for any reason, `with_sparse_operator` logs the error and
#: falls back to the NumPy build, so the flag can never cost a fit.
SPARSE_KERNEL_USE_JAX = True


def with_sparse_operator(
    dataset,
    uv_wavelengths=None,
    noise=None,
    geometry=None,
    cache_dir=None,
    chunk_k: int | None = None,
    batch_size: int | None = None,
    reuse_cache: bool = True,
):
    """Attach the w-tilde operator, building or reusing its kernel.

    `reuse_cache=False` rebuilds the kernel even when one is cached under
    this key, and replaces it.

    The kernel depends only on the uv coverage, the noise and the geometry --
    never on the data values or the source prior -- so it is the one expensive
    invariant of a run and is cached on disk, the way CASA caches its
    convolution functions in `cfcache`.

    ``uv_wavelengths`` and ``noise`` are read from the dataset when not given.
    They are only ever used to *name* the cache entry, while the kernel itself
    is built from the dataset's own arrays -- so a caller who passes a pair
    that is not what the dataset holds would cache a kernel under the wrong
    key and reuse the wrong kernel next time. A shape mismatch is refused; a
    value mismatch (a pooled noise map passed alongside an unpooled dataset,
    say) is warned about, since the kernel that is built is still the right
    one for this fit.
    """
    reason = sparse_inversion_diagnosis()
    if reason is not None:
        raise RuntimeError(reason)
    if geometry is None:
        raise TypeError("with_sparse_operator needs the ImageGeometry")
    dataset_uv = np.asarray(dataset.uv_wavelengths, dtype=float)
    dataset_noise = np.asarray(dataset.noise_map, dtype=complex)
    if uv_wavelengths is None:
        uv_wavelengths = dataset_uv
    if noise is None:
        noise = dataset_noise
    for name, given, held in (
        ("uv_wavelengths", np.asarray(uv_wavelengths), dataset_uv),
        ("noise", np.asarray(noise), dataset_noise),
    ):
        if given.shape != held.shape:
            raise ValueError(
                f"{name} has shape {given.shape} but the dataset holds "
                f"{held.shape}: the kernel would be cached under a key for "
                "data this fit is not using"
            )
        if not np.allclose(given, held, rtol=1e-6, atol=0.0):
            logger.warning(
                "the %s passed to with_sparse_operator differs from the "
                "dataset's own; the kernel is built from the dataset and is "
                "correct for this fit, but it is cached under a key derived "
                "from the values given", name,
            )
    assert_adjoint_scale_consistent(type(dataset.transformer))
    warn_on_reim_asymmetry(noise)
    warn_on_single_precision()

    key = sparse_kernel_key(uv_wavelengths, noise, geometry)
    path = sparse_kernel_cache_path(cache_dir, key)
    kernel = None
    if reuse_cache and path is not None and path.exists():
        try:
            kernel = np.load(path)
            logger.info("reusing the cached w-tilde kernel %s", path.name)
        except Exception as e:  # a corrupt cache must never stop a fit
            logger.warning("could not read %s (%s); rebuilding", path, e)
            kernel = None

    if kernel is None:
        n_image_pixels = int(np.prod(geometry.shape_native))
        if chunk_k is None:
            chunk_k = sparse_chunk_k_for_budget(n_image_pixels)
            if chunk_k < SPARSE_CHUNK_K:
                logger.info(
                    "streaming %d visibilities at a time rather than %d to "
                    "keep the kernel build under %.1f GB",
                    chunk_k, SPARSE_CHUNK_K,
                    sparse_kernel_build_gb(n_image_pixels, chunk_k),
                )
        t = time.time()
        logger.info(
            "building the w-tilde kernel (one pass over %d visibilities; this "
            "is the only step whose cost scales with the data)",
            len(np.asarray(uv_wavelengths)),
        )
        kernel = np.asarray(_build_sparse_kernel(dataset, chunk_k))
        logger.info(
            "  kernel %s, %.2f MB, %.1f s", kernel.shape, kernel.nbytes / 1e6,
            time.time() - t,
        )
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, kernel)
                logger.info("  cached as %s; a re-fit of this field reuses it",
                            path.name)
            except Exception as e:
                logger.warning("could not cache the kernel at %s (%s)", path, e)

    if batch_size is None:
        batch_size = sparse_batch_size_for(int(np.prod(kernel.shape)) // 4)
    sparse = dataset.apply_sparse_operator(
        nufft_precision_operator=kernel, batch_size=batch_size
    )
    return repair_sparse_dirty_image(sparse, dataset)


def _build_sparse_kernel(dataset, chunk_k: int):
    """One pass over the visibilities, through JAX where autoarray allows it.

    `use_jax` is passed only when this autoarray's `psf_precision_operator_from`
    accepts it (the signature is checked at call time, as with
    `use_adjoint_scaling` elsewhere), and a failure inside the JAX build is
    logged and retried on NumPy rather than allowed to stop the fit -- see
    `SPARSE_KERNEL_USE_JAX`.
    """
    build = dataset.psf_precision_operator_from
    try:
        accepts_use_jax = "use_jax" in inspect.signature(build).parameters
    except (TypeError, ValueError):  # pragma: no cover - exotic callables
        accepts_use_jax = False
    if SPARSE_KERNEL_USE_JAX and accepts_use_jax:
        try:
            return build(chunk_k=chunk_k, use_jax=True)
        except Exception as e:  # pragma: no cover - needs JAX to reach
            logger.warning(
                "the JAX build of the w-tilde kernel failed (%s: %s); "
                "building it on NumPy instead, which is slower but gives the "
                "same kernel", type(e).__name__, e,
            )
    return build(chunk_k=chunk_k)


#: Median re/im noise asymmetry above which the sparse path is worth a word.
#:
#: This used to be a separate, much tighter line (2%) than the one `api.run`
#: draws when it pools the two sigmas (`uvdata.REIM_ASYMMETRY_WARN`, 25%), so
#: the same dataset could be told its noise was fine by one message and
#: inconsistent by the next. Ruby unrecentred reads 9%: estimator scatter, not
#: physics, and below what pooling is expected to absorb. One definition of
#: "more than scatter" now, owned by `uvdata`; this name is kept for the
#: callers and tests that import it.
SPARSE_REIM_ASYMMETRY_WARN = REIM_ASYMMETRY_WARN


def _reconstruction_of(result) -> np.ndarray:
    """The mesh reconstruction of a framework fit or of a `Trial`."""
    if hasattr(result, "reconstruction"):
        return np.asarray(result.reconstruction, dtype=float)
    return np.asarray(result.inversion.reconstruction, dtype=float)


def _model_response(fit_fn, weak_coefficient, strong_coefficient):
    """Relative change in the reconstruction between two prior strengths.

    ``fit_fn(coefficient)`` may return a framework fit or a `Trial` -- either
    way the reconstruction is what is compared. None when either solve cannot
    be made or the models are not comparable -- an unknown response must never
    be read as "no response", or a solver failure would masquerade as the
    pathology and switch positivity off.
    """
    models = []
    for coefficient in (weak_coefficient, strong_coefficient):
        try:
            result = fit_fn(coefficient)
            models.append(_reconstruction_of(result))
            del result
        except Exception:
            return None
    return _relative_change(*models)


def _relative_change(weak, strong):
    """|strong - weak| / |weak|, or None where that is not a number."""
    if weak is None or strong is None:
        return None
    weak = np.asarray(weak, dtype=float)
    strong = np.asarray(strong, dtype=float)
    if weak.shape != strong.shape:
        return None
    scale = float(np.linalg.norm(weak))
    if scale <= 0:
        return None
    return float(np.linalg.norm(strong - weak)) / scale


def warn_on_single_precision() -> bool | None:
    """Say so if JAX is in 32-bit mode, which silently halves the solve.

    `pyuvimage/__init__.py` sets `JAX_ENABLE_X64` before JAX is imported, so
    this normally passes. It can still fail: a caller who imported JAX first
    gets whatever they configured, and by then the environment variable is
    too late.

    The consequence is not subtle once you know to look for it -- the sparse
    curvature matrix, its regularised copy and the solve all drop to float32,
    roughly seven decimal digits for a matrix whose condition number is not
    small -- but nothing announces it except three UserWarnings from deep
    inside autoarray about a requested float64 being "truncated to float32".
    """
    from ._jax_guard import jax_double_precision_active

    active = jax_double_precision_active()
    if active is False:
        logger.warning(
            "JAX is in 32-bit mode, so the sparse curvature matrix and its "
            "solve will be built in float32 -- about seven decimal digits, "
            "against the dense path's sixteen. Set JAX_ENABLE_X64=True "
            "before importing JAX (importing pyuvimage first does this for "
            "you), or expect the two paths to agree only to ~1e-7 at best."
        )
    return active


def warn_on_reim_asymmetry(noise) -> float:
    """Say so when sigma_re != sigma_im, which the w-tilde reduction assumes.

    The asymmetry is not symmetric in its effects, so to speak: `W~` is
    accumulated from `noise_map_real` **alone**

        nufft_precision_operator_from(noise_map_real=self.noise_map.array.real, ...)

    while the data vector's dirty image weights the two parts separately

        data.real * noise.real**-2 + 1j * data.imag * noise.imag**-2

    so `F` and `D` are built on different weightings whenever the sigmas
    differ, and the solution of `(F + H)s = D` is correspondingly off.
    autoarray confirms this degrades agreement with the dense path on the
    sparse route generally, not merely for particular blocks.

    Pooling the two in quadrature is both the fix and, by the argument in
    `uvdata._report_reim_asymmetry`, the better noise estimate anyway -- twice
    the sample size, total variance unchanged. `api.run` does it for every
    sparse fit (`uvdata.with_pooled_noise`) and `--image-centre` does it for
    every recentred one, so this warning is for direct callers of
    `with_sparse_operator` -- scripts and tests -- which are the only route
    left that can reach the kernel build on an unpooled noise map.
    """
    from .uvdata import reim_asymmetry

    asymmetry = reim_asymmetry(noise)
    if asymmetry > SPARSE_REIM_ASYMMETRY_WARN:
        logger.warning(
            "sigma_re and sigma_im differ by %.1f%% (median), and the "
            "w-tilde reduction assumes they are equal: it builds the "
            "curvature matrix from sigma_re alone while the data vector "
            "weights the two separately, so the sparse and dense paths will "
            "not agree to better than about that. Pooling them in quadrature "
            "removes the discrepancy and is the better noise estimate in any "
            "case (`uvdata.with_pooled_noise`, which `api.run` applies to "
            "every sparse fit); --inversion dense is unaffected either way.",
            100.0 * asymmetry,
        )
    return asymmetry


def scaled_dirty_image(dataset) -> np.ndarray:
    """The inverse-variance-weighted adjoint, on the w-tilde kernel's scale.

    Exactly what `apply_sparse_operator` computes internally -- reproduced here
    so we can check its answer rather than trust it.
    """
    from autoarray.structures.visibilities import Visibilities

    data = np.asarray(dataset.data)
    noise = np.asarray(dataset.noise_map)
    weighted = (
        data.real * noise.real ** -2.0 + 1j * data.imag * noise.imag ** -2.0
    )
    return np.asarray(
        adjoint_image(
            dataset.transformer, Visibilities(visibilities=weighted)
        ).array
    )


def repair_sparse_dirty_image(sparse_dataset, dataset, tolerance: float = 1e-6):
    """Put the operator's dirty image on the kernel's scale if it is not.

    `D = L^T dirty_image` while `W~` is accumulated straight from `1/sigma^2`,
    so the two are only comparable if the adjoint was scaled. autoarray builds
    that dirty image itself, via

        self.transformer.image_from(..., use_adjoint_scaling=True)

    and whether the flag is actually passed has varied between versions -- it
    is a no-op for `TransformerDFT` and the nufftax `TransformerNUFFT`, so a
    release that drops it looks harmless and breaks only the pynufft path.
    autoarray 2026.8.17.1 passes it; 2026.8.23.1, measured, does not.

    Trusting the caller here is what produced a 231 sigma fit whose chi^2 was
    identical to eleven significant figures across twelve orders of magnitude
    of `lambda`. So verify, repair, and say so.
    """
    import dataclasses

    operator = getattr(sparse_dataset, "sparse_operator", None)
    if operator is None or getattr(operator, "dirty_image", None) is None:
        return sparse_dataset

    want = scaled_dirty_image(dataset)
    got = np.asarray(operator.dirty_image)
    if got.shape != want.shape:
        logger.warning(
            "the sparse operator's dirty image has shape %s, expected %s -- "
            "leaving it alone, but the reconstruction's scale is unverified",
            got.shape, want.shape,
        )
        return sparse_dataset

    scale = max(np.abs(want).max(), 1e-300)
    if np.abs(got - want).max() <= tolerance * scale:
        return sparse_dataset

    ratio = np.abs(want).max() / max(np.abs(got).max(), 1e-300)
    logger.warning(
        "this autoarray builds the sparse operator's dirty image without "
        "adjoint scaling, leaving it a factor %.6g off the w-tilde kernel's "
        "scale. Correcting it. (Uncorrected, the reconstruction keeps its "
        "morphology at 1/%.0f of the right amplitude and chi^2 stops "
        "depending on the regularisation coefficient entirely.)",
        ratio, ratio,
    )
    # `InterferometerSparseOperator` is a frozen dataclass, so it is replaced
    # rather than mutated; `Interferometer` is not a dataclass and holds
    # `sparse_operator` as a plain attribute, so it is assigned.
    sparse_dataset.sparse_operator = dataclasses.replace(
        operator, dirty_image=want
    )
    return sparse_dataset


def make_mask(geometry: ImageGeometry, mask_shape: str = "square"):
    """The real-space mask a dataset (or a streamed stub) is built on."""
    if mask_shape == "square":
        return ag.Mask2D.all_false(
            shape_native=geometry.shape_native,
            pixel_scales=geometry.pixel_scale,
        )
    if mask_shape == "circular":
        return ag.Mask2D.circular(
            shape_native=geometry.shape_native,
            pixel_scales=geometry.pixel_scale,
            radius=geometry.mask_radius * 1.001,  # keep boundary pixels
        )
    raise ValueError("mask_shape must be 'square' or 'circular'")


def make_dataset(
    uv_wavelengths: np.ndarray,
    data: np.ndarray,
    noise: np.ndarray,
    geometry: ImageGeometry,
    transformer: str = "auto",
    mask_shape: str = "square",
) -> ag.Interferometer:
    """Assemble the PyAutoGalaxy Interferometer dataset.

    ``mask_shape="square"`` (default) makes the reconstruction region the full
    square field. A circular mask leaves the mesh's corner pixels covering no
    image pixels at all, so no data constrains them and the prior alone sets
    their value -- which showed up as bright spurious blobs in the corners of
    the restored image, carrying ~29% of the source flux on one test mock.
    """
    mask = make_mask(geometry, mask_shape)
    cls = resolve_transformer(
        n_vis=len(data),
        transformer=transformer,
        n_image_pixels=int(np.prod(geometry.shape_native)),
    )
    return ag.Interferometer(
        data=ag.Visibilities(np.asarray(data, dtype=complex)),
        noise_map=ag.VisibilitiesNoiseMap(np.asarray(noise, dtype=complex)),
        uv_wavelengths=np.asarray(uv_wavelengths, dtype=float),
        real_space_mask=mask,
        transformer_class=cls,
        raise_error_dft_visibilities_limit=False,
    )


def make_regularization(
    kind: str,
    coefficient: float,
    scale: float | None = None,
    nu: float = DEFAULT_NU,
    envelope: dict | None = None,
):
    """Build the source prior (regularisation scheme).

    ``scale`` is a correlation length in **arcsec** -- the kernel schemes build
    their covariance from the mesh coordinates themselves, which are in the
    image plane's angular units.

    ``envelope["primary_beam"]`` (`--pb-in-model`) does not change the prior:
    the PB enters the response through the dataset (`attach_primary_beam`,
    called by `fit_at`), so this prior acts on the true sky.
    """
    env = dict(envelope or {})
    env.pop("primary_beam", None)          # enters through the dataset (`fit_at`)
    return _base_regularization(kind, coefficient, scale, nu, env or envelope)


def _base_regularization(
    kind: str,
    coefficient: float,
    scale: float | None = None,
    nu: float = DEFAULT_NU,
    envelope: dict | None = None,
):
    """`make_regularization` without the primary beam."""
    kind = kind.lower()
    if kind == "constant":
        return ag.reg.Constant(coefficient=coefficient)
    if kind == "matern":
        from .envelope import CachedMaternKernel

        return CachedMaternKernel(
            coefficient=coefficient, scale=scale or 1.0, nu=nu
        )
    if kind == "gaussian":
        # Matern GP modulated by a Gaussian envelope on the prior width:
        # supplies the spatial information a stationary prior lacks, which
        # is what keeps dirty-beam sidelobes out of the model when the
        # visibilities are sparse.
        from .envelope import GaussianEnvelopeMatern

        env = envelope or {}
        return GaussianEnvelopeMatern(
            coefficient=coefficient,
            scale=scale or 1.0,
            nu=nu,
            envelope_fwhm=env.get("fwhm", 1.0),
            envelope_floor=env.get("floor", 1e-2),
            centre=env.get("centre", (0.0, 0.0)),
        )
    if kind == "exponential":
        return ag.reg.ExponentialKernel(
            coefficient=coefficient, scale=scale or 1.0
        )
    if kind == "gibbs":
        # Non-stationary: the correlation length shortens where the source is
        # bright, so an unresolved component is not asked to be beam-smooth.
        from .envelope import GibbsMatern

        env = envelope or {}
        return GibbsMatern(
            coefficient=coefficient,
            scale=scale or 1.0,
            brightness=env.get("brightness"),
            ell_floor=env.get("ell_floor", GIBBS_ELL_FLOOR),
            power=env.get("power", ADAPT_POWER),
        )
    if kind == "adaptive":
        # Brightness-adaptive: smooth less where a first-pass model says the
        # source is bright, more where it is faint.
        from .envelope import AdaptiveMatern

        env = envelope or {}
        return AdaptiveMatern(
            coefficient=coefficient,
            scale=scale or 1.0,
            nu=nu,
            brightness=env.get("brightness"),
            floor=env.get("floor", ADAPT_FLOOR),
            power=env.get("power", ADAPT_POWER),
        )
    raise ValueError(
        f"unknown regularization {kind!r}; options: {REGULARIZATIONS}"
    )


def _is_irregular(mesh) -> bool:
    return hasattr(mesh, "points") and hasattr(mesh, "n_zeroed")


def galaxy_for(
    mesh_shape,
    reg_kind: str,
    coefficient: float,
    reg_scale: float | None = None,
    nu: float = DEFAULT_NU,
    envelope: dict | None = None,
) -> ag.Galaxy:
    if _is_irregular(mesh_shape):
        # `adaptive_mesh.IrregularMesh`: Delaunay on given points, the last
        # n_zeroed held at zero (a mask's boundary)
        mesh = ag.mesh.Delaunay(pixels=mesh_shape.pixels,
                                zeroed_pixels=int(mesh_shape.n_zeroed))
    else:
        mesh = ag.mesh.RectangularUniform(shape=mesh_shape)
    pix = ag.Pixelization(
        mesh=mesh,
        regularization=make_regularization(
            reg_kind, coefficient, reg_scale, nu, envelope
        ),
    )
    # The redshift is inert without lensing; any value works.
    return ag.Galaxy(redshift=1.0, pixelization=pix)


def fit_at(
    dataset: ag.Interferometer,
    mesh_shape,
    reg_kind: str,
    coefficient: float,
    positive_only: bool = True,
    reg_scale: float | None = None,
    nu: float = DEFAULT_NU,
    envelope: dict | None = None,
    adapt_image=None,
) -> ag.FitInterferometer:
    attach_primary_beam(dataset, (envelope or {}).get("primary_beam"))
    galaxy = galaxy_for(mesh_shape, reg_kind, coefficient, reg_scale, nu, envelope)
    settings = ag.Settings(use_positive_only_solver=positive_only)
    kwargs = {}
    irregular = _is_irregular(mesh_shape)
    if adapt_image is not None or irregular:
        kwargs["adapt_images"] = ag.AdaptImages(
            galaxy_image_dict={galaxy: adapt_image} if adapt_image is not None else None,
            galaxy_image_plane_mesh_grid_dict=(
                {galaxy: ag.Grid2DIrregular(np.asarray(mesh_shape.points))}
                if irregular else None),
        )
    return ag.FitInterferometer(
        dataset=dataset, galaxies=[galaxy], settings=settings, **kwargs
    )


# --------------------------------------------------------------------------
# The coefficient-invariant linear system
# --------------------------------------------------------------------------
#
# Everything the hyperparameter search varies enters the normal equations
#
#     (F + H) s = D
#
# through H alone. F = A_t^T N^-1 A_t and D = A_t^T N^-1 d depend on the data,
# the noise, the uv coverage and the mesh -- not on the regularisation
# coefficient, nor, for the kernel priors, on the correlation scale or the
# envelope. The search nevertheless used to build a fresh `ag.FitInterferometer`
# for every trial, and autoarray recomputes A_t = transform_mapping_matrix(A)
# for every fit and F and D on every *access* (they are plain properties, not
# cached ones). Profiled on `mock.make_sparse_test_dataset(n_vis=8000)` --
# 8000 visibilities, 20x20 mesh, 40x40 image, TransformerDFT -- for
# `fit_dataset(criterion="discrepancy", positive_only=True, fixed_scale=0.5)`,
# 43.6 s in total:
#
#     transform_mapping_matrix     x28     30.4 s
#     data_vector                  x82     37.0 s cumulative (it includes the above)
#     curvature_matrix            x106      5.5 s
#     the 27 unconstrained solves           0.07 s
#     the one NNLS solve                    0.26 s
#
# A third of a second of linear algebra inside forty seconds of rebuilding
# things that had not changed. So F and D are now built once per (dataset,
# mesh), read off a single framework inversion, and every trial is a solve.
#
# Read them off the inversion rather than recomputing them here, for two
# reasons. First, exactness: the framework's own F and D are what its
# `reconstruction`, `fast_chi_squared` and `figure_of_merit` are built from, so
# a trial solved against the same arrays with the same solver functions
# reproduces the framework fit at that coefficient bitwise, which is what lets
# `SingleFit` report chi^2 and the evidence without a second pass. Second, the
# sparse path: `InversionInterferometerSparse` assembles F from sparse mapping
# triplets and the w-tilde kernel and D from the kernel's dirty image, and
# exposes both under the same names as the dense class. Touching
# `operated_mapping_matrix` on it would trigger the dense n_vis x n_mesh build
# the sparse path exists to avoid; `curvature_matrix` and `data_vector` do not.



# --------------------------------------------------------------------------
# The mesh -> image mapping, kept sparse
# --------------------------------------------------------------------------
#
# autoarray's `mapper.mapping_matrix` is a dense (n_image_pixels, n_mesh)
# array, yet each image pixel takes weights from at most four mesh pixels
# (three on a Delaunay mesh). At a 48 x 48 mesh on NGC 4274's 384 x 384 image
# it is 1.3 GB, and the sparse inversion's data vector built it twice over
# (`np.hstack` copies): 5.4 GB for an inversion whose curvature matrix is
# 42 MB, which is what killed those fits. At a 192 x 192 mesh it would be
# 43 GB. Everything here uses the sparse form instead. autoarray's own sparse
# data vector has been built from sparse triplets since 2026.10.18.1 (it was
# patched here before); its `mapped_reconstructed_data_dict` still uses the
# dense matrix, which pyuvimage never asks it for.


def sparse_mapping(mapper) -> "sp.csr_matrix":
    """The mapper's interpolation matrix (image slim x mesh), sparse.

    Built from the per-sub-pixel indexes and weights autoarray keeps, never
    from `mapping_matrix`. Equal to `mapping_matrix` to the bit.
    """
    import scipy.sparse as sp

    idx = np.asarray(mapper.pix_indexes_for_sub_slim_index)
    wts = np.asarray(mapper.pix_weights_for_sub_slim_index, dtype=float)
    sizes = np.asarray(mapper.pix_sizes_for_sub_slim_index)
    sub2slim = np.asarray(mapper.slim_index_for_sub_slim_index)
    n_slim = int(sub2slim.max()) + 1
    n_mesh = int(mapper.pixels)
    counts = np.bincount(sub2slim, minlength=n_slim).astype(float)
    keep = np.arange(idx.shape[1])[None, :] < sizes[:, None]
    rows = np.broadcast_to(sub2slim[:, None], idx.shape)[keep]
    cols = idx[keep]
    vals = (wts / counts[sub2slim][:, None])[keep]
    return sp.csr_matrix((vals, (rows, cols)), shape=(n_slim, n_mesh))


_SPARSE_MAPPING_ATTR = "_pyuvimage_sparse_mapping"


_BEAMED_MAPPING_ATTR = "_pyuvimage_sparse_mapping_beamed"


def mesh_mapping(obj, primary_beam=None):
    """`obj`'s mapping matrix: sparse (and cached on it) for a mesh mapper,
    the dense array for anything else (a linear function list).

    With ``primary_beam`` (the PB on the slim image grid, `--pb-in-model`)
    it is P M: the mesh is then the true sky and P M s the apparent image the
    data see -- the response autoarray's sparse inversion builds F and D from
    when the dataset's sparse operator carries the PB
    (`primary_beam_slim_of`).
    """
    if primary_beam is not None and hasattr(obj, "pix_indexes_for_sub_slim_index"):
        hit = obj.__dict__.get(_BEAMED_MAPPING_ATTR)
        if hit is not None and hit[0] is primary_beam:
            return hit[1]
        import scipy.sparse as sp

        Mb = (sp.diags(np.asarray(primary_beam, dtype=float)) @ mesh_mapping(obj)).tocsr()
        obj.__dict__[_BEAMED_MAPPING_ATTR] = (primary_beam, Mb)
        return Mb
    cached = obj.__dict__.get(_SPARSE_MAPPING_ATTR)
    if cached is not None:
        return cached
    if not hasattr(obj, "pix_indexes_for_sub_slim_index"):
        M = np.asarray(obj.mapping_matrix)
        return M if primary_beam is None else M * np.asarray(primary_beam)[:, None]
    M = sparse_mapping(obj)
    obj.__dict__[_SPARSE_MAPPING_ATTR] = M
    return M


def primary_beam_slim_of(dataset):
    """The PB the dataset's sparse operator carries (`--pb-in-model`), on the
    slim image grid, or None."""
    op = getattr(dataset, "sparse_operator", None)
    pb = getattr(op, "primary_beam_slim", None)
    return None if pb is None else np.asarray(pb)


def attach_primary_beam(dataset, spec: dict | None):
    """Put the PB (``spec``: `api._pb_in_model_spec`) on the dataset's sparse
    operator, as autoarray's `Interferometer(primary_beam=...)` does: its
    sparse inversion then builds F = M^T P W~ P M and D = M^T P d~, so the mesh
    is the true sky. Only the operator carries it -- not the transformer -- so
    pyuvimage's model images stay apparent (P M s, `mesh_mapping`) and every
    product, residual and point component is unchanged in meaning.
    """
    if not spec:
        return dataset
    op = getattr(dataset, "sparse_operator", None)
    if op is None:
        raise NotImplementedError(
            "--pb-in-model needs the sparse (w-tilde) inversion; the dense "
            "inversion's transformer does not carry the primary beam here")
    if getattr(op, "primary_beam_slim", None) is not None:
        return dataset
    import dataclasses

    import autoarray as aa

    mask = dataset.real_space_mask
    pb = aa.primary_beam_gaussian_from(
        mask=mask, frequency_hz=float(spec["frequency_hz"]),
        dish_diameter_m=float(spec["dish_diameter_m"]),
        pb_factor=float(spec["pb_factor"]), centre=tuple(spec["centre"]))
    dataset.sparse_operator = dataclasses.replace(
        op, primary_beam_slim=np.asarray(pb.slim.array, dtype=np.float64))
    return dataset


def diag_quadratic(M, C: np.ndarray) -> np.ndarray:
    """diag(M C M^T) for a sparse M with a few entries per row, without
    forming the (n_image, n_mesh) product."""
    import scipy.sparse as sp

    if not sp.issparse(M):
        return np.einsum("ij,jk,ik->i", M, C, M, optimize=True)
    M = M.tocsr()
    n = M.shape[0]
    nnz = np.diff(M.indptr)
    k = int(nnz.max()) if n else 0
    idx = np.zeros((n, max(k, 1)), dtype=int)
    wts = np.zeros((n, max(k, 1)))
    pos = np.arange(M.nnz) - np.repeat(M.indptr[:-1], nnz)
    rows = np.repeat(np.arange(n), nnz)
    idx[rows, pos] = M.indices
    wts[rows, pos] = M.data
    return np.einsum("na,nb,nab->n", wts, wts, C[idx[:, :, None], idx[:, None, :]])


@dataclass
class Trial:
    """One solve of the linear system at one prior."""

    coefficient: float
    positive: bool
    reconstruction: np.ndarray = field(repr=False)
    chi_squared: float
    log_evidence: float
    #: H at this trial, kept so the evidence and the posterior covariance can
    #: be formed without rebuilding it.
    regularization_matrix: np.ndarray = field(repr=False)


#: Attribute a stub dataset carries when the fit was fed from streamed terms
#: (`streaming.stub_dataset_from_terms`). Everything that would otherwise read
#: the data or noise arrays -- the visibility count, d^T N^-1 d, the noise
#: normalisation -- reads the terms instead; the stub's own eight visibilities
#: exist only because autoarray's `Interferometer` constructor wants some.
STREAMED_TERMS_ATTR = "pyuvimage_streamed_terms"


def streamed_terms_of(dataset):
    """The `streaming.SparseTerms` a dataset was built from, or None."""
    return getattr(dataset, STREAMED_TERMS_ATTR, None) if dataset is not None else None


def imager_for(dataset):
    """A dirty imager for `dataset`, whichever way the data are held.

    A stub built from streamed terms has eight placeholder visibilities;
    imaging *them* would give a beam and rms of nothing. The kernel imager
    carries the accumulated beam, data dirty image and sum of weights
    instead, and images a model through the w-tilde kernel.
    """
    terms = streamed_terms_of(dataset)
    if terms is not None:
        from .streaming import KernelDirtyImager

        imager = KernelDirtyImager(terms, dataset.real_space_mask)
        imager.dataset = dataset
        return imager
    return DirtyImager(dataset)


def n_data_of(dataset) -> int:
    """Real plus imaginary parts of every visibility the fit describes.

    On the streaming path the dataset object is a stub and the count comes
    from the terms; getting this wrong makes the discrepancy criterion aim
    chi^2 at the stub's sixteen numbers instead of the data's hundred million.
    """
    terms = streamed_terms_of(dataset)
    if terms is not None:
        return int(2 * terms.n_vis)
    return int(2 * len(np.asarray(dataset.data)))


class LinearSystem:
    """F, D and the constant terms of one (dataset, mesh), solved per prior.

    Built from a framework inversion (`from_inversion`), which is asked for
    `curvature_matrix` and `data_vector` exactly once. Every trial then costs
    one solve of an n_mesh x n_mesh system and, for the evidence, two
    Cholesky factorisations of the same size -- independent of the number of
    visibilities.

    chi^2 is the quadratic form autoarray's `fast_chi_squared` uses,

        chi^2 = s^T F s - 2 s^T D + sum(d_re^2/sigma_re^2) + sum(d_im^2/sigma_im^2)

    and the log evidence is `fit_util.log_evidence_from` term for term:

        -0.5 * [chi^2 + s^T H s + log det(F + H) - log det(H) + sum log(2 pi sigma^2)]

    with both log-determinants from a Cholesky factor of the *formed* matrix,
    as `AbstractInversion._log_det_symmetric_from` does under the default
    `Settings.log_det_method == "cholesky"`. The kernel priors know a cheaper
    analytic log det(H) = n log(coefficient) - log det(C), but the framework
    consults it only under the opt-in `"slogdet"` setting, and the two differ
    at the round-off of a factorisation whose error grows with cond(C) -- so
    the formed-matrix Cholesky is what is reproduced here, and the analytic
    shortcuts in `envelope.py` stay what they are: correct for the day the
    setting is switched on.

    Positivity follows the framework too: under `Settings.use_edge_zeroed_pixels`
    (on by default) the non-negative solve runs on the interior pixels only and
    the mesh's edge pixels are held at zero, so a constrained reconstruction
    has a zero border that the unconstrained one does not. `solve` applies the
    same reduction with the same `zeroed_ids_to_keep`.
    """

    def __init__(
        self,
        F: np.ndarray,
        D: np.ndarray,
        data_term: float,
        noise_normalization: float,
        linear_obj,
        settings,
        keep: np.ndarray | None,
        inversion=None,
        dataset=None,
    ):
        self.F = np.asarray(F)
        self.D = np.asarray(D)
        self.data_term = float(data_term)
        self.noise_normalization = float(noise_normalization)
        self.linear_obj = linear_obj
        self.settings = settings
        self.keep = None if keep is None else np.asarray(keep)
        #: the template inversion, for the model visibilities and the mapping
        #: matrix; may be None for a system built from arrays alone
        self.inversion = inversion
        self.dataset = dataset

    # ------------------------------------------------------------------
    @classmethod
    def from_inversion(cls, inversion, noise_normalization: float, dataset=None):
        """Read F, D and the constants off one framework inversion."""
        from autoarray.inversion.mappers.abstract import Mapper

        if len(inversion.linear_obj_list) != 1:
            raise ValueError(
                "LinearSystem expects a single linear object (the mesh); "
                f"got {len(inversion.linear_obj_list)}"
            )
        settings = inversion.settings
        keep = None
        if settings.use_edge_zeroed_pixels and inversion.has(cls=Mapper):
            keep = np.asarray(inversion.zeroed_ids_to_keep)
        terms = streamed_terms_of(dataset) or streamed_terms_of(inversion.dataset)
        if terms is not None:
            # the dataset is a stub; the constants were accumulated in the
            # streaming pass, on the same expressions, over every visibility
            data_term = float(terms.data_term)
            noise_normalization = float(terms.noise_normalization)
        else:
            # the fit's own dataset first: from autoarray 2026.10 a sparse
            # inversion's `dataset` is a `DatasetInterface` that carries no
            # data or noise arrays
            source = next(
                ds for ds in (dataset, inversion.dataset)
                if ds is not None and getattr(ds, "data", None) is not None)
            data = np.asarray(getattr(source.data, "array", source.data))
            noise = np.asarray(getattr(source.noise_map, "array", source.noise_map))
            # the same expression `fast_chi_squared` evaluates, on the same arrays
            data_term = np.sum(data.real**2.0 / noise.real**2.0) + np.sum(
                data.imag**2.0 / noise.imag**2.0
            )
        return cls(
            F=inversion.curvature_matrix,
            D=inversion.data_vector,
            data_term=data_term,
            noise_normalization=noise_normalization,
            linear_obj=inversion.linear_obj_list[0],
            settings=settings,
            keep=keep,
            inversion=inversion,
            dataset=dataset,
        )

    @classmethod
    def from_fit(cls, fit: ag.FitInterferometer):
        """The system a delivered fit was solved on."""
        return cls.from_inversion(
            fit.inversion, fit.noise_normalization, dataset=fit.dataset
        )

    # ------------------------------------------------------------------
    @property
    def n_parameters(self) -> int:
        return int(self.F.shape[0])

    @property
    def n_data(self) -> int:
        """Real plus imaginary parts: two data points per visibility."""
        if self.dataset is None:
            return int(2 * self.D.shape[0])
        return n_data_of(self.dataset)

    def regularization_matrix(self, regularization) -> np.ndarray:
        """H for a regularisation scheme, exactly as the inversion forms it.

        `AbstractInversion.regularization_matrix` is the scipy `block_diag` of
        each linear object's matrix; with one mesh that is a copy of the one
        block, and the copy is kept so the values match to the bit.
        """
        from scipy.linalg import block_diag

        return block_diag(
            regularization.regularization_matrix_from(
                linear_obj=self.linear_obj, xp=np
            )
        )

    #: how many constrained solutions are kept as warm-start seeds; each is
    #: one n_mesh vector, so this is kilobytes
    WARM_START_POOL = 64

    def _solve_unconstrained(self, curvature_reg: np.ndarray) -> np.ndarray:
        """(F + H)^-1 D the way autoarray's NumPy inversion does it (since
        2026.10.18.1, PyAutoArray#633): one Cholesky factor, shared there
        with the log determinant, and its LU solve only when the factor fails
        or is not finite -- so a `Trial` stays the framework fit to the bit."""
        import scipy.linalg

        from autoarray.inversion.inversion import inversion_util

        try:
            factor = scipy.linalg.cho_factor(
                np.asarray(curvature_reg), lower=True, overwrite_a=False,
                check_finite=False)
        except np.linalg.LinAlgError:
            factor = None
        if factor is not None and np.all(np.isfinite(np.diag(factor[0]))):
            return scipy.linalg.cho_solve(factor, np.asarray(self.D), check_finite=False)
        return inversion_util.reconstruction_positive_negative_from(
            data_vector=self.D, curvature_reg_matrix=curvature_reg, xp=np
        )

    def solve(
        self, H: np.ndarray, positive: bool, warm_start: bool = False
    ) -> np.ndarray:
        """s = (F + H)^-1 D, unconstrained or non-negative.

        The solvers are autoarray's own (its Cholesky route for the
        unconstrained solve, `_solve_unconstrained`, and
        `reconstruction_positive_only_from`), called on the same arrays the
        framework would pass them, so a `Trial` and a framework fit at the same
        prior are the same solve. Both raise on failure -- a `LinAlgError` for
        a singular unconstrained system, an `InversionException` from the
        non-negative solver -- and the caller decides what a failed trial means.

        **Warm starts.** The non-negative solve is an active-set iteration
        (Bro & de Jong's fnnls, on a Cholesky factor it updates in place), and
        its cost is the number of times the active set changes on the way from
        its starting guess to the answer. Autoarray starts it from the sign of
        the unconstrained solution, which on a real field -- half the mesh
        empty sky, so half the unconstrained pixels negative -- is a poor
        guess: on a 50x50 mesh one solve takes 20-40 s against 0.3 s
        unconstrained, and a fit makes a dozen or more of them. The optimum,
        however, is unique (F + H is positive definite) and its support moves
        slowly with the prior's strength, so a solve seeded from the support
        of a *previous* constrained solution at a nearby strength converges in
        a few iterations: measured 0.2-4 s for half-decade steps, agreeing
        with the cold solve to ~1e-11 relative, and 0.2 s across *priors* at
        the same weak strength (the second adaptive pass's reachability probe
        seeded from the first pass's). Every constrained solution this system
        produces is pooled, and `warm_start=True` seeds from the one whose
        strength -- log10 trace(H), a scalar that scales with the coefficient
        and is comparable across priors -- is nearest. A seed that fails
        (its support singular at the new strength, which a jump from a strong
        prior to a weak one can do) costs milliseconds and falls back to the
        cold path, so a warm start is never slower than the framework's solve
        by more than that.

        `warm_start` is off by default because the seed changes the last bits
        of the answer, and a `Trial` is meant to be the framework fit to the
        bit. The searches and probes opt in: they
        ask where chi^2 or the model sits, and 1e-11 is not a place.
        """
        from autoarray.inversion.inversion import inversion_util

        curvature_reg = np.add(self.F, H)
        if not positive:
            return self._solve_unconstrained(curvature_reg)
        key = self._strength_key(H)
        counts = self.__dict__.setdefault(
            "solve_counts", {"cold": 0, "warm": 0, "warm_failed": 0}
        )
        if warm_start:
            seed = self._warm_seed(key)
            if seed is not None:
                try:
                    reconstruction = self._solve_positive_seeded(
                        curvature_reg, seed
                    )
                except (RuntimeError, np.linalg.LinAlgError, ValueError):
                    counts["warm_failed"] += 1
                else:
                    counts["warm"] += 1
                    self._pool_solution(key, reconstruction)
                    return reconstruction
        if self.keep is None:
            reconstruction = inversion_util.reconstruction_positive_only_from(
                data_vector=self.D, curvature_reg_matrix=curvature_reg,
                settings=self.settings, xp=np,
            )
        else:
            partial = inversion_util.reconstruction_positive_only_from(
                data_vector=self.D[self.keep],
                curvature_reg_matrix=curvature_reg[self.keep][:, self.keep],
                settings=self.settings, xp=np,
            )
            reconstruction = np.zeros(self.D.shape[0])
            reconstruction[self.keep] = partial
        counts["cold"] += 1
        self._pool_solution(key, reconstruction)
        return reconstruction

    # -- warm-start pool ------------------------------------------------
    @staticmethod
    def _strength_key(H: np.ndarray) -> float:
        """log10 trace(H): the prior's strength on one scalar, across priors."""
        trace = float(np.trace(H))
        return float(np.log10(trace)) if trace > 0 else -np.inf

    #: how far (in dex of trace(H)) a pooled solution may be from the strength
    #: asked for and still be used as a seed. Measured on a 50x50 mesh: a seed
    #: half a decade away converges in 0.2-4 s and one a decade away in ~4 s,
    #: where the cold solve takes 20-40 s; three decades away it is about the
    #: cold time; eighteen decades away it took 60 s where the cold solve
    #: took 7. On J0116 a 3-dex cap let two far seeds in and the three-solve
    #: solver check took 18 minutes -- a seed from the wrong regime leads the
    #: active set through more changes than the unconstrained signs do. One
    #: decade covers everything that gains: the re-bisection's midpoints, and the same strength under another prior.
    WARM_START_MAX_DEX = 1.0

    def _warm_seed(self, key: float) -> np.ndarray | None:
        pool = self.__dict__.get("_constrained_pool")
        if not pool:
            return None
        nearest, seed = min(pool, key=lambda entry: abs(entry[0] - key))
        if abs(nearest - key) > self.WARM_START_MAX_DEX:
            return None
        return seed

    def remember_constrained(self, H: np.ndarray, reconstruction: np.ndarray) -> None:
        """Offer a non-negative solution solved elsewhere as a warm-start seed.

        The delivered fit is the framework's own solve, made outside this
        class; a later solve near the same strength can start from it.
        """
        self._pool_solution(self._strength_key(H), reconstruction)

    def _pool_solution(self, key: float, reconstruction: np.ndarray) -> None:
        pool = self.__dict__.setdefault("_constrained_pool", [])
        pool.append((key, np.asarray(reconstruction)))
        del pool[: max(0, len(pool) - self.WARM_START_POOL)]

    def _solve_positive_seeded(
        self, curvature_reg: np.ndarray, seed: np.ndarray
    ) -> np.ndarray:
        """Autoarray's fnnls, started from the support of `seed`.

        The same function the framework calls (`fnnls_cholesky`), with
        `P_initial` set from the seed instead of from the unconstrained
        solution. Raises what fnnls raises; `solve` falls back to the cold
        path on any of it.
        """
        from autoarray.util.fnnls import fnnls_cholesky

        if self.keep is None:
            return fnnls_cholesky(
                curvature_reg, self.D, P_initial=np.asarray(seed) > 0
            )
        partial = fnnls_cholesky(
            curvature_reg[self.keep][:, self.keep], self.D[self.keep],
            P_initial=np.asarray(seed)[self.keep] > 0,
        )
        reconstruction = np.zeros(self.D.shape[0])
        reconstruction[self.keep] = partial
        return reconstruction

    def chi_squared(self, reconstruction: np.ndarray) -> float:
        """`fast_chi_squared`, operation for operation."""
        s = np.asarray(reconstruction)
        term_1 = np.linalg.multi_dot([s.T, self.F, s])
        term_2 = -2.0 * np.linalg.multi_dot([s.T, self.D])
        return float(term_1 + term_2 + self.data_term)

    def log_evidence(self, reconstruction: np.ndarray, H: np.ndarray) -> float:
        """The framework's `figure_of_merit` for a regularised inversion.

        Raises `numpy.linalg.LinAlgError` where the framework would: when
        F + H or H is not positive definite. `_safe_evidence` turns that into
        -inf with a log line, as it always has.
        """
        s = np.asarray(reconstruction)
        chi2 = self.chi_squared(s)
        regularization_term = np.matmul(s.T, np.matmul(H, s))
        log_det_curvature_reg = _log_det_cholesky(np.add(self.F, H))
        log_det_regularization = _log_det_cholesky(H)
        return float(
            -0.5 * (
                chi2
                + regularization_term
                + log_det_curvature_reg
                - log_det_regularization
                + self.noise_normalization
            )
        )

    def trial(
        self, regularization, positive: bool, warm_start: bool = False
    ) -> Trial:
        """Solve at one prior and score it (`warm_start`: see `solve`)."""
        H = self.regularization_matrix(regularization)
        s = self.solve(H, positive=positive, warm_start=warm_start)
        chi2 = self.chi_squared(s)
        try:
            ev = self.log_evidence(s, H)
        except Exception as e:  # LinAlgError etc.
            logger.info(
                "    (evidence evaluation failed: %s: %s)", type(e).__name__, e
            )
            ev = -np.inf
        return Trial(
            coefficient=float(regularization.coefficient),
            positive=bool(positive),
            reconstruction=s,
            chi_squared=chi2,
            log_evidence=ev,
            regularization_matrix=H,
        )

    # ------------------------------------------------------------------
    @property
    def mapping_matrix(self) -> np.ndarray:
        """Mesh -> image-pixel mapping, [n_image_pixels, n_mesh] (sparse); P M
        with the primary beam in the model, so images are apparent."""
        ds = self.dataset if self.dataset is not None else getattr(self.inversion, "dataset", None)
        return mesh_mapping(self.linear_obj, primary_beam_slim_of(ds))

    @property
    def operated_mapping_matrix(self):
        """A_t = transform(A) on the dense class; None on the sparse class.

        Never ask the sparse inversion for it: the attribute exists there too,
        inherited, and answering it would build the very matrix that path
        exists to avoid.
        """
        inv = self.inversion
        if inv is None or not _is_dense_inversion(inv):
            return None
        return inv.operated_mapping_matrix

    def model_visibilities(self, reconstruction: np.ndarray) -> np.ndarray:
        """The model's visibilities for a reconstruction.

        Dense class: `A_t @ s` with the cached transformed mapping matrix,
        which is what `mapped_reconstructed_operated_data` computes -- except
        that autoarray rebuilds A_t to do it, one more full
        `transform_mapping_matrix` per call. Sparse class: the transformer's
        forward transform of the mapped image, as the sparse inversion itself
        does; there is no A_t to cache and one NUFFT of one image is the cost
        the path is designed around.
        """
        if streamed_terms_of(self.dataset) is not None:
            raise RuntimeError(
                "no visibilities are held on the streaming path, so there are "
                "no model visibilities to form; the products use the w-tilde "
                "kernel instead (`residual_dirty_image`)"
            )
        s = np.asarray(reconstruction)
        A_t = self.operated_mapping_matrix
        if A_t is not None:
            return np.asarray(A_t @ s)
        inv = self.inversion
        if inv is None:
            raise RuntimeError(
                "model visibilities need the template inversion's transformer"
            )
        image = ag.Array2D(values=self.mapping_matrix @ s, mask=inv.mask)
        return np.asarray(inv.transformer.visibilities_from(image=image))

    def residual_visibilities(self, reconstruction: np.ndarray) -> np.ndarray:
        if self.dataset is None:
            raise RuntimeError("residuals need the dataset")
        return np.asarray(self.dataset.data) - self.model_visibilities(
            reconstruction
        )

    def model_image_native(self, reconstruction: np.ndarray) -> np.ndarray:
        """The mapped model on the native image grid, for the kernel."""
        inv = self.inversion
        if inv is None:
            raise RuntimeError("the model image needs the template inversion's mask")
        image = ag.Array2D(
            values=self.mapping_matrix @ np.asarray(reconstruction), mask=inv.mask)
        return np.asarray(image.native)

    def residual_dirty_image(self, reconstruction: np.ndarray, imager) -> np.ndarray:
        """The residual dirty image [Jy/beam], however the data are held.

        Dense path: image the residual visibilities. Streaming path: there
        are none, and there need not be -- the dirty image of the model's
        visibilities is the w-tilde kernel applied to the model image, so the
        residual map is dirty(data) - W~ * (M s). Same numbers, to ~1e-15 on
        the mocks, and not one visibility touched.
        """
        if hasattr(imager, "dirty_image_of_model"):
            return (imager.dirty_image_of_data()
                    - imager.dirty_image_of_model(self.model_image_native(reconstruction)))
        return np.asarray(imager.dirty_image(self.residual_visibilities(reconstruction)))


def _log_det_cholesky(matrix: np.ndarray) -> float:
    """2 sum log diag chol(M): `AbstractInversion._log_det_symmetric_from`
    under the default `cholesky` method, byte for byte."""
    return 2.0 * np.sum(np.log(np.diag(np.linalg.cholesky(matrix))))


def _is_dense_inversion(inversion) -> bool:
    """Whether `inversion` is the mapping-matrix class (safe to ask for A_t)."""
    try:
        from autoarray.inversion.inversion.interferometer.mapping import (
            InversionInterferometerMapping,
        )
    except Exception:  # pragma: no cover - autoarray layout changed
        return type(inversion).__name__ == "InversionInterferometerMapping"
    return isinstance(inversion, InversionInterferometerMapping)


_SYSTEM_ATTR = "_pyuvimage_linear_system"


def build_linear_system(dataset: ag.Interferometer, mesh_shape) -> LinearSystem:
    """F and D for one (dataset, mesh), from one throwaway framework fit.

    The regularisation and its coefficient are irrelevant to what is read off
    -- a constant scheme at unit strength is used because it needs no
    covariance build -- and so is the solver setting. This is the one seam the
    search goes through: every trial afterwards is `LinearSystem.trial`.
    """
    template = fit_at(dataset, mesh_shape, "constant", 1.0, positive_only=False)
    return LinearSystem.from_fit(template)


def attach_system(fit: ag.FitInterferometer, system: LinearSystem) -> None:
    """Hand a delivered fit the system it was solved on, and seed its caches.

    Two things happen. The system is stored on the fit so that `_chi_squared`,
    `_safe_evidence`, `structure_ratio` and every `SingleFit` product read F
    and D from it instead of asking autoarray to rebuild them. And the
    coefficient-invariant caches of the fit's own inversion are seeded from the
    system, so that anything downstream which does go through autoarray's
    properties -- `pointsource` reads `operated_mapping_matrix` -- finds them
    already built:

    * dense class: `operated_mapping_matrix` is an autonerves cached property
      backed by the instance `__dict__`, so the template's A_t is placed there
      and the delivered fit never runs `transform_mapping_matrix` at all;
    * sparse class: `curvature_matrix` honours `preloads.curvature_matrix`, so
      F is preloaded through autoarray's own `PreloadsInterferometer`.

    Both are refused unless the fit is on the same dataset and mesh as the
    system, and both are optional -- without them the fit is merely slower.
    """
    fit.__dict__[_SYSTEM_ATTR] = system
    try:
        inv = fit.inversion
    except Exception:  # pragma: no cover - a fit with no inversion
        return
    template = getattr(system, "inversion", None)
    same_problem = (
        getattr(system, "dataset", None) is not None
        and getattr(fit, "dataset", None) is system.dataset
        and template is not None
        and type(inv) is type(template)
        and len(inv.linear_obj_list) == 1
        and int(inv.linear_obj_list[0].params) == system.n_parameters
    )
    if not same_problem:
        return
    if _is_dense_inversion(inv):
        cached = template.__dict__.get("operated_mapping_matrix")
        if cached is not None and "operated_mapping_matrix" not in inv.__dict__:
            inv.__dict__["operated_mapping_matrix"] = cached
        return
    preloads_cls = getattr(__import__("autoarray"), "PreloadsInterferometer", None)
    if preloads_cls is not None and getattr(inv, "_preloads", None) is None:
        try:
            inv._preloads = preloads_cls(curvature_matrix=system.F)
        except Exception:  # pragma: no cover - autoarray layout changed
            pass


def system_for(fit: ag.FitInterferometer) -> LinearSystem:
    """The `LinearSystem` behind a fit, built from it (once) if none was attached."""
    system = getattr(fit, _SYSTEM_ATTR, None)
    if system is None:
        system = LinearSystem.from_fit(fit)
        fit.__dict__[_SYSTEM_ATTR] = system
    return system


def _safe_evidence(fit: ag.FitInterferometer) -> float:
    """The fit's log evidence, -inf where it cannot be evaluated.

    Through the fit's `LinearSystem`, so that a fit whose F and D are already
    known is not asked to rebuild them: autoarray's `figure_of_merit` on a fresh
    `FitInterferometer` recomputes `curvature_matrix` twice and `data_vector`
    once, and on the profiled mock that was 41.7 s over 53 calls -- as much as
    the whole search should take.
    """
    try:
        if not _looks_like_framework_fit(fit):
            # a stand-in with no matrices to read: the fit's own answer
            return float(fit.figure_of_merit)
        system = system_for(fit)
        H = np.asarray(fit.inversion.regularization_matrix)
        return system.log_evidence(fit.inversion.reconstruction, H)
    except Exception as e:  # LinAlgError etc.
        logger.info("    (evidence evaluation failed: %s: %s)", type(e).__name__, e)
        return -np.inf


def _looks_like_framework_fit(fit) -> bool:
    """Whether `fit.inversion` is an autoarray inversion (a `LinearSystem` can
    be read off it) rather than a stand-in."""
    inv = getattr(fit, "inversion", None)
    return inv is not None and hasattr(inv, "curvature_matrix") and hasattr(
        inv, "linear_obj_list"
    )


@dataclass
class PriorScan:
    """Record of the source-prior hyperparameter optimisation."""

    criterion: str = ""
    reg_kind: str = ""
    n_data: int = 0
    free_parameters: list = field(default_factory=list)
    trials: list = field(default_factory=list)
    best: dict = field(default_factory=dict)
    #: chi^2 of the weakest prior tried, under the solver the delivered fit
    #: uses. With positivity on this is a floor the fit cannot go below, so
    #: the discrepancy target has to respect it (see `effective_chi2_target`).
    chi2_floor: float = float("nan")
    #: the weakest prior's constrained solution, when the probe ran on the
    #: non-negative solver: one end of the "does the solver respond to the
    #: prior at all" comparison, already paid for
    floor_coefficient: float = float("nan")
    floor_reconstruction: np.ndarray | None = field(default=None, repr=False)

    @property
    def effective_criterion(self) -> str:
        """The criterion that actually chose the prior.

        `criterion` records the history -- ``"structure->discrepancy (ratio
        unreachable)"``, ``"discrepancy->evidence (unreachable target)"`` --
        and the last name in that chain is the one whose rules the answer
        obeys. `fit_dataset` gates its constrained re-bisection on this, not
        on what was asked for: after `structure` handed back to `discrepancy`
        the coefficient is a chi^2 choice and needs the same re-bisection any
        chi^2 choice does, and after either fell back to `evidence` there is
        no chi^2 target left to re-bisect against.
        """
        last = self.criterion.split("->")[-1]
        return last.split(" ")[0].strip() or self.criterion

    def record(
        self,
        params: dict,
        log_evidence: float,
        chi_squared: float,
        structure_ratio: float = float("nan"),
        positive: bool = False,
    ) -> None:
        trial = {
            **{k: float(v) for k, v in params.items()},
            "log_evidence": float(log_evidence),
            "chi_squared": float(chi_squared),
            "chi_squared_per_datum": (
                float(chi_squared) / self.n_data if self.n_data else float("nan")
            ),
        }
        if np.isfinite(structure_ratio):
            trial["structure_ratio"] = float(structure_ratio)
        if positive:
            trial["positive"] = True
        self.trials.append(trial)

    def as_dict(self) -> dict:
        return {
            "criterion": self.criterion,
            "regularization": self.reg_kind,
            "free_parameters": list(self.free_parameters),
            "n_data": int(self.n_data),
            "best": {k: float(v) for k, v in self.best.items()},
            "n_evaluations": len(self.trials),
            "trials": self.trials,
            **(
                {"chi_squared_floor": float(self.chi2_floor)}
                if np.isfinite(self.chi2_floor) else {}
            ),
        }


#: chi^2 within this fraction of the weakest prior's is "at the floor"
CHI2_AT_FLOOR = 0.01


def _scan_floor(scan) -> float:
    """The lowest chi^2 a search reached: its recorded floor (the weakest
    prior on the delivered solver), else its lowest trial."""
    if scan is None:
        return float("nan")
    floor = float(getattr(scan, "chi2_floor", float("nan")))
    if np.isfinite(floor):
        return floor
    chis = [float(t.get("chi_squared", np.nan)) for t in getattr(scan, "trials", [])
            if isinstance(t, dict)]
    chis = [c for c in chis if np.isfinite(c) and c > 0]
    return min(chis) if chis else float("nan")


def chi2_floor_of(single_fit, n_data: int) -> float | None:
    """chi^2/N of the weakest prior a fit's search tried, if it has one."""
    floor = _scan_floor(getattr(single_fit, "scan", None))
    if not (np.isfinite(floor) and n_data):
        return None
    return float(floor) / n_data


def chi2_excess_message(chi2_per_datum: float, target: float, floor: float | None) -> str:
    """What a chi^2/N well above its target means.

    When the weakest prior tried sits at the same chi^2/N, smoothing is not
    the cause: no setting of this model gets closer, so the excess is in the
    data -- a noise map that is too low, or errors no sky model reproduces --
    and the products are as good as the data allow. Otherwise the model
    genuinely fails to reproduce the data. Telling the two apart matters: on
    NGC 4274 every fit, unconstrained or not, masked or not, sits at 1.35 with
    a residual that is white at that level, and the old wording called all of
    them untrustworthy.
    """
    head = f"chi^2/N = {chi2_per_datum:.3g} against a target of {target:.3g}"
    if floor is not None and chi2_per_datum <= floor * (1.0 + CHI2_AT_FLOOR):
        low = np.sqrt(floor / target) - 1.0
        return (
            f"{head}, and the weakest prior tried reaches only {floor:.4g}: the "
            f"excess is in the data, not in this model's smoothing. Either the "
            f"noise map is ~{100 * low:.0f}% low, or the data carry errors no "
            f"sky model can reproduce (residual phase or amplitude calibration "
            f"errors, emission outside --fov or --mask). If the residual map "
            f"is white at that level the products are sound relative to it; "
            f"re-estimate the noise (pyuvimage import --noise) or pass "
            f"--chi2-target {floor:.3g} to say so."
        )
    return (
        f"{head}: the model does not reproduce the data and its products "
        f"should not be trusted. Usual causes are emission outside --fov, a "
        f"mesh too coarse for the S/N, or an underestimated noise map."
    )


def chi2_floor_tolerance(n_data: int | None = None) -> float:
    """How far above the chi^2 floor still counts as "fits essentially as well".

    ``CHI2_FLOOR_SIGMAS`` standard errors of chi^2/N, which is sqrt(2/N) --
    so the allowance shrinks as the dataset grows, as it must. Falls back to
    ``CHI2_FLOOR_TOLERANCE`` when the sample count is unknown, and is capped
    at ``CHI2_FLOOR_TOLERANCE_MAX`` so a tiny dataset is not handed unlimited
    slack.
    """
    if not n_data or n_data <= 0:
        return CHI2_FLOOR_TOLERANCE
    return min(
        CHI2_FLOOR_SIGMAS * math.sqrt(2.0 / float(n_data)),
        CHI2_FLOOR_TOLERANCE_MAX,
    )


def chi2_rebisect_tolerance(n_data: int | None = None) -> float:
    """How far off target the constrained fit may sit before re-bisecting.

    Unlike `chi2_floor_tolerance`, this one is only ever allowed to get
    *tighter*: a loose gate here means shipping a model that was never
    re-bisected, so `CHI2_REBISECT_TOLERANCE` stays the ceiling and sqrt(2/N)
    pulls it down on large datasets (0.5% on Ruby against the old 3%).
    """
    if not n_data or n_data <= 0:
        return CHI2_REBISECT_TOLERANCE
    return min(
        CHI2_REBISECT_TOLERANCE,
        max(chi2_floor_tolerance(n_data), CHI2_REBISECT_FLOOR),
    )


def effective_chi2_target(
    target: float, floor: float, n_data: int | None = None
) -> float:
    """Raise an unreachable chi^2 target to just above the achievable floor.

    ``target`` and ``floor`` are both absolute chi^2 (not per datum). If the
    best chi^2 this model and solver can reach already exceeds the target,
    aiming at the target is worse than useless -- see CHI2_FLOOR_TOLERANCE.
    Aim a hair above the floor instead, which selects the strongest prior
    whose fit is indistinguishable from the best available.

    Pass ``n_data``: without it the allowance is a fixed 5%, which on a large
    dataset is tens of sigma of over-smoothing rather than a knee.
    """
    if np.isfinite(floor) and np.isfinite(target) and floor > target:
        return float(floor) * (1.0 + chi2_floor_tolerance(n_data))
    return float(target)


def structure_ratio(fit: ag.FitInterferometer, imager, n_data: int) -> float:
    """How much the residual *map* looks like noise, rather than like sky.

    ``chi^2`` constrains the residual's total power and nothing else. Two fits
    with the same chi^2 can leave a featureless residual or the whole source,
    and only the image plane can tell them apart: incoherent residuals average
    down as ``1/sqrt(N)``, coherent ones add in phase and land ``sqrt(N)``
    higher.

    So compare the residual map's measured rms against ``sqrt(chi^2/N)``, the
    rms it would have if the residual visibilities were white:

    - **~1** the leftover is noise
    - **>1** coherent structure the fit discarded
    - **<1** the residual is quieter than the noise it should contain, i.e. the
      model has absorbed noise

    On PJ0116 this separates a good fit (0.94) from an overfit one (0.73) while
    chi^2/N moves only 1.007 -> 1.036.

    The residual visibilities come from the fit's `LinearSystem` rather than
    from `fit.model_data`: on the dense class autoarray forms the model
    visibilities by transforming the mapping matrix *again*, so every structure
    evaluation used to cost a second full `transform_mapping_matrix`.
    """
    chi2 = _chi_squared(fit)
    if not np.isfinite(chi2) or chi2 <= 0 or not n_data:
        return float("nan")
    try:
        resid_map = system_for(fit).residual_dirty_image(
            fit.inversion.reconstruction, imager)
    except Exception as e:  # pragma: no cover - diagnostic only
        logger.debug("structure ratio failed: %s", e)
        return float("nan")
    return _structure_ratio_from_map(resid_map, chi2, imager, n_data)


def structure_ratio_scatter(imager) -> float:
    """The 1-sigma scatter of the structure ratio from noise alone.

    The ratio is the rms of a residual map over its expectation. A residual
    of pure noise is a Gaussian field whose correlation is the normalised
    dirty beam rho, and the sample variance of such a field over an area A
    has relative variance 2 int(rho^2) / A; the rms has half that relative
    error, so

        sigma(ratio) = sqrt( sum(beam^2) / (2 n_pixels) )

    with the sums over the image grid. Checked against 300 noise
    realisations on three mock configurations: 0.041 vs 0.045 predicted,
    0.041 vs 0.047, 0.024 vs 0.023. On REBELS-25 (~190 beams in a 3.5" field)
    it is 0.05.
    """
    beam = np.asarray(imager.dirty_beam, dtype=float)
    inside = _structure_pixels(imager, beam.shape)
    n_pixels = int(np.sum(inside)) if inside is not None else beam.size
    if n_pixels <= 0:
        return float("nan")
    return float(np.sqrt(np.nansum(beam ** 2) / (2.0 * n_pixels)))


def _structure_pixels(imager, shape):
    """The pixels the structure ratio is measured on, or None for all."""
    inside = getattr(imager, "inside", None)
    inside = inside if getattr(inside, "shape", None) == tuple(shape) else None
    region = getattr(imager, "structure_region", None)
    if getattr(region, "shape", None) == tuple(shape):
        region = np.asarray(region, bool)
        inside = region if inside is None else (inside & region)
    return inside


def _structure_ratio(resid: np.ndarray, chi2: float, imager, n_data: int) -> float:
    """`structure_ratio` from the residual visibilities and chi^2 themselves."""
    try:
        resid_map = np.asarray(imager.dirty_image(resid), dtype=float)
    except Exception as e:  # pragma: no cover - diagnostic only
        logger.debug("structure ratio failed: %s", e)
        return float("nan")
    return _structure_ratio_from_map(resid_map, chi2, imager, n_data)


def _structure_ratio_from_map(resid_map: np.ndarray, chi2: float, imager, n_data: int) -> float:
    """`structure_ratio` from the residual dirty image [Jy/beam] itself."""
    try:
        rms = imager.rms
        if not np.isfinite(rms) or rms <= 0:
            return float("nan")
        resid_map = np.asarray(resid_map, dtype=float) / rms
        # the transformer returns zeros outside the real-space mask, which
        # would drag the rms down; measure only where the image is defined --
        # and, for a masked mesh, only where the model can act
        # (`structure_region`): outside an emission mask the residual holds
        # what the model is forbidden to fit, and counting it makes the
        # structure target unreachable at any prior
        inside = _structure_pixels(imager, resid_map.shape)
        if inside is not None:
            resid_map = resid_map[inside]
        measured = float(np.nanstd(resid_map))
    except Exception as e:  # pragma: no cover - diagnostic only
        logger.debug("structure ratio failed: %s", e)
        return float("nan")
    expected = np.sqrt(chi2 / n_data)
    if not (np.isfinite(expected) and expected > 0 and np.isfinite(measured)):
        return float("nan")
    return measured / expected


def _chi_squared(fit: ag.FitInterferometer) -> float:
    """chi^2 of a fit, NaN where it cannot be evaluated.

    The quadratic form of `fast_chi_squared`, evaluated on the fit's
    `LinearSystem` so F and D are built at most once per fit -- autoarray's own
    property rebuilds both on every access (53 calls, 41.7 s on the profiled
    mock). A stand-in with no matrices to read is asked directly.
    """
    try:
        if not _looks_like_framework_fit(fit):
            return float(fit.inversion.fast_chi_squared)
        return system_for(fit).chi_squared(fit.inversion.reconstruction)
    except Exception:
        return float("nan")


def optimise_prior(
    dataset: ag.Interferometer,
    geometry: ImageGeometry,
    reg_kind: str = "matern",
    criterion: str = "discrepancy",
    nu: float = DEFAULT_NU,
    fixed_scale: float | None = None,
    envelope: dict | None = None,
    optimise_envelope: bool = False,
    chi2_target: float = 1.0,
    max_evaluations: int = 60,
    positive_only: bool = False,
    system: LinearSystem | None = None,
    n_data: int | None = None,
) -> tuple[dict, PriorScan]:
    """Optimise the source-prior hyperparameters.

    Follows the PyAutoLabs convention: the pixelized source's prior is a
    regularisation scheme whose hyperparameters -- the ``coefficient``, plus a
    correlation ``scale`` in arcsec for the kernel (Gaussian-process) schemes
    -- are free parameters chosen by maximising the Bayesian log evidence.
    The evidence balances goodness of fit against model complexity, so a
    single global smoothing strength is no longer imposed by hand.

    The search is a coarse log-spaced grid followed by Nelder-Mead
    refinement, always with the fast unconstrained solver (the evidence is
    defined for the linear solution); positivity is applied to the final fit.

    ``criterion="discrepancy"`` instead drives chi^2 to ``chi2_target * N``,
    which is more robust when the noise map is trustworthy but the evidence
    is poorly behaved (e.g. far fewer visibilities than model pixels).

    ``criterion="structure"`` drives the residual *map's* structure ratio to
    1 instead (see `structure_ratio`). chi^2 constrains only the residual's
    total power, and on real data it can be nearly flat in the coefficient --
    on PJ0116 chi^2/N moved by 0.0008 across two decades of smoothing while
    the residual went from white to visibly over-smoothed -- so the image
    plane is the more discriminating test of when to stop.

    ``positive_only`` says whether the delivered fit imposes positivity. The
    structure search then runs on that solver throughout, since positivity
    changes the residual map; the discrepancy search stays unconstrained (it
    is much faster and `fit_dataset` re-bisects afterwards) but its
    reachability probe uses it, because the constrained chi^2 floor is what
    the delivered fit actually has to live with.

    Every trial is a solve of one `LinearSystem` -- built here from the
    dataset and mesh unless ``system`` is passed in, which `fit_dataset` does
    so that its probes, this search and the delivered fit all share the one F
    and D. Nothing in the search depends on the number of visibilities once
    that system exists.
    """
    # the rectangle, or an irregular mesh (`adaptive_mesh`) standing in for it
    mesh_shape = geometry.mesh if geometry.mesh is not None else geometry.mesh_shape
    if n_data is None:
        n_data = n_data_of(dataset)
    if system is None:
        system = build_linear_system(dataset, mesh_shape)
    # a kernel prior whose correlation length is pinned has only one free
    # hyperparameter, exactly like the non-kernel schemes
    is_kernel_scheme = reg_kind in KERNEL_REGULARIZATIONS
    # The second free hyperparameter is either the kernel correlation length
    # or, when the correlation length is pinned to the beam and the user asks
    # for it, the Gaussian envelope's width.
    kernel = is_kernel_scheme and fixed_scale is None
    second = "scale" if kernel else ("envelope_fwhm" if optimise_envelope else None)
    two_d = second is not None
    free = ["coefficient"] + ([second] if two_d else [])
    scan = PriorScan(
        criterion=criterion, reg_kind=reg_kind, n_data=n_data,
        free_parameters=free,
    )

    # scale bounds: below the mesh pixel scale the kernel is meaningless,
    # above ~half the field it cannot represent structure.
    log_scale_bounds = (
        np.log10(geometry.mesh_pixel_scale),
        np.log10(max(geometry.fov_arcsec / 2.0, geometry.mesh_pixel_scale * 4)),
    )
    if second == "envelope_fwhm":
        # an envelope narrower than the beam is meaningless; wider than the
        # field cannot constrain anything
        beam_like = fixed_scale or geometry.mesh_pixel_scale
        log_scale_bounds = (
            np.log10(beam_like), np.log10(geometry.fov_arcsec / 2.0)
        )

    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}")

    # The structure criterion is measured in the image plane, so it needs a
    # dirty imager; build it once and reuse it across every evaluation.
    imager = imager_for(dataset) if criterion == "structure" else None
    # a masked mesh can only act inside its mask: judge the residual there
    region = getattr(geometry.mesh, "region", None) if geometry.mesh is not None else None
    if imager is not None and region is not None:
        imager.structure_region = region
    # positivity changes the residual map, so the structure search has to run
    # on the solver the delivered fit uses; the other criteria stay on the
    # fast unconstrained solve (the evidence is defined for it).
    search_positive = bool(positive_only) and criterion == "structure"

    def recurse(**overrides):
        """The same search under a different criterion, on the same system."""
        kwargs = dict(
            reg_kind=reg_kind, criterion=criterion, nu=nu,
            fixed_scale=fixed_scale, envelope=envelope,
            optimise_envelope=optimise_envelope, chi2_target=chi2_target,
            max_evaluations=max_evaluations, positive_only=positive_only,
            system=system, n_data=n_data,
        )
        kwargs.update(overrides)
        return optimise_prior(dataset, geometry, **kwargs)

    def evaluate(
        log_params: np.ndarray, positive: bool | None = None, collect=None,
    ) -> tuple[float, float, float]:
        """(log evidence, chi^2, structure ratio) at one point.

        `collect`, a list, receives the `Trial` itself -- for the one caller
        (the reachability probe) whose reconstruction is wanted afterwards.
        """
        positive = search_positive if positive is None else bool(positive)
        coefficient = 10.0 ** float(log_params[0])
        scale = 10.0 ** float(log_params[1]) if kernel else fixed_scale
        env = envelope
        if second == "envelope_fwhm":
            env = {**(envelope or {}), "fwhm": 10.0 ** float(log_params[1])}
        try:
            # a probe, not the delivered fit: constrained solves may be
            # seeded from earlier ones (`LinearSystem.solve`)
            trial = system.trial(
                make_regularization(reg_kind, coefficient, scale, nu, env),
                positive=positive, warm_start=True,
            )
            ev, chi2 = trial.log_evidence, trial.chi_squared
            ratio = (
                _structure_ratio_from_map(
                    system.residual_dirty_image(trial.reconstruction, imager),
                    chi2, imager, n_data,
                )
                if imager is not None else float("nan")
            )
            if collect is not None:
                collect.append(trial)
        except Exception as e:
            logger.debug("prior evaluation failed: %s", e)
            return -np.inf, float("nan"), float("nan")
        params = {"coefficient": coefficient}
        if scale is not None:
            params["scale"] = scale
        if second == "envelope_fwhm":
            params["envelope_fwhm"] = env["fwhm"]
        scan.record(params, ev, chi2, ratio, positive=positive)
        logger.info(
            "  coefficient=%.4g%s  log_evidence=%.6g  chi2/N=%.4g%s",
            coefficient,
            f"  scale={scale:.4g}\"" if kernel else "",
            ev, chi2 / n_data if n_data else np.nan,
            f"  structure={ratio:.3g}" if np.isfinite(ratio) else "",
        )
        return ev, chi2, ratio

    def score(log_params: np.ndarray) -> float:
        """Higher is better."""
        for i, (lo, hi) in enumerate(bounds):
            if not (lo <= log_params[i] <= hi):
                return -np.inf
        ev, chi2, ratio = evaluate(log_params)
        if criterion == "evidence":
            return ev
        # break ties (kernel schemes) by evidence
        tie = ev / (1.0 + abs(ev)) if np.isfinite(ev) else 0.0
        if criterion == "structure":
            if not np.isfinite(ratio) or ratio <= 0:
                return -np.inf
            return -np.log10(ratio / STRUCTURE_TARGET) ** 2 + 1e-3 * tie
        if not np.isfinite(chi2) or chi2 <= 0:
            return -np.inf
        # drive chi^2 to the target
        miss = np.log10(chi2 / (chi2_target * n_data)) ** 2
        return -miss + 1e-3 * tie

    bounds = [LOG_COEFFICIENT_BOUNDS] + ([log_scale_bounds] if two_d else [])

    if criterion in ("discrepancy", "structure"):
        # Both criteria drive a single measure up to a target as the prior
        # strengthens -- chi^2 to chi2_target * N, or the residual structure
        # ratio to 1 -- so in both cases the coefficient can be bisected.
        # For kernel priors the correlation scale is the remaining freedom:
        # among the priors that all hit the target, take the one the evidence
        # prefers.
        structure = criterion == "structure"
        target = STRUCTURE_TARGET if structure else chi2_target * n_data
        unit = "structure ratio" if structure else "chi^2/N"
        per = 1.0 if structure else n_data

        def measure(log_params: np.ndarray) -> tuple[float, float]:
            """(the quantity being driven to `target`, the log evidence)."""
            ev, chi2, ratio = evaluate(log_params)
            return (ratio if structure else chi2), ev

        # If even the weakest prior overshoots the target, bisection has no
        # solution: every trial reads "still too high", so the search drives
        # the coefficient to its floor -- silently switching regularisation
        # off and returning a noisy, overfitted model. Detect that first,
        # with the solver the delivered fit uses: positivity raises chi^2, so
        # probing unconstrained hides a constrained floor above the target,
        # which is exactly how PJ0116 ended up with no effective prior.
        #
        # The probe vector must match the number of free hyperparameters --
        # whichever the second one is. It used to be appended only for a free
        # kernel scale, so `--reg gaussian --envelope-fwhm optimise` (second
        # parameter: the envelope width) handed a one-element vector to an
        # `evaluate` that reads `log_params[1]`, and died with an IndexError
        # before the first trial.
        probe = [LOG_COEFFICIENT_BOUNDS[0]]
        if two_d:
            probe.append(float(np.mean(log_scale_bounds)))
        if positive_only:
            logger.info(
                "probing the weakest prior with the non-negative solver (the "
                "slow solve of the search; a second pass seeds it from the "
                "first)..."
            )
        probed: list = []
        _, chi2_weakest, ratio_weakest = evaluate(
            np.array(probe), positive=positive_only, collect=probed,
        )
        if not structure:
            scan.chi2_floor = chi2_weakest
        if positive_only and probed:
            # kept for `fit_dataset`'s solver check, which used to solve two
            # more constrained systems to ask what this one already answers
            scan.floor_coefficient = 10.0 ** probe[0]
            scan.floor_reconstruction = np.asarray(probed[0].reconstruction)
        floor = ratio_weakest if structure else chi2_weakest
        hopeless = target * (1.0 if structure else CHI2_UNREACHABLE_FACTOR)

        if np.isfinite(floor) and floor > hopeless:
            logger.warning(
                "%s = %.3g with essentially no regularisation, above the "
                "target of %.3g: the model cannot reproduce this data however "
                "little it is smoothed. Common causes: the source has real "
                "structure finer than the model pixel scale, the noise map "
                "underestimates the noise, or the field of view is too small. "
                "Falling back to maximum-evidence selection so the prior is "
                "not switched off.",
                unit, floor / per, target / per,
            )
            # the evidence is defined for the unconstrained solution, and the
            # evidence search never consults `positive_only`
            best, ev_scan = recurse(criterion="evidence", positive_only=False)
            scan.trials.extend(ev_scan.trials)
            scan.criterion = f"{criterion}->evidence (unreachable target)"
            scan.best = best
            return best, scan

        if np.isfinite(floor) and floor > target:
            # A near miss: the target is out of reach but only just, so aim
            # at the knee instead of chasing something impossible.
            target = effective_chi2_target(target, floor, n_data)
            logger.info(
                "chi^2/N cannot go below %.4g with this model%s, short of the "
                "%.4g asked for; aiming for %.4g instead -- %.3g sigma above "
                "the floor, where one sigma of chi^2/N is sqrt(2/N) = %.4g.",
                floor / per, " under positivity" if positive_only else "",
                chi2_target, target / per, CHI2_FLOOR_SIGMAS,
                np.sqrt(2.0 / n_data) if n_data else float("nan"),
            )

        # A bisection that runs to the top of the bracket has not chosen a
        # coefficient, it has run out of room. Recorded here so the structure
        # criterion can hand back to chi^2 rather than deliver the bound.
        saturated: list[bool] = []

        def coefficient_for_target(log_scale: float | None) -> tuple[float, float]:
            lo, hi = LOG_COEFFICIENT_BOUNDS
            p = (lambda c: np.array([c, log_scale])) if two_d else (
                lambda c: np.array([c])
            )
            # The coefficient's natural scale depends on the data's units and
            # signal-to-noise, so the shipped LogUniform(1e-6, 1e6) range is
            # not always wide enough: extend the bracket until the measure
            # brackets the target.
            value_hi, ev_hi = measure(p(hi))
            while (
                np.isfinite(value_hi) and value_hi < target
                and hi < MAX_LOG_COEFFICIENT
            ):
                hi = min(hi + 3.0, MAX_LOG_COEFFICIENT)
                value_hi, ev_hi = measure(p(hi))
            if np.isfinite(value_hi) and value_hi < target:
                saturated.append(True)
                logger.warning(
                    "even the strongest prior tried (coefficient 1e%g) leaves "
                    "%s at %.3g, below the target of %.3g: the model has far "
                    "more freedom than the data constrain, so its faint "
                    "structure is set by the prior.",
                    hi, unit, value_hi / per, target / per,
                )
                # rank scales by evidence, like every other return here
                return hi, ev_hi
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                value, _ = measure(p(mid))
                if not np.isfinite(value) or value < target:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < BISECTION_TOLERANCE_DEX:
                    break
            best_c = 0.5 * (lo + hi)
            if not two_d:
                # nothing ranks the result, so the evidence at the chosen
                # point is not needed; the delivered fit is solved there anyway
                return best_c, float("nan")
            _, ev = measure(p(best_c))
            return best_c, ev

        if not two_d:
            c, _ = coefficient_for_target(None)
            best_log = np.array([c])
        else:
            scales = np.linspace(log_scale_bounds[0], log_scale_bounds[1], 4)
            results = []
            for ls in scales:
                c, ev = coefficient_for_target(ls)
                results.append((ev if np.isfinite(ev) else -np.inf, c, ls))
                logger.info(
                    "  scale=%.4g\" -> coefficient=%.4g (chi2 target), "
                    "log_evidence=%.6g", 10**ls, 10**c, ev,
                )
            best_ev, best_c, best_ls = max(results, key=lambda t: t[0])
            # one refinement pass around the best scale
            step = (log_scale_bounds[1] - log_scale_bounds[0]) / 6.0
            for ls in (best_ls - step, best_ls + step):
                if not (log_scale_bounds[0] <= ls <= log_scale_bounds[1]):
                    continue
                c, ev = coefficient_for_target(ls)
                if np.isfinite(ev) and ev > best_ev:
                    best_ev, best_c, best_ls = ev, c, ls
            best_log = np.array([best_c, best_ls])

        if structure and saturated:
            # The structure ratio never reached 1 however hard the prior was
            # pushed, so the model's faint structure is prior-set and the
            # ratio is not calibrated here -- the small-mock regime described
            # in design-notes.md, and the reason `--criterion auto` exists.
            # Delivering the bracket's ceiling would be the worst of both, so
            # hand back to chi^2, which does have a reachable target.
            logger.warning(
                "the structure criterion could not reach a ratio of %.3g at "
                "any coefficient in range, so it has nothing to select on: "
                "this fit is too weakly constrained for the residual map to "
                "be white at chi^2 = N. Falling back to --criterion "
                "discrepancy.", target,
            )
            best, chi_scan = recurse(criterion="discrepancy")
            scan.trials.extend(chi_scan.trials)
            scan.chi2_floor = chi_scan.chi2_floor
            # Keep the whole history. If chi^2 in turn gave up and went to
            # the evidence, `fit_dataset` has to know: it must not re-bisect
            # an evidence choice against a chi^2 target, and it must
            # re-bisect a chi^2 choice even though `structure` was asked for
            # (see `PriorScan.effective_criterion`).
            if chi_scan.criterion == "discrepancy":
                scan.criterion = "structure->discrepancy (ratio unreachable)"
            else:
                scan.criterion = f"structure->{chi_scan.criterion}"
            scan.best = best
            return best, scan
    else:
        # ---- coarse grid then local refinement, maximising the evidence
        coarse_coeff = list(np.linspace(
            LOG_COEFFICIENT_BOUNDS[0], LOG_COEFFICIENT_BOUNDS[1], 7
        ))
        coarse_scale = (
            np.linspace(log_scale_bounds[0], log_scale_bounds[1], 3) if two_d else None
        )

        def column(c):
            if two_d:
                return [np.array([c, sc]) for sc in coarse_scale]
            return [np.array([c])]

        grid = [p for c in coarse_coeff for p in column(c)]
        scores = [score(p) for p in grid]
        if not np.any(np.isfinite(scores)):
            raise RuntimeError(
                "the inversion failed for every source prior tried; check the "
                "noise map, the uv coordinates and the field of view"
            )
        # The coefficient's meaningful magnitude follows the data's units, so
        # the evidence peak can lie outside the shipped bracket: on a 20k-
        # visibility mock it sat at 1e9.5, and a search held to 1e6 reported
        # an evidence 3000 below the true maximum (and Teresa's run "chose"
        # the bound itself). Extend the grid in 3-dex steps for as long as
        # the best coefficient sits on an edge, as the discrepancy search
        # already does.
        while True:
            best_c = float(grid[int(np.nanargmax(scores))][0])
            if best_c >= max(coarse_coeff) and max(coarse_coeff) < MAX_LOG_COEFFICIENT:
                c = min(max(coarse_coeff) + 3.0, MAX_LOG_COEFFICIENT)
            elif best_c <= min(coarse_coeff) and min(coarse_coeff) > -MAX_LOG_COEFFICIENT:
                c = max(min(coarse_coeff) - 3.0, -MAX_LOG_COEFFICIENT)
            else:
                break
            logger.info(
                "  evidence still rising at the edge of the coefficient range "
                "(1e%.0f): extending to 1e%.0f", best_c, c,
            )
            coarse_coeff.append(c)
            # `score` rejects anything outside `bounds`; widen them with the
            # grid so the new column, and the refinement after it, can be
            # evaluated
            bounds[0] = (min(coarse_coeff), max(coarse_coeff))
            new = column(c)
            grid += new
            scores += [score(p) for p in new]
        x0 = grid[int(np.nanargmax(scores))]

        from scipy.optimize import minimize

        remaining = max(10, max_evaluations - len(scan.trials))
        res = minimize(
            lambda p: -score(p), x0, method="Nelder-Mead",
            options={
                "maxfev": remaining, "xatol": 0.01, "fatol": 1e-3,
                "initial_simplex": (
                    np.vstack([x0, x0 + np.eye(len(x0))[0] * 0.5]
                              + ([x0 + np.eye(len(x0))[1] * 0.3] if two_d else []))
                ),
            },
        )
        best_log = res.x if np.isfinite(res.fun) else x0

    best = {"coefficient": 10.0 ** float(best_log[0])}
    if kernel:
        best["scale"] = 10.0 ** float(best_log[1])
    else:
        if fixed_scale is not None:
            best["scale"] = float(fixed_scale)
        if second == "envelope_fwhm":
            best["envelope_fwhm"] = 10.0 ** float(best_log[1])
    if is_kernel_scheme:
        best["nu"] = float(nu)
    scan.best = best
    logger.info(
        "source prior optimised (%s, %d evaluations): %s",
        criterion, len(scan.trials),
        ", ".join(f"{k}={v:.4g}" for k, v in best.items()),
    )
    return best, scan


def _block_contrast(image: np.ndarray, oversample: int) -> float:
    """Peak-to-peak spread *within* an oversample x oversample block, relative
    to the block mean -- i.e. how strong the checkerboard is."""
    if oversample < 2:
        return 0.0
    a = np.asarray(image, dtype=float)
    n = (a.shape[0] // oversample) * oversample
    blocks = a[:n, :n].reshape(
        n // oversample, oversample, n // oversample, oversample)
    hi = blocks.max(axis=(1, 3))
    lo = blocks.min(axis=(1, 3))
    mean = blocks.mean(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.nanmedian(np.where(mean > 0, (hi - lo) / mean, np.nan)))


def _deblock(image: np.ndarray, oversample: int) -> np.ndarray:
    """Remove the mesh/image checkerboard, keeping the upper envelope.

    A grey dilation over one block replaces every pixel with the largest
    uncertainty in its neighbourhood (killing the low interpolated pixels),
    then a box mean of the same size smooths the result back to a continuous
    field.  Deliberately conservative: the map may slightly over-state the
    error on interpolated pixels, which is the safe direction for a
    significance map.
    """
    if oversample < 2:
        return image
    from scipy.ndimage import maximum_filter, uniform_filter

    a = np.asarray(image, dtype=float)
    finite = np.isfinite(a)
    filled = np.where(finite, a, 0.0)
    envelope = maximum_filter(filled, size=oversample, mode="nearest")
    smoothed = uniform_filter(envelope, size=oversample, mode="nearest")
    return np.where(finite, smoothed, np.nan)


def _factor(cov: np.ndarray) -> np.ndarray:
    """L with L L^T = cov, for a covariance that may have zero rows and
    columns (pinned parameters, `SingleFit.free`): Cholesky of the non-zero
    block, zeros elsewhere; eigen-decomposition if that block is not
    positive definite."""
    cov = np.asarray(cov)
    live = np.flatnonzero(np.diag(cov) > 0)
    block = cov[np.ix_(live, live)]
    try:
        Lb = np.linalg.cholesky(block)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(0.5 * (block + block.T))
        Lb = V * np.sqrt(np.clip(w, 0.0, None))
    if live.size == cov.shape[0]:
        return Lb
    L = np.zeros((cov.shape[0], live.size))
    L[live] = Lb
    return L


def evidence_grid(at) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The grid in log10 lambda (dex about the fitted strength) that
    `SingleFit.bayesian_posterior` marginalises over, and its weights.

    ``at(dex)`` returns ln Z at that offset (-inf where the system is
    singular) and should cache its own solves: a coarse pass
    (BAYES_COARSE_*) locates the evidence peak -- walking further out while
    the peak sits at an edge -- and a fine pass (BAYES_FINE_*) resolves it.
    Returns (fine offsets, normalised weights, mask of the weights kept,
    w >= BAYES_MIN_WEIGHT).
    """
    step, span = BAYES_COARSE_STEP_DEX, BAYES_COARSE_SPAN_DEX
    coarse = list(np.arange(-span, span + 1e-9, step))
    for d in coarse:
        at(d)
    # walk out while the best is at an edge
    while True:
        best = max(coarse, key=at)
        if best == coarse[-1] and coarse[-1] < MAX_LOG_COEFFICIENT:
            coarse.append(coarse[-1] + step); at(coarse[-1])
        elif best == coarse[0] and coarse[0] > -MAX_LOG_COEFFICIENT:
            coarse.insert(0, coarse[0] - step); at(coarse[0])
        else:
            break
    lo = best - BAYES_FINE_HALF_WIDTH_DEX
    hi = best + BAYES_FINE_HALF_WIDTH_DEX
    while True:
        fine = np.arange(lo, hi + 1e-9, BAYES_FINE_STEP_DEX)
        z = np.array([at(d) for d in fine])
        w = np.exp(z - np.nanmax(z))
        w = np.where(np.isfinite(w), w, 0.0)
        w /= w.sum()
        # a posterior wider than the fine window would be truncated: widen it
        # while either edge still carries weight
        grow_lo = w[0] > 1e-3 and lo > -MAX_LOG_COEFFICIENT
        grow_hi = w[-1] > 1e-3 and hi < MAX_LOG_COEFFICIENT
        if not (grow_lo or grow_hi):
            break
        lo -= BAYES_FINE_HALF_WIDTH_DEX if grow_lo else 0.0
        hi += BAYES_FINE_HALF_WIDTH_DEX if grow_hi else 0.0
    return fine, w, w >= BAYES_MIN_WEIGHT


def lambda_posterior_info(coefficient, fine, w, keep, n_evaluations, started) -> dict:
    """The record `bayesian_posterior` keeps of the posterior on log10 lambda."""
    mu = float(np.sum(w * fine))
    sd = float(np.sqrt(np.sum(w * (fine - mu) ** 2)))
    info = {
        "log10_coefficient_fitted": float(np.log10(coefficient)),
        "log10_coefficient_mean": float(np.log10(coefficient) + mu),
        "log10_coefficient_sd": sd,
        "offset_from_fitted_dex": mu,
        "n_evidence_evaluations": int(n_evaluations),
        "n_mixture_components": int(keep.sum()),
        "seconds": time.perf_counter() - started,
    }
    logger.info(
        "Bayesian uncertainty: log10(lambda) posterior %.2f +- %.2f "
        "(%+.2f dex from the fitted strength), %d evidence evaluations, "
        "%d inverses, %.0f s",
        info["log10_coefficient_mean"], sd, mu, n_evaluations, int(keep.sum()),
        info["seconds"],
    )
    return info


@dataclass
class SingleFit:
    """Everything downstream products need from one fit.

    The heavy pieces are computed once and kept. `products.py` asks for the
    posterior covariance, the model uncertainty, the
    evidence and chi^2 in turn, and each of those used to go back to autoarray
    for F and (F + H)^-1 afresh: F six times over, the inverse two or three
    times. `functools.cached_property` works on a plain (non-frozen, non-slots)
    dataclass because it stores into the instance `__dict__`, which is what is
    used here.
    """

    fit: ag.FitInterferometer
    geometry: ImageGeometry
    prior: dict
    scan: PriorScan | None = None
    #: whether the *delivered* fit imposed positivity. Not the same as what
    #: the caller asked for: the non-negative solver is disabled mid-fit when
    #: it is caught ignoring the prior, and `fit_parameters.json` was
    #: reporting the request rather than what actually ran.
    positive_only: bool = True
    #: an adaptive prior's first-pass (plain Matern) prior, when there was
    #: one: cube channels run their own first passes at it
    first_pass_prior: dict | None = None

    @property
    def coefficient(self) -> float:
        return float(self.prior["coefficient"])

    @property
    def system(self) -> LinearSystem:
        """F, D and the constants this fit was solved on (see `LinearSystem`)."""
        return system_for(self.fit)

    @property
    def _primary_beam(self):
        """The PB on the slim image grid when it is in the model, else None:
        the mesh is then the true sky and P M s the (apparent) model image."""
        return primary_beam_slim_of(self.fit.dataset)

    @functools.cached_property
    def reconstruction(self) -> np.ndarray:
        """The mesh solution, [Jy / image pixel], as the inversion solved it."""
        return np.asarray(self.fit.inversion.reconstruction, dtype=float)

    @functools.cached_property
    def regularization_matrix(self) -> np.ndarray:
        """H = coefficient x C^-1 at the delivered hyperparameters."""
        return np.asarray(self.fit.inversion.regularization_matrix)

    @property
    def model_mesh_image(self) -> np.ndarray:
        """Reconstruction on the source mesh, 2D [Jy / mesh pixel].

        The inversion solves for surface brightness per *image* pixel (each
        mesh cell's value is replicated over oversample^2 image pixels by the
        mapper), so the per-mesh-pixel flux carries that factor.
        """
        recon = self.reconstruction
        if self.geometry.mesh is not None:
            # an irregular mesh has no grid: its values, one per point
            # (surface brightness per image pixel, as the inversion solves)
            return np.asarray(recon)
        k2 = (
            self.geometry.shape_native[0] // self.geometry.mesh_shape[0]
        ) ** 2
        return recon.reshape(self.geometry.mesh_shape) * k2

    @functools.cached_property
    def model_image(self) -> np.ndarray:
        """The model image on the product grid, exactly as the fit formed it.

        Built from each linear object's mapping matrix, which is what the
        inversion actually used.  The rectangular mesh mapper *interpolates*
        between mesh pixel centres rather than block-replicating them, so
        reshaping the reconstruction and repeating each value over its block
        is not the model: it differs by up to ~45% per pixel.
        """
        inv = self.fit.inversion
        slim = None
        for obj, values in inv.reconstruction_dict.items():
            contrib = mesh_mapping(obj, self._primary_beam) @ np.asarray(values)
            slim = contrib if slim is None else slim + contrib
        return np.asarray(
            ag.Array2D(
                values=slim, mask=self.fit.dataset.real_space_mask
            ).native
        )

    @functools.cached_property
    def free(self) -> np.ndarray:
        """Which parameters the posterior is over: those not held at zero.

        A mask's ring of ``zeroed_pixels`` (`adaptive_mesh`) and, under
        positivity, the pixels the non-negative solver pinned at zero are
        constraints, not parameters. (F+H)^-1 over everything gave them full
        variance and let it interpolate into the image: on a masked mock the
        error *outside* the mask read larger than inside, where the model is
        exactly zero. The covariance is conditioned on them instead -- the
        Laplace approximation on the active set, the standard NNLS error.
        A pinned pixel therefore reports zero error: at the delivered
        strength the data and positivity exclude flux there; the one-sided
        allowance it could have is of the order of its free neighbours'.
        """
        n = int(self.system.F.shape[0])
        free = np.ones(n, dtype=bool)
        mesh = getattr(self.geometry, "mesh", None)
        n_zeroed = int(getattr(mesh, "n_zeroed", 0) or 0)
        if n_zeroed:
            free[n - n_zeroed:] = False
        if self.positive_only:
            free &= self.reconstruction > 0
        if not free.any():                        # an empty model: nothing to condition on
            free[:] = True
        return free

    @functools.cached_property
    def chi2_inflation(self) -> float:
        """max(1, chi^2/N) of the delivered fit: everything below is
        conditional on the noise map, and where the fit cannot reach
        chi^2 = N at any strength (phase errors, a line the model cannot
        follow) the noise map is too small by about this factor. Scales the
        covariance (`ERRCHI2`); never deflates."""
        n = self.system.n_data
        c = float(self.chi_squared) / n if n else 1.0
        return float(max(1.0, c)) if np.isfinite(c) else 1.0

    def _embed(self, block: np.ndarray) -> np.ndarray:
        """A covariance over the free parameters, as a full-size matrix with
        zero rows and columns for the pinned ones."""
        free = self.free
        if free.all():
            return block
        out = np.zeros((free.size, free.size))
        idx = np.flatnonzero(free)
        out[np.ix_(idx, idx)] = block
        return out

    @functools.cached_property
    def posterior_covariance(self) -> np.ndarray:
        """Posterior covariance of the reconstruction: (F + H)^-1 over the
        free parameters (`free`), zero for the pinned ones, times
        `chi2_inflation`.

        For a linear inversion with Gaussian noise and a Gaussian (GP) prior
        the posterior is Gaussian with this covariance, where F is the
        curvature A^T C_d^-1 A and H the regularisation matrix.

        NOTE this is conditional on the prior *and its fitted
        hyperparameters*.  It does not include the error from the prior's
        strength itself being uncertain (see `bayesian_posterior`), nor from
        the prior family being wrong.
        """
        A = np.add(self.system.F, self.regularization_matrix)
        idx = np.flatnonzero(self.free)
        block = np.linalg.inv(A[np.ix_(idx, idx)])
        return self._embed(block) * self.chi2_inflation

    @functools.cached_property
    def sampling_covariance(self) -> np.ndarray:
        """Covariance of the *estimator*: (F+H)^-1 F (F+H)^-1.

        The MAP solution is s = (F+H)^-1 D with D = A^T C_d^-1 d, so over
        noise realisations Var(D) = F and the estimator scatters with this
        covariance -- smaller than the posterior, because regularisation
        shrinks the solution.  Verified against a 30-realisation Monte Carlo
        to 0.4%.
        """
        cov = self.posterior_covariance / self.chi2_inflation
        return cov @ self.system.F @ cov * self.chi2_inflation

    def _propagate(self, cov: np.ndarray) -> np.ndarray:
        """sqrt(diag(M C M^T)) on the image grid, for a parameter covariance."""
        var = None
        for obj, _ in self.fit.inversion.reconstruction_dict.items():
            M = mesh_mapping(obj, self._primary_beam)
            sl = self._parameter_slice(obj)
            block = cov[sl, :][:, sl]
            contrib = diag_quadratic(M, block)
            var = contrib if var is None else var + contrib
        return np.asarray(
            ag.Array2D(
                values=np.sqrt(np.clip(var, 0.0, None)),
                mask=self.fit.dataset.real_space_mask,
            ).native
        )

    def smoothed_std(self, kernel: np.ndarray, cov: np.ndarray | None = None,
                     extra: np.ndarray | None = None, batch: int = 64) -> np.ndarray:
        """sqrt(diag(K M C M^T K^T)): the 1-sigma of the model convolved with
        `kernel`, on the native image grid, from the full covariance.

        Smoothing the per-pixel error map instead would be wrong, and badly:
        the posterior is strongly correlated between neighbouring pixels
        (anticorrelated across the interpolation), so the error of a sum is
        nothing like the sum of the errors. With C = L L^T the variance is the
        sum over L's columns of the squared smoothed image of M L[:, j], so
        the image-by-mesh matrix K M is never held -- a batch of columns at a
        time, `batch` FFT convolutions per step.

        ``cov`` defaults to `posterior_covariance` (the same covariance as
        `model_uncertainty`). ``extra``, shape (k, Ny, Nx), appends k more
        parameters whose images are already smoothed -- analytic point
        components, whose columns of ``cov`` follow the mesh's
        (`PointAugmentedFit.beam_snr`).
        """
        from scipy.signal import fftconvolve

        cov = self.posterior_covariance if cov is None else np.asarray(cov)
        L = _factor(cov)
        mask = self.fit.dataset.real_space_mask
        shape = tuple(int(n) for n in self.geometry.shape_native)
        unmasked = np.flatnonzero(~np.asarray(mask).astype(bool).ravel())
        objs = [(mesh_mapping(obj, self._primary_beam), self._parameter_slice(obj))
                for obj, _ in self.fit.inversion.reconstruction_dict.items()]
        n_mesh = sum(sl.stop - sl.start for _, sl in objs)
        var = np.zeros(shape)
        for lo in range(0, L.shape[1], batch):
            cols = slice(lo, min(lo + batch, L.shape[1]))
            k = cols.stop - cols.start
            slim = sum(M @ L[sl, cols] for M, sl in objs)          # (n_slim, k)
            native = np.zeros((k, shape[0] * shape[1]))
            native[:, unmasked] = slim.T
            img = fftconvolve(native.reshape(k, *shape), kernel[None],
                              mode="same", axes=(1, 2))
            if extra is not None and len(extra):
                img = img + np.tensordot(L[n_mesh:, cols].T, extra, axes=1)
            var += np.sum(img ** 2, axis=0)
        return np.sqrt(var)

    def beam_snr(self, beam, mode: str = "statistical") -> tuple[np.ndarray, np.ndarray]:
        """(S/N, 1-sigma) of the model at the resolution of the restoring
        `beam` (a `beam.BeamFit`).

        ``mode`` is the uncertainty mode (`UNCERTAINTY_MODES`): "statistical"
        is the model over its error at the fitted strength; "bayesian" is the
        marginal posterior mean over its own marginal error
        (`bayesian_posterior`).

        The model convolved with the (peak-normalised) restoring beam, over
        its own error from the full covariance (`smoothed_std`). `snr.fits`. The smoothing is the
        restored image's own (`beam.restore`), so the numerator is the
        restored image without its residuals, in Jy/beam.
        """
        from scipy.signal import fftconvolve

        from .beam import gaussian_kernel

        kernel = gaussian_kernel(beam, self.geometry.pixel_scale,
                                 tuple(self.geometry.shape_native))
        if mode == "bayesian":
            post = self.bayesian_posterior
            smooth = fftconvolve(np.nan_to_num(self.bayesian_mean_image), kernel, mode="same")
            sigma = self.smoothed_std(kernel, cov=post["cov"])
        else:
            smooth = fftconvolve(np.nan_to_num(self.model_image), kernel, mode="same")
            sigma = self.smoothed_std(kernel)
        with np.errstate(invalid="ignore", divide="ignore"):
            snr = np.where(sigma > 0, smooth / sigma, 0.0)
        return snr, sigma

    @functools.cached_property
    def model_uncertainty_sampling(self) -> np.ndarray:
        """1-sigma scatter of the model image over noise realisations.

        How much each pixel would jitter if the source were re-observed with
        the same array and the same prior.  It does NOT include the smoothing
        bias, which is typically the larger term (~3x this on our test mock).
        """
        return self._propagate(self.sampling_covariance)

    @functools.cached_property
    def model_uncertainty(self) -> np.ndarray:
        """Per-pixel 1-sigma uncertainty of the model image [Jy/pixel].

        The mesh mapper interpolates, so an image pixel is a weighted sum of
        several mesh pixels whose errors are strongly correlated (over roughly
        the prior's correlation length).  The uncertainty is therefore
        propagated properly as sqrt(diag(M C M^T)) rather than by copying
        per-mesh-pixel errors onto the image grid, which would misstate it.

        This is the Bayesian posterior width.  Measured against a Monte Carlo
        on our test mock it is 1.25x the *total* rms error from the truth, so
        it is a reasonable (slightly conservative) error bar -- but see
        `model_uncertainty_sampling` for the purely random part, and note that
        the smoothing bias, not the noise, dominates the difference.
        """
        return self._propagate(self.posterior_covariance)

    def _image_from_values(self, values: np.ndarray) -> np.ndarray:
        """Map a stacked parameter vector onto the image grid.

        For a caller that already holds a solution vector.
        """
        inv = self.fit.inversion
        slim = None
        for obj, _ in inv.reconstruction_dict.items():
            M = mesh_mapping(obj, self._primary_beam)
            sl = self._parameter_slice(obj)
            contrib = M @ values[sl]
            slim = contrib if slim is None else slim + contrib
        return np.asarray(
            ag.Array2D(
                values=slim, mask=self.fit.dataset.real_space_mask
            ).native
        )

    def model_uncertainty_statistical(self, deblock: bool = True) -> tuple[np.ndarray, dict]:
        """The statistical 1-sigma alone, `uncertainty="statistical"`:
        sqrt(diag(M C M^T)) at the fitted strength. Conditional on the prior
        and its strength -- on the demo series it covers the truth on 0-58% of
        source pixels (docs/uncertainty.md).

        **The checkerboard.** Products live on a grid `oversample` times finer
        than the model mesh, and the mapper interpolates: a pixel sitting on a
        mesh node inherits one mesh pixel's variance, while a pixel between
        nodes is a weighted average of several and has a genuinely smaller
        one.  Both numbers are correct, but the alternating pattern is an
        artefact of the two grids, not of the sky, and it lands straight in
        any significance map the user makes.  `deblock` replaces it with its
        upper envelope (see `_deblock`), which is the conservative choice:
        an over-stated error never manufactures a detection."""
        stat = np.asarray(self.model_uncertainty)
        deblock = deblock and getattr(self.geometry, "mesh", None) is None   # no blocks on a Delaunay mesh
        out = _deblock(stat, self.geometry.oversample) if deblock else stat
        terms = {
            "type": "statistical",
            "statistical_median": float(np.nanmedian(stat)),
            "total_median": float(np.nanmedian(out)),
            "checkerboard_amplitude": float(_block_contrast(
                stat, self.geometry.oversample)),
            "deblocked": bool(deblock),
            "chi2_inflation": self.chi2_inflation,
            "pinned_fraction": float(1.0 - self.free.mean()),
        }
        return out, terms

    @functools.cached_property
    def bayesian_posterior(self) -> dict:
        """The posterior marginalised over the prior strength.

        With the prior's shape held at the fitted one (for `adaptive`, its
        brightness map) and only the strength lambda free, a flat prior on
        log lambda gives p(log lambda | d) proportional to the evidence Z.
        The image posterior is then a mixture of the conditional Gaussians,
        whose mean and covariance are

            mean = sum_k w_k s_k
            cov  = sum_k w_k [ C_k + (s_k - mean)(s_k - mean)^T ]

        (law of total variance), with s_k = (F+H_k)^-1 D, C_k = (F+H_k)^-1 and
        w_k proportional to Z_k on a grid in log lambda. One dimension needs no
        sampler. The grid: a coarse pass (BAYES_COARSE_*) about the fitted
        strength locates the evidence peak -- walking further out while the
        peak sits at an edge -- and a fine pass (BAYES_FINE_*) resolves it.
        Each grid point is one unconstrained solve and one evidence; each
        point kept in the mixture costs one inverse.

        Unconstrained throughout: the evidence and the Gaussian posterior are
        exact only without positivity, so the mean can dip slightly below
        zero. On the demo series this posterior covers the truth on 65-85% of
        source pixels against 0-58% for the statistical error at the
        structure-chosen strength (`scripts/marginal_lambda_mock.py`).
        """
        system, H0 = self.system, np.asarray(self.regularization_matrix)
        # over the parameters a mask leaves free (its zeroed ring is a
        # constraint on every solve, not a parameter); positivity's active
        # set is not imposed here -- the mixture is unconstrained by design
        mesh = getattr(self.geometry, "mesh", None)
        n_zeroed = int(getattr(mesh, "n_zeroed", 0) or 0)
        n = H0.shape[0]
        idx = np.arange(n - n_zeroed)
        F = np.asarray(system.F)[np.ix_(idx, idx)]
        D = np.asarray(system.D)[idx]
        Hf = H0[np.ix_(idx, idx)]
        ldH = _log_det_cholesky(Hf)
        cache: dict[float, tuple[np.ndarray | None, float]] = {}

        def full(v):
            out = np.zeros(n)
            out[idx] = v
            return out

        def at(dex):
            key = round(float(dex), 6)
            if key not in cache:
                H = 10.0 ** key * Hf
                try:
                    A = F + H
                    v = np.linalg.solve(A, D)
                    z = -0.5 * (system.chi_squared(full(v)) + v @ H @ v
                                + _log_det_cholesky(A) - (ldH + idx.size * key * np.log(10.0))
                                + system.noise_normalization)
                    z = float(z)
                except Exception:                 # singular: no weight
                    v, z = None, -np.inf
                cache[key] = (v, z)
            return cache[key][1]

        started = time.perf_counter()
        fine, w, keep = evidence_grid(at)
        w_k = w[keep] / w[keep].sum()
        mean = None
        second = None
        for wk, d in zip(w_k, fine[keep]):
            v = cache[round(float(d), 6)][0]
            C = np.linalg.inv(F + 10.0 ** d * Hf)
            outer = np.outer(v, v)
            mean = wk * v if mean is None else mean + wk * v
            second = wk * (C + outer) if second is None else second + wk * (C + outer)
        cov = second - np.outer(mean, mean)
        cov = 0.5 * (cov + cov.T)
        cov_full = np.zeros((n, n))
        cov_full[np.ix_(idx, idx)] = cov * self.chi2_inflation
        info = lambda_posterior_info(self.coefficient, fine, w, keep, len(cache), started)
        info["chi2_inflation"] = self.chi2_inflation
        return {"mean": full(mean), "cov": cov_full, "info": info}

    @functools.cached_property
    def bayesian_mean_image(self) -> np.ndarray:
        """The marginal posterior mean on the image grid (`bayesian_posterior`)."""
        return self._image_from_values(self.bayesian_posterior["mean"])

    def model_uncertainty_bayesian(self, deblock: bool = True) -> tuple[np.ndarray, dict]:
        """The marginal posterior 1-sigma, `uncertainty="bayesian"` [Jy/pixel]."""
        post = self.bayesian_posterior
        sd = self._propagate(post["cov"])
        deblock = deblock and getattr(self.geometry, "mesh", None) is None
        out = _deblock(sd, self.geometry.oversample) if deblock else sd
        terms = {
            "type": "bayesian",
            "statistical_median": float(np.nanmedian(sd)),
            "total_median": float(np.nanmedian(out)),
            "deblocked": bool(deblock),
            "chi2_inflation": self.chi2_inflation,
            "lambda_posterior": dict(post["info"]),
        }
        return out, terms

    def posterior_deltas(self, n: int, mode: str = "statistical",
                         seed: int = 0) -> dict:
        """``n`` draws from the posterior, as offsets from the delivered fit.

        A draw is the delivered model plus ``M delta``: delta ~ N(0, C) with
        C = `posterior_covariance` ("statistical"), or, for "bayesian", a
        draw from the marginal posterior (`bayesian_posterior`) -- centred on
        its own mean, so the delta carries the shift from the delivered
        model to `model_bayesian.fits` as well as the scatter about it.
        Anything derived from the model -- moment maps, line ratios, a flux
        in a region -- can be computed on each draw and its scatter read off,
        with every correlation in C carried through. That is what tells you
        which structure finer than the beam the data support: at high S/N the
        draws agree on it, at low S/N they scatter as the prior allows.

        Gaussian over the free parameters (`free`): pixels held at zero -- a
        mask's ring, positivity's active set -- do not move.

        Returns {"delta": (n, n_params) float32, "mapping": (n_slim, n_params)
        sparse, "unmasked": the native flat index of each slim pixel}; the
        image of draw k is ``mapping @ delta[k]`` scattered into those pixels.
        """
        import scipy.sparse as sp

        if mode == "bayesian":
            post = self.bayesian_posterior
            cov = np.asarray(post["cov"])
            # centred on the marginal mean, whose spread this covariance is;
            # as an offset from the delivered model
            shift = np.asarray(post["mean"]) - self.reconstruction
        else:
            cov = np.asarray(self.posterior_covariance)
            shift = 0.0
        L = _factor(cov)
        rng = np.random.default_rng(seed)
        delta = (shift[:, None] if np.ndim(shift) else shift) + \
            L @ rng.standard_normal((L.shape[1], int(n)))
        delta = delta.T.astype(np.float32)
        n_params = cov.shape[0]
        blocks = []
        for obj, _ in self.fit.inversion.reconstruction_dict.items():
            sl = self._parameter_slice(obj)
            M = sp.csr_matrix(mesh_mapping(obj, self._primary_beam))
            pad = sp.csr_matrix((M.shape[0], n_params))
            blocks.append(sp.hstack([pad[:, :sl.start], M, pad[:, sl.stop:]]))
        mapping = blocks[0]
        for b in blocks[1:]:
            mapping = mapping + b
        mask = np.asarray(self.fit.dataset.real_space_mask).astype(bool)
        return {"delta": delta, "mapping": sp.csr_matrix(mapping),
                "unmasked": np.flatnonzero(~mask.ravel())}

    def aperture_bayesian(self, region: np.ndarray) -> tuple[float, float]:
        """(flux, 1-sigma) inside a region from the marginal posterior [Jy]."""
        region = np.asarray(region, dtype=bool)
        flux = float(np.sum(self.bayesian_mean_image[region]))
        return flux, self.aperture_uncertainty(region, cov=self.bayesian_posterior["cov"])

    def _parameter_slice(self, obj):
        """Index range of one linear object within the stacked parameter vector."""
        start = 0
        for other, values in self.fit.inversion.reconstruction_dict.items():
            n = np.asarray(values).size
            if other is obj:
                return slice(start, start + n)
            start += n
        raise KeyError("linear object not found in the inversion")

    def aperture_uncertainty(self, region: np.ndarray, cov: np.ndarray | None = None) -> float:
        """1-sigma uncertainty on the summed flux inside a region [Jy].

        Per-pixel errors must NOT be added in quadrature: the posterior
        covariance is strongly correlated over roughly the prior's correlation
        length.  Quadrature is then wrong in either direction depending on the
        correlation structure -- on our test mock it *overstates* a compact
        aperture's error by ~1.4x, because interpolated pixels are
        anticorrelated with their neighbours.  This computes w^T (M C M^T) w
        properly, with w the region's indicator on the image grid.

        The result covers the random error only.  The smoothing bias is
        typically larger: on the same mock a knot's aperture flux came out
        0.0115 +/- 0.0001 against a true 0.0129, an 11% offset at ~12 sigma.

        Parameters
        ----------
        region
            Boolean array on the product grid selecting the aperture.
        """
        region = np.asarray(region, dtype=bool)
        if region.shape != self.geometry.shape_native:
            raise ValueError(
                f"region shape {region.shape} != image grid "
                f"{self.geometry.shape_native}"
            )
        mask = self.fit.dataset.real_space_mask
        w_native = region.astype(float)
        w = np.asarray(ag.Array2D(values=w_native, mask=mask).slim)
        cov = self.posterior_covariance if cov is None else np.asarray(cov)
        var = 0.0
        for obj, _ in self.fit.inversion.reconstruction_dict.items():
            M = mesh_mapping(obj, self._primary_beam)
            sl = self._parameter_slice(obj)
            v = M.T @ w                      # aperture weights in mesh space
            var += float(v @ cov[sl, :][:, sl] @ v)
        return float(np.sqrt(max(var, 0.0)))

    @functools.cached_property
    def model_visibilities(self) -> np.ndarray:
        """The model's visibilities, from the cached transformed mapping matrix.

        `fit.model_data` computes the same numbers but transforms the mapping
        matrix again to do it (see `LinearSystem.model_visibilities`).
        """
        return self.system.model_visibilities(self.reconstruction)

    @property
    def residual_visibilities(self) -> np.ndarray:
        return np.asarray(self.fit.dataset.data) - self.model_visibilities

    @functools.cached_property
    def log_evidence(self) -> float:
        return _safe_evidence(self.fit)

    @functools.cached_property
    def chi_squared(self) -> float:
        return _chi_squared(self.fit)


def fit_dataset(
    dataset: ag.Interferometer,
    geometry: ImageGeometry,
    reg_kind: str = "matern",
    prior: dict | None = None,
    positive_only: bool = True,
    enforce_positive: bool = False,
    criterion: str = "discrepancy",
    nu: float = DEFAULT_NU,
    fixed_scale: float | None = None,
    envelope: dict | None = None,
    optimise_envelope: bool = False,
    chi2_target: float = 1.0,
    warn_on_chi2: bool = True,
    system: LinearSystem | None = None,
    first_pass_prior: dict | None = None,
) -> SingleFit:
    """Fit one Interferometer dataset (one channel, or the MFS stack).

    ``prior`` fixes the source-prior hyperparameters (keys ``coefficient``
    and, for kernel schemes, ``scale`` in arcsec); if ``None`` they are
    optimised. The adaptive priors (`ADAPTIVE_REGULARIZATIONS`) run two
    stages: a first pass with a plain Matern prior whose model becomes the
    brightness map the second pass's prior follows.

    `warn_on_chi2=False` suppresses the "does not reproduce the data" warning
    for a fit that is an intermediate stage rather than the answer. The demo
    is the case: its 4 mJy point source is one no mesh can hold, so every
    mesh-only pass sits at chi^2/N ~ 2.9 and told the user three times that
    the products should not be trusted -- before the point fit that brings it
    to 1.000. The caller that knows more is the one that should speak.

    ``first_pass_prior``: an adaptive prior's first pass is one solve at
    this prior (plain Matern) rather than its own search. Cube channels pass
    the MFS fit's first-pass prior: each gets a brightness map of its own emission for
    the cost of one extra solve, whether or not it then searches its own
    strength (`--cube-prior per-channel`).

    ``system`` is the coefficient-invariant `LinearSystem` for this dataset
    and mesh. Built here when not given; the adaptive first pass hands its own
    to the second so F and D are built once per fit, not once per stage.
    """
    # the rectangle, or an irregular mesh (`adaptive_mesh`) standing in for it
    mesh_shape = geometry.mesh if geometry.mesh is not None else geometry.mesh_shape
    n_data = n_data_of(dataset)

    # F and D once. Everything below -- the probes, the search, the
    # constrained re-bisection -- is a solve on this; only the delivered fit
    # is a framework `FitInterferometer`, and it is seeded from this too.
    needs_search = prior is None
    envelope = dict(envelope or {})
    needs_first_pass = (
        reg_kind in ADAPTIVE_REGULARIZATIONS and envelope.get("brightness") is None
    )
    used_first_prior = None
    if system is None and (needs_search or needs_first_pass):
        system = build_linear_system(dataset, mesh_shape)

    if needs_first_pass:
        logger.info("%s prior: first pass (plain Matern)...", reg_kind)
        first = fit_dataset(
            dataset, geometry, reg_kind="matern",
            prior=dict(first_pass_prior) if first_pass_prior is not None else None,
            positive_only=positive_only, criterion=criterion, nu=nu,
            fixed_scale=fixed_scale, chi2_target=chi2_target,
            enforce_positive=enforce_positive, warn_on_chi2=False,
            system=system,
        )
        envelope["brightness"] = _adaptive_brightness(first, dataset, geometry)
        used_first_prior = dict(first.prior)
        # Drop the first-pass fit before the second one allocates. It holds an
        # `ag.FitInterferometer`, and so the transformed mapping matrix --
        # n_vis x n_mesh complex, several GB on a real dataset -- while all
        # that is needed from it is the brightness array just copied out.
        # Keeping it alive roughly doubles the peak, which is what OOM-killed
        # 9io9 twice at the exact moment the second pass started, on a fit
        # whose single-inversion estimate (5.3 GB) fitted comfortably.
        # (The shared `system` keeps one A_t alive across both passes now, so
        # the second pass's fit shares rather than duplicates it.)
        del first
        gc.collect()
        logger.info(
            "%s prior: second pass (tracks the first-pass model)", reg_kind,
        )

    def regularization_for(coefficient: float, prior_: dict | None = None):
        """The prior at one coefficient, with the other hyperparameters fixed."""
        p = prior_ or {}
        scale = p.get(
            "scale", fixed_scale if reg_kind in KERNEL_REGULARIZATIONS else None
        )
        env = envelope
        if "envelope_fwhm" in p:
            env = {**envelope, "fwhm": float(p["envelope_fwhm"])}
        return make_regularization(
            reg_kind, coefficient, scale, p.get("nu", nu), env
        )

    def _probe_model(coefficient, positive, prior_=None):
        """The reconstruction itself, which is what the prior acts on.

        Probes are seeded from earlier constrained solutions (`warm_start`):
        on a 50x50 mesh that is the difference between 0.2-4 s and 20-40 s
        per constrained solve, and this function is called a dozen times.
        """
        try:
            return system.trial(
                regularization_for(coefficient, prior_), positive=positive,
                warm_start=True,
            )
        except Exception:
            return None

    def search(positive: bool):
        return optimise_prior(
            dataset, geometry, reg_kind=reg_kind, criterion=criterion,
            nu=nu, fixed_scale=fixed_scale, envelope=envelope,
            optimise_envelope=optimise_envelope,
            chi2_target=chi2_target, positive_only=positive,
            system=system, n_data=n_data,
        )

    scan = None
    if needs_search:
        prior, scan = search(positive_only)

    # ---- positivity sanity check -------------------------------------
    # The non-negative solver is not always reliable: on some datasets it
    # returns a solution that ignores the prior entirely (identical chi^2 for
    # coefficients spanning eight orders of magnitude) and fits far worse than
    # the unconstrained solve. Silently shipping that would make every prior
    # look identical, so check once and fall back if it happens.
    #
    # Probed at the coefficient the search chose. It used to be probed at a
    # fixed coefficient of 1.0, which is the log-midpoint of the shipped
    # bounds and otherwise arbitrary: the coefficient's units follow the
    # data's, and 1.0 can sit six decades from where the fit will actually
    # run, where "fits far worse than the unconstrained solve" says nothing
    # about the solver the delivered model will use.
    if "envelope_fwhm" in prior:
        envelope = {**envelope, "fwhm": float(prior["envelope_fwhm"])}
    prior = dict(prior)
    if reg_kind in KERNEL_REGULARIZATIONS:
        prior.setdefault("nu", nu)

    def _fit(coefficient: float) -> ag.FitInterferometer:
        """The delivered fit: a real framework fit at one coefficient."""
        fit = fit_at(
            dataset, mesh_shape, reg_kind, coefficient,
            positive_only=positive_only, reg_scale=prior.get("scale"),
            nu=prior.get("nu", nu), envelope=envelope,
        )
        if system is not None:
            attach_system(fit, system)
        return fit

    # The framework fit in hand: [fit, coefficient, positivity, chi^2]. Solved
    # once and kept while nothing about it changes, because on a real field
    # its non-negative solve is the most expensive thing this function does
    # -- 20-40 s on a 50x50 mesh here, minutes on a laptop -- and the solver
    # check below used to make the identical solve a second time as a probe.
    delivered: list = []

    def _delivered_at(coefficient: float) -> ag.FitInterferometer:
        if not (
            delivered and delivered[1] == float(coefficient)
            and delivered[2] == bool(positive_only)
        ):
            logger.info(
                "solving the delivered fit at coefficient %.4g%s...",
                coefficient,
                " (non-negative; this solve is not seeded)" if positive_only else "",
            )
            started = time.perf_counter()
            fit = _fit(float(coefficient))
            # the framework inversion is lazy: reading chi^2 runs the solve
            chi2 = _chi_squared(fit)
            logger.info(
                "  delivered fit solved in %.0f s", time.perf_counter() - started
            )
            delivered[:] = [fit, float(coefficient), bool(positive_only), chi2]
        return delivered[0]

    # The constrained solution at the chosen coefficient, kept for the
    # re-bisection gate below (which used to solve it a third time).
    constrained_t = None
    if positive_only and needs_search:
        chosen = float(prior["coefficient"])
        logger.info(
            "checking the non-negative solver at coefficient %.4g (on the "
            "delivered fit's own solve)...", chosen,
        )
        started = time.perf_counter()
        free_t = _probe_model(chosen, False, prior)
        # The constrained solution at the chosen coefficient IS the delivered
        # fit, so solve that and read it, rather than solving the same system
        # as a probe and then again as the fit. Kept if nothing changes below.
        fit = _delivered_at(chosen)
        constrained_rec = np.asarray(fit.inversion.reconstruction, dtype=float)
        constrained = delivered[3]
        H_chosen = None
        if isinstance(system, LinearSystem):
            H_chosen = system.regularization_matrix(regularization_for(chosen, prior))
            system.remember_constrained(H_chosen, constrained_rec)
        constrained_t = Trial(
            coefficient=chosen, positive=True, reconstruction=constrained_rec,
            chi_squared=float(constrained), log_evidence=float("nan"),
            regularization_matrix=H_chosen,
        )
        free = free_t.chi_squared if free_t is not None else np.nan
        n_vis = n_data // 2
        reason = None
        if (
            np.isfinite(free) and np.isfinite(constrained)
            and constrained > max(2.0 * free, free + 2 * n_vis)
        ):
            reason = (
                f"it fits far worse than the unconstrained solve "
                f"(chi^2 {constrained:.4g} vs {free:.4g})"
            )
        else:
            # Second, independent symptom: the solver *ignores* the prior.
            # Compare two strengths many decades apart -- but compare the
            # **reconstruction**, not chi^2.
            #
            # This used to test chi^2, and that was wrong. chi^2 being
            # insensitive to the coefficient is a normal property of
            # well-constrained data, not a symptom: on Ruby (439 data points
            # per model pixel) chi^2 moves 0.4% across twelve decades while
            # the model changes out of all recognition -- the structure ratio
            # runs 0.228 to 3.51 over the same range. The old test fired on
            # every such dataset and silently disabled positivity on a fit
            # where the prior was working perfectly well.
            #
            # The claim in the message is about the prior's effect on the
            # solution, so measure that. A solver that is genuinely ignoring
            # the prior returns the same model at both ends; a working one
            # cannot.
            #
            # The two ends used to be fresh solves at 1e-3 and 1e9 -- two
            # more constrained solves, and on J0116 the three together took
            # 18 minutes. The search already solved the weakest prior on this
            # solver (its reachability probe), and the chosen coefficient is
            # in hand, so when those sit three or more decades apart they are
            # the two ends and the check costs one cheap unconstrained solve:
            # the *unconstrained* models at the same two strengths have to
            # differ too, or the two are simply both too weak for the prior
            # to show and no verdict on the solver follows. A coefficient
            # chosen within three decades of the weakest tried, or a pair
            # the prior does not separate, gets the old two-ended check with
            # one more constrained solve, six decades up.
            weak_rec = getattr(scan, "floor_reconstruction", None) if scan else None
            weak_c = getattr(scan, "floor_coefficient", np.nan) if scan else np.nan
            change = None
            decades = np.nan
            if (
                weak_rec is not None and np.isfinite(weak_c) and weak_c > 0
                and np.log10(chosen / weak_c) >= 3.0
            ):
                free_weak = _probe_model(weak_c, False, prior)
                free_change = (
                    _relative_change(free_weak.reconstruction, free_t.reconstruction)
                    if free_weak is not None and free_t is not None else None
                )
                if free_change is not None and free_change >= POSITIVITY_PRIOR_RESPONSE:
                    decades = np.log10(chosen / weak_c)
                    change = _relative_change(weak_rec, constrained_rec)
            if not np.isfinite(decades):
                # six decades above the chosen strength, and never below the
                # top of the search's own range, so "strong" means strong
                # whatever the data's units put the coefficient at
                strong_c = max(chosen * 1e6, 10.0 ** LOG_COEFFICIENT_BOUNDS[1])
                decades = np.log10(strong_c / chosen)
                strong_t = _probe_model(strong_c, True, prior)
                change = (
                    _relative_change(constrained_rec, strong_t.reconstruction)
                    if strong_t is not None else None
                )
            if change is not None and change < POSITIVITY_PRIOR_RESPONSE:
                reason = (
                    f"the reconstruction changes by only {100 * change:.2g}% "
                    f"between regularisation strengths {decades:.0f} decades "
                    f"apart, so it is ignoring the prior entirely"
                )
        logger.info(
            "  solver check done in %.0f s%s", time.perf_counter() - started,
            "" if reason is None else " -- unreliable",
        )
        if reason is not None and enforce_positive:
            logger.warning(
                "the non-negative solver looks unreliable on this data: %s. "
                "Keeping positivity anyway because enforce_positive was "
                "requested -- the model will be non-negative, but the prior "
                "may have little effect on it.", reason,
            )
        elif reason is not None:
            logger.warning(
                "the non-negative solver is unreliable on this data: %s. "
                "Disabling positivity for this fit; the model may contain "
                "small negative values. Pass enforce_positive=True "
                "(--enforce-positive) to keep it regardless.", reason,
            )
            positive_only = False
            if criterion != "evidence":
                # the search consulted the constrained solver -- for its
                # reachability floor, or throughout under `structure` -- so
                # its answer was conditional on a solver that is now off
                prior, scan = search(False)
                if "envelope_fwhm" in prior:
                    envelope = {**envelope, "fwhm": float(prior["envelope_fwhm"])}
                prior = dict(prior)
                if reg_kind in KERNEL_REGULARIZATIONS:
                    prior.setdefault("nu", nu)

    # The hyperparameter search uses the fast unconstrained solver, but the
    # final fit may impose positivity, which raises chi^2. When that shifts
    # the fit off the noise level, re-bisect the coefficient with the solver
    # actually in use so the delivered model really does fit to the noise.
    #
    # Gated on the criterion that actually chose the prior, not the one asked
    # for: `structure` hands back to `discrepancy` when its ratio is out of
    # reach, and that chi^2 choice needs this re-bisection like any other --
    # it used to be skipped because `criterion` still read "structure". And a
    # search that gave up on chi^2 and fell back to the evidence must not
    # have its answer re-bisected against the target it gave up on.
    if (
        scan is not None and positive_only
        and scan.effective_criterion == "discrepancy"
    ):
        # The search probed the weakest prior on this same solver, so we know
        # what chi^2 the constrained fit can actually reach. If that floor is
        # above the target, bisecting towards the target walks the
        # coefficient to its lower bound and switches the prior off; aim just
        # above the floor instead.
        target = effective_chi2_target(
            chi2_target * n_data, scan.chi2_floor, n_data
        )
        if target > chi2_target * n_data:
            logger.info(
                "the constrained fit cannot go below chi2/N = %.4g, so the "
                "coefficient is chosen against %.4g rather than %.4g.",
                scan.chi2_floor / n_data, target / n_data, chi2_target,
            )
        # the solver check above already solved this exact trial when the
        # prior it chose is the one still in hand
        first_trial = (
            constrained_t
            if constrained_t is not None
            and constrained_t.coefficient == float(prior["coefficient"])
            else _probe_model(prior["coefficient"], True, prior)
        )
        chi2 = first_trial.chi_squared if first_trial is not None else np.nan
        # A few per cent, not the 50%% this used to allow: chi^2 is nearly
        # flat in the coefficient near the floor, so a loose gate lets a
        # badly over- or under-smoothed model through as "close enough".
        if not np.isfinite(chi2) or abs(
            np.log10(max(chi2, 1e-30) / target)
        ) > np.log10(1.0 + chi2_rebisect_tolerance(n_data)):
            logger.info(
                "positivity moved chi2/N to %.4g; re-optimising the "
                "coefficient with the constrained solver...",
                chi2 / n_data if np.isfinite(chi2) else np.nan,
            )
            # Bisect using only constrained evaluations, tracked separately
            # from the (unconstrained) hyperparameter search trials. Each
            # entry keeps its reconstruction, so the solver check below
            # judges the models already solved rather than solving them again.
            tried: list[tuple[float, float, np.ndarray | None]] = [(
                prior["coefficient"], chi2,
                None if first_trial is None else first_trial.reconstruction,
            )]

            def constrained(coefficient):
                t = _probe_model(coefficient, True, prior)
                c = t.chi_squared if t is not None else np.nan
                tried.append((
                    coefficient, c, None if t is None else t.reconstruction
                ))
                logger.info(
                    "  coefficient=%.4g (positive)  chi2/N=%.4g",
                    coefficient, c / n_data if np.isfinite(c) else np.nan,
                )
                return t, c

            lo, hi = LOG_COEFFICIENT_BOUNDS[0], np.log10(prior["coefficient"])
            while chi2 < target and hi < MAX_LOG_COEFFICIENT:
                hi = min(hi + 3.0, MAX_LOG_COEFFICIENT)
                _, chi2 = constrained(10.0**hi)
            for _ in range(9):
                mid = 0.5 * (lo + hi)
                t, c = constrained(10.0**mid)
                scan.record(
                    {**prior, "coefficient": 10.0**mid},
                    t.log_evidence if t is not None else -np.inf, c,
                )
                if not np.isfinite(c) or c < target:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < BISECTION_TOLERANCE_DEX:
                    break
            usable = [
                (co, c) for co, c, _ in tried if np.isfinite(c) and c > 0
            ]
            if usable:
                prior["coefficient"] = float(
                    min(usable, key=lambda t: abs(np.log10(t[1] / target)))[0]
                )
                chosen_chi2 = dict(usable)[prior["coefficient"]]
            else:
                prior["coefficient"] = 10.0 ** (0.5 * (lo + hi))
                t = _probe_model(prior["coefficient"], True, prior)
                chosen_chi2 = t.chi_squared if t is not None else np.nan
            logger.info(
                "  chosen coefficient=%.4g (chi2/N=%.4g)",
                prior["coefficient"], chosen_chi2 / n_data,
            )
            scan.best = dict(prior)

            # Second, stronger check on the non-negative solver.  The probe
            # above compares it with the unconstrained solve at a single
            # coefficient, and that misses the case where it merely *ignores*
            # the prior: on one dataset every trial spanning many decades of
            # coefficient returned the same answer, which no real prior can do.
            #
            # As with the earlier probe, judge the **reconstruction** and not
            # chi^2. A flat chi^2 across the bisection is normal on
            # well-constrained data -- Ruby moves 0.4% across twelve decades
            # -- and testing it here disabled positivity on a fit whose prior
            # was working, with the structure ratio running 0.228 to 3.51 over
            # the same range.
            # tried[0] is the coefficient the *unconstrained* search chose, so
            # it sits apart from the rest; judge on the constrained trials.
            finite = [
                (co, c, s) for co, c, s in tried[1:]
                if np.isfinite(c) and c > 0 and s is not None
            ]
            if len(finite) >= 3 and not enforce_positive:
                decades = np.ptp(np.log10([co for co, _, _ in finite]))
                weakest = min(finite, key=lambda t: t[0])
                strongest = max(finite, key=lambda t: t[0])
                change = _relative_change(weakest[2], strongest[2])
                if (
                    decades > 3.0 and change is not None
                    and change < POSITIVITY_PRIOR_RESPONSE
                ):
                    logger.warning(
                        "the non-negative solver's reconstruction changes by "
                        "only %.2g%% across %.0f decades of regularisation "
                        "strength: it is ignoring the prior. Disabling "
                        "positivity for this fit; the model may contain "
                        "small negative values.",
                        100 * change, decades,
                    )
                    positive_only = False
                    prior, scan = search(False)
                    if reg_kind in KERNEL_REGULARIZATIONS:
                        prior.setdefault("nu", nu)

    fit = _delivered_at(prior["coefficient"])
    chi2_final = delivered[3]

    if np.isfinite(chi2_final) and warn_on_chi2:
        ratio = chi2_final / (chi2_target * n_data)
        if ratio > CHI2_UNREACHABLE_FACTOR:
            floor = _scan_floor(scan)
            floor = floor / n_data if np.isfinite(floor) else None
            logger.warning("%s", chi2_excess_message(chi2_final / n_data, chi2_target, floor))

    return SingleFit(
        fit=fit, geometry=geometry, prior=prior, scan=scan,
        positive_only=bool(positive_only), first_pass_prior=used_first_prior,
    )
