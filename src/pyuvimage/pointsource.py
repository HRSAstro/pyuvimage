"""Analytic point-source components, solved inside the same linear system.

A true point source has an exact, closed-form visibility::

    V(u, v) = A * exp(-2i pi (x u + y v))

so it needs no image grid at all.  That matters: representing a point by a
narrow profile on the pixel grid is only accurate when it happens to sit on a
pixel centre.  Measured against the analytic truth on our test data, a
nearest-pixel delta half a pixel off-centre gives a representation error of
chi^2/N = 31.5, and the best gridded Gaussian still gives ~1.9 -- i.e. an
error at or above the noise, for a source the fit is supposed to describe
perfectly.

The amplitude ``A`` enters linearly, so it is solved *simultaneously* with the
pixelized model rather than fitted afterwards; only the position is
non-linear, and that is refined by a small search.  autoarray exposes an
`operated_mapping_matrix_override` hook for exactly this, but its
interferometer inversion ignores it (it always calls the transformer), so the
augmented normal equations are assembled here.  The mesh curvature and data
vector are taken from the framework's own inversion and reproduce it to ~1e-16.

This is opt-in.  Point components are never added unless asked for, and an
auto-detected one is kept only if its amplitude clears a significance cut.
"""

from __future__ import annotations

import functools
import logging
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .uvdata import sky_frame_uv

logger = logging.getLogger("pyuvimage")

ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)

DEFAULT_SIGNIFICANCE = 5.0
DEFAULT_MAX_POINTS = 5


def _dense(block):
    """A column block of the mapping as a dense array (autoarray's operators
    take one); the full mapping stays sparse."""
    import scipy.sparse as sp

    return block.toarray() if sp.issparse(block) else np.asarray(block)


@dataclass
class PointSource:
    """One fitted point component."""

    d_ra: float          # offset from the phase centre [arcsec], +ve East
    d_dec: float         # offset from the phase centre [arcsec], +ve North
    flux: float          # Jy
    flux_error: float    # 1 sigma, Jy: statistical, at the delivered prior strength
    user_supplied: bool = False
    #: `--uncertainty bayesian` only: the amplitude's mean and 1 sigma
    #: marginalised over the prior strength (`PointAugmentedFit.bayesian_posterior`)
    flux_bayesian: float | None = None
    flux_error_bayesian: float | None = None

    @property
    def significance(self) -> float:
        """Detection significance: flux over its statistical error, the
        quantity the detection cut was applied to."""
        err = self.flux_error
        return abs(self.flux) / err if err > 0 else np.inf

    def as_dict(self) -> dict:
        out = {
            "d_ra_arcsec": float(self.d_ra),
            "d_dec_arcsec": float(self.d_dec),
            "flux_jy": float(self.flux),
            "flux_error_jy": float(self.flux_error),
            "significance": float(self.significance),
            "position": "user" if self.user_supplied else "auto-detected",
        }
        if self.flux_bayesian is not None:
            out["flux_bayesian_jy"] = float(self.flux_bayesian)
            out["flux_error_bayesian_jy"] = float(self.flux_error_bayesian)
        return out


def image_to_sky(x: float, y: float) -> tuple[float, float]:
    """Image (x, y) offsets in arcsec -> (dRA, dDec).

    The user-facing convention, for both `image_centre` and point positions:
    +x is right on `summary.png` and +y is up, which is how an offset is read
    off a picture. RA increases to the *left*, so ``dRA = -x``; Dec is up
    either way, so ``dDec = y``.

    Everything below this line -- the grid, the phase ramp, the FITS headers,
    every position written to a product -- stays in (dRA, dDec), because that
    is what has to agree with the WCS. The conversion happens once, where a
    human's number enters.
    """
    return (-float(x), float(y))


def sky_to_image(d_ra: float, d_dec: float) -> tuple[float, float]:
    return (-float(d_ra), float(d_dec))


def sky_to_grid(d_ra: float, d_dec: float) -> tuple[float, float]:
    """(dRA, dDec) offsets -> the (y, x) grid coordinates the transformer uses.

    RA increases eastward, which is towards *decreasing* image column, so the
    grid's x axis runs opposite to dRA.  Getting this backwards puts a source
    on the wrong side of the field, so it has its own round-trip test.
    """
    return float(d_dec), float(-d_ra)


def grid_to_sky(y: float, x: float) -> tuple[float, float]:
    return float(-x), float(y)


def gaussian_visibilities(
    uv_wavelengths: np.ndarray, y: float, x: float, sigma_arcsec: float
) -> np.ndarray:
    """Visibilities of a circular Gaussian -- also analytic.

    Used to ask whether a candidate is genuinely *unresolved*: a point and a
    small Gaussian fit an unresolved source equally well, but a resolved one
    (for instance the central cusp of an exponential disc, which the smoothed
    mesh cannot render) is fitted markedly better by the Gaussian.
    """
    s_rad = sigma_arcsec * ARCSEC_TO_RAD
    taper = np.exp(
        -2.0 * np.pi**2 * s_rad**2
        * (uv_wavelengths[:, 0] ** 2 + uv_wavelengths[:, 1] ** 2)
    )
    return taper * point_visibilities(uv_wavelengths, y, x)


def point_visibilities(uv_wavelengths: np.ndarray, y: float, x: float) -> np.ndarray:
    """Exact unit-amplitude visibilities of a point at grid position (y, x).

    Matches autoarray's DFT convention, phase = -2 pi (x u + y v) with x, y in
    radians and (u, v) in the grid's frame (`uvdata.sky_frame_uv`; the input
    is the measurement set's), verified to machine precision against the
    transformer.
    """
    uv_wavelengths = sky_frame_uv(uv_wavelengths)
    phase = -2.0 * np.pi * (
        x * ARCSEC_TO_RAD * uv_wavelengths[:, 0]
        + y * ARCSEC_TO_RAD * uv_wavelengths[:, 1]
    )
    return np.cos(phase) + 1j * np.sin(phase)


# Working-memory budgets for the two heavy paths.  Both are soft: they size
# the chunks the lattice is processed in and decide what is worth memoising,
# and nothing breaks if a single chunk cannot be made small enough.
#
# `scan` at 1e5 visibilities with the old fixed chunk of 1024 trial positions
# built a 1.6 GB complex block per chunk (and copies of it), which was killed
# on a 7 GB box.  A 256 MB budget keeps ~80 columns per chunk at 1e5
# visibilities, while a 500-visibility test case still takes its whole 48x48
# lattice in one chunk.
SCAN_CHUNK_BYTES = 256 * 2**20
# Per-position column data cached across `solve` calls (see `_column_terms`).
COLUMN_CACHE_BYTES = 128 * 2**20


class DenseMesh:
    """The mesh half of the bordered system, from the dense operated matrix.

    Holds ``[A.real; A.imag]`` contiguously, so the two quadratic forms the
    bordered system needs are one real GEMM.  Measured at n_vis = 1e5,
    n_mesh = 576: 0.14 s per `solve` against 1.3 s for `A.real.T @ ...` on the
    complex matrix, which copies a strided `A` every call.
    """

    #: whether `A` can be handed out
    has_matrix = True

    def __init__(self, inversion):
        A = np.asarray(inversion.operated_mapping_matrix)
        self.n_vis = A.shape[0]
        self.n_mesh = A.shape[1]
        self.A_stack = np.empty((2 * self.n_vis, self.n_mesh))
        self.A_stack[: self.n_vis] = A.real
        self.A_stack[self.n_vis:] = A.imag

    @property
    def A(self) -> np.ndarray:
        return self.A_stack[: self.n_vis] + 1j * self.A_stack[self.n_vis:]

    def cross(self, Pw: np.ndarray) -> np.ndarray:
        """``A^T Pw`` for stacked real weighted columns -> (n_mesh, k)."""
        return self.A_stack.T @ Pw

    def forward(self, mesh_values: np.ndarray) -> np.ndarray:
        """The mesh model's visibilities, ``A s``."""
        stacked = self.A_stack @ np.asarray(mesh_values)
        return stacked[: self.n_vis] + 1j * stacked[self.n_vis:]


class SparseMesh:
    """The same two operations without ever forming ``A``.

    ``A = F M`` -- the real-space mapping matrix `M` followed by the Fourier
    transform -- so for stacked real weighted columns
    ``Pw = [w_re Re(P); w_im Im(P)]``

        A^T Pw = Re(A^H (w_re Re(P) + i w_im Im(P)))
               = M^T Re(F^H (w_re Re(P) + i w_im Im(P)))

    which is the *dirty image of the point column*, projected onto the mesh.
    One adjoint transform per column replaces the `n_vis x n_mesh` build that
    `operated_mapping_matrix` does -- 21.6 GB on Ruby CO(7-6) against a few
    image-sized arrays here.  The forward direction is the mirror of it:
    ``A s = F (M s)``, one forward transform of one image.

    Note the weighting stays explicit and per-part, so this is exact for
    unequal sigma_re and sigma_im as well -- unlike the w-tilde kernel, which
    assumes they are equal.  `tests/test_pointsource_sparse.py` pins both
    operations against `DenseMesh` at 1e-15.
    """

    has_matrix = False

    def __init__(self, inversion, dataset):
        mappers = [
            obj for obj in inversion.linear_obj_list
            if hasattr(obj, "mapping_matrix")
        ]
        if len(mappers) != 1:
            raise ValueError(
                "the sparse bordered system expects exactly one mapper in the "
                f"inversion, found {len(mappers)}"
            )
        from .fitting import mesh_mapping, primary_beam_slim_of

        # sparse (image slim x mesh): the dense one is n_image x n_mesh; P M
        # with the primary beam in the model (the mesh is then the true sky)
        self.mapping_matrix = mesh_mapping(mappers[0], primary_beam_slim_of(dataset))
        self.transformer = dataset.transformer
        self.mask = self.transformer.grid.mask
        self.n_vis = int(np.asarray(dataset.data).shape[0])
        self.n_mesh = self.mapping_matrix.shape[1]
        self.sparse_operator = getattr(dataset, "sparse_operator", None)
        self._operated_mapping = None   # W~ M, for `cross_on_grid`
        self._grid_lookup = None

    @property
    def A_stack(self) -> np.ndarray:
        return self.A

    @property
    def A(self) -> np.ndarray:
        raise NotImplementedError(
            "the sparse bordered system never forms the operated mapping "
            "matrix -- that n_vis x n_mesh build is the allocation "
            "--inversion sparse exists to avoid. Use `cross`/`forward`, or "
            "--inversion dense if the matrix itself is wanted."
        )

    def cross(self, Pw: np.ndarray) -> np.ndarray:
        import autoarray as aa

        n = self.n_vis
        Pw = np.asarray(Pw)
        z = Pw[:n] + 1j * Pw[n:]
        out = np.empty((self.n_mesh, z.shape[1]))
        for j in range(z.shape[1]):
            image = self.transformer.image_from(
                visibilities=aa.Visibilities(visibilities=z[:, j])
            )
            out[:, j] = self.mapping_matrix.T @ np.asarray(image).ravel()
        return out

    def forward(self, mesh_values: np.ndarray) -> np.ndarray:
        import autoarray as aa

        image = self.mapping_matrix @ np.asarray(mesh_values)
        return np.asarray(
            self.transformer.visibilities_from(
                image=aa.Array2D(values=image, mask=self.mask)
            )
        )

    # ---- the detector's shortcut ------------------------------------------

    def _slim_index_for(self, ys, xs):
        """Slim image-pixel indices for positions sitting on pixel centres.

        ``None`` if any of them does not, which sends `scan` back to the
        general per-column route.
        """
        # the mask's own grid, in arcsec and in slim order -- not
        # `transformer.grid`, which autoarray keeps in radians
        grid = np.asarray(self.mask.derive_grid.unmasked).reshape(-1, 2)
        if grid.shape[0] != self.mapping_matrix.shape[0]:
            return None
        if self._grid_lookup is None:
            pixel = float(self.mask.pixel_scales[0])
            # half-pixel units: an even-sided grid puts its centres on
            # half-integer multiples of the pixel scale, so rounding to whole
            # pixels collides two neighbours into one key
            self._grid_lookup = (
                pixel,
                {
                    (round(2.0 * float(gy) / pixel),
                     round(2.0 * float(gx) / pixel)): i
                    for i, (gy, gx) in enumerate(grid)
                },
            )
        pixel, lookup = self._grid_lookup
        index = np.empty(len(ys), dtype=np.int64)
        for j, (y, x) in enumerate(zip(ys, xs)):
            key = (round(2.0 * float(y) / pixel), round(2.0 * float(x) / pixel))
            hit = lookup.get(key)
            if hit is None:
                return None
            index[j] = hit
        # the rounding above found a *nearest* pixel; insist it is the pixel
        if not np.allclose(grid[index, 0], ys, atol=1e-9 * pixel + 1e-12):
            return None
        if not np.allclose(grid[index, 1], xs, atol=1e-9 * pixel + 1e-12):
            return None
        return index

    def cross_on_grid(self, ys, xs):
        """All of `scan`'s cross-terms at once, when the lattice is the grid.

        The per-column route costs one adjoint transform per trial position,
        which is the right price for the handful `solve` and `refine_position`
        ask for and quite the wrong one for a detection lattice: measured at
        1e5 visibilities on a 48x48 lattice, 1.3 s x 2304 = 50 minutes.

        But a trial position on a *pixel centre* is a delta on the grid, so

            b_j = A^T W P_j = M^T F^H W F e_j = M^T W~ e_j

        and every column at once is ``(W~ M)^T`` -- the operator applied to the
        mesh's `n_mesh` mapping columns rather than to the lattice's, in one
        batched FFT call. `detection_lattice` is exactly the image grid, so
        this is the path the detector actually takes; 576 columns once,
        reused for every rescan.

        This inherits the w-tilde kernel's assumption that sigma_re == sigma_im
        -- but so does the sparse inversion's own `F`, so it adds nothing the
        run has not already accepted (`api.run` pools the noise and warns above
        2% before choosing this path). It is also only the *detector*: accepted
        positions are refined and solved through the exact per-column route,
        so nothing delivered rests on it.

        Returns ``None`` when the lattice is not on the grid, or when there is
        no operator to use.
        """
        if self.sparse_operator is None:
            return None
        ys = np.asarray(ys, dtype=float).ravel()
        xs = np.asarray(xs, dtype=float).ravel()
        index = self._slim_index_for(ys, xs)
        if index is None:
            return None
        if self._operated_mapping is None:
            self._operated_mapping = self._operated_mapping_T()
        if index.size == self._operated_mapping.shape[1] and np.array_equal(
                index, np.arange(index.size)):
            return self._operated_mapping       # the whole grid: no copy
        return self._operated_mapping[:, index]   # (n_mesh, L)

    def _operated_mapping_T(self) -> np.ndarray:
        """``(W~ M)^T``, (n_mesh, n_image_slim), built a batch of columns at
        a time.

        autoarray's `operated_matrix_slim_from` transforms every column at
        once: zero-padded to (2Ny, 2Nx), forward and inverse real FFTs and
        their product, ~128 bytes per image pixel per column. On Teresa's
        112x112 grid and 3136 mesh pixels that is 5 GB of transients for a
        315 MB answer -- an OOM kill in 7 GB here, and on her 3.6 GB laptop
        the likeliest reason the in-memory point stage took 2 h 13 min.
        Batched to `SCAN_CHUNK_BYTES`, the answer is the same to rounding
        (bit-identical with SciPy's pocketfft on Linux; the FFT library may
        vectorise a different batch size differently elsewhere).
        """
        extent = self.mask.extent_index_for_masked_pixel
        n_image, n_mesh = self.mapping_matrix.shape
        ny, nx = (int(s) for s in self.mask.shape_native)
        per_column = 128 * ny * nx
        batch = int(max(1, min(n_mesh, SCAN_CHUNK_BYTES // per_column)))
        out = np.empty((n_mesh, n_image))
        for lo in range(0, n_mesh, batch):
            hi = min(lo + batch, n_mesh)
            out[lo:hi] = np.asarray(
                self.sparse_operator.operated_matrix_slim_from(
                    matrix_slim=_dense(self.mapping_matrix[:, lo:hi]),
                    extent_index_for_masked_pixel=extent,
                )
            ).T
        return out


def mesh_operator(inversion, dataset):
    """`SparseMesh` when the inversion is the sparse one, else `DenseMesh`.

    The test is the dataset's sparse operator, which is what makes autoarray's
    factory choose `InversionInterferometerSparse` in the first place.
    """
    if getattr(dataset, "sparse_operator", None) is not None:
        return SparseMesh(inversion, dataset)
    return DenseMesh(inversion)


class AugmentedSystem:
    """The mesh's linear system, extensible with analytic point components.

    Holds the mesh curvature `F`, regularisation `H` and data vector `D` from
    the framework's inversion, and solves

        [[F + H,  B],      [s]     [D ]
         [B^T,    C]]  @   [a]  =  [Dp]

    with `B`, `C`, `Dp` the point columns' cross-, self- and data terms.  The
    mesh block is factorised once, so trying a new position costs only a small
    Schur-complement solve.

    Everything is done on *stacked real* arrays: a set of k complex columns
    ``P`` is held as the real ``(2 n_vis, k)`` array ``[P.real; P.imag]``, and
    the weights and data likewise.  The quadratic forms the inversion uses --
    ``P.real^T W_re Q.real + P.imag^T W_im Q.imag`` -- are then a single real
    GEMM.  The alternative, ``A.real.T @ ...`` on the complex operated mapping
    matrix, materialises a strided copy of `A` on every call: measured at
    n_vis = 1e5, n_mesh = 576 that made one `solve` cost 1.3 s against 0.14 s
    with contiguous real parts, and `solve` is called ~600 times per two-point
    auto-detection.  The complex `A` is not kept (the stacked array is
    memory-neutral with it); `A` is a compatibility property that rebuilds it.
    """

    def __init__(self, inversion, dataset):
        self.inversion = inversion
        # the grid's frame (v negated), for the phase formulas below only
        self.uv = sky_frame_uv(dataset.uv_wavelengths)
        noise = np.asarray(dataset.noise_map)
        data = np.asarray(dataset.data)
        self.w_re, self.w_im = 1.0 / noise.real**2, 1.0 / noise.imag**2
        self.d_re, self.d_im = data.real, data.imag
        self.mesh = mesh_operator(inversion, dataset)
        self.n_vis = self.mesh.n_vis
        self.w_stack = np.concatenate([self.w_re, self.w_im])
        self.d_stack = np.concatenate([self.d_re, self.d_im])
        self.wd_stack = self.w_stack * self.d_stack
        self.F = np.asarray(inversion.curvature_matrix)
        self.D = np.asarray(inversion.data_vector)
        self.H = np.asarray(inversion.regularization_matrix)
        self.n_mesh = self.F.shape[0]
        self.n_data = 2 * len(self.d_re)
        self.h_scale = 1.0
        self._cho = cho_factor(self.F + self.H, lower=True, check_finite=False)
        self._MinvD = None            # (F + h H)^-1 D for the current _cho
        self.chi2_const = float(
            np.sum(self.d_re**2 * self.w_re + self.d_im**2 * self.w_im)
        )
        # per-position column terms, LRU (see `_column_terms`)
        self._columns: OrderedDict = OrderedDict()
        entry_bytes = 8 * (2 * self.n_vis + self.n_mesh)
        self._column_cache_max = int(
            min(4096, max(8, COLUMN_CACHE_BYTES // entry_bytes)))
        # lattice terms memoised for the last detection lattice (see `scan`)
        self._lattice = None

    @property
    def A_stack(self) -> np.ndarray:
        """The dense backend's stacked real matrix (dense path only)."""
        return self.mesh.A_stack

    @property
    def A(self) -> np.ndarray:
        """The complex operated mapping matrix, rebuilt on request.

        Raises on the sparse path, which never forms it.
        """
        return self.mesh.A

    def set_regularization_scale(self, factor: float) -> bool:
        """Rescale the regularisation, refactorising the mesh block.

        The prior enters as H = coefficient x C^-1, so the whole matrix scales
        with the coefficient and a retune costs one Cholesky.

        Returns False (leaving the previous factorisation in place) when the
        rescaled matrix is not positive definite.  That is a real regime, not
        a defect: with the prior weakened far enough, F alone is singular
        wherever the mesh has pixels the uv coverage does not constrain, which
        happens as soon as the mesh is comparable in size to the data.
        """
        try:
            cho = cho_factor(
                self.F + float(factor) * self.H, lower=True, check_finite=False
            )
        except (np.linalg.LinAlgError, ValueError):
            return False
        self.h_scale = float(factor)
        self._cho = cho
        self._MinvD = None
        return True

    @property
    def MinvD(self) -> np.ndarray:
        """(F + h H)^-1 D under the current regularisation scale.

        Only the scale changes it, so it is computed once per
        `set_regularization_scale` rather than once per `solve`.
        """
        if self._MinvD is None:
            self._MinvD = cho_solve(self._cho, self.D, check_finite=False)
        return self._MinvD

    # ---- the framework's own quadratic forms, on stacked real columns
    def _curv(self, P: np.ndarray, Q: np.ndarray) -> np.ndarray:
        """P^T W Q for stacked real column sets: P.real^T W_re Q.real + imag."""
        return P.T @ (self.w_stack[:, None] * Q)

    def _point_gram(self, positions, sigmas, P: np.ndarray) -> np.ndarray:
        """C = P^T W P, the point columns' own Gram matrix. (The streamed
        system, which has no P, reads it off the kernel instead.)"""
        return self._curv(P, P)

    def _dvec(self, P: np.ndarray) -> np.ndarray:
        """P^T W d for a stacked real column set."""
        return P.T @ self.wd_stack

    def _stacked_columns(self, ys, xs, sigmas=None) -> np.ndarray:
        """``[Re; Im]`` of the analytic columns at grid positions (ys, xs).

        Built by broadcasting, in the same operation order as
        `point_visibilities` so the values are bitwise identical to it, but
        without a Python loop or a complex intermediate: for one trial
        position the phase is ``-2 pi ((x rad) u + (y rad) v)`` and the column
        is ``[cos; sin]``, times the Gaussian taper where ``sigmas[j] > 0``.
        Peak transient memory is ~32 bytes per visibility per column.
        """
        ys = np.asarray(ys, dtype=float).ravel()
        xs = np.asarray(xs, dtype=float).ravel()
        n = self.n_vis
        phase = np.multiply.outer(self.uv[:, 0], xs * ARCSEC_TO_RAD)
        phase += np.multiply.outer(self.uv[:, 1], ys * ARCSEC_TO_RAD)
        phase *= -2.0 * np.pi
        out = np.empty((2 * n, ys.size))
        np.cos(phase, out=out[:n])
        np.sin(phase, out=out[n:])
        del phase
        if sigmas is not None:
            sigmas = np.asarray(sigmas, dtype=float).ravel()
            for j in np.flatnonzero(sigmas > 0):
                s_rad = sigmas[j] * ARCSEC_TO_RAD
                taper = np.exp(
                    -2.0 * np.pi**2 * s_rad**2
                    * (self.uv[:, 0] ** 2 + self.uv[:, 1] ** 2)
                )
                out[:n, j] *= taper
                out[n:, j] *= taper
        return out

    def columns_for(self, positions, sigma_arcsec=0.0) -> np.ndarray:
        """Complex visibility columns for `positions`; ``sigma_arcsec`` may be
        one width for all or one per column (0 = point)."""
        positions = list(positions)
        if not positions:
            return np.zeros((self.n_vis, 0), dtype=complex)
        sig = np.broadcast_to(
            np.asarray(sigma_arcsec, dtype=float), (len(positions),))
        P = self._stacked_columns(
            [p[0] for p in positions], [p[1] for p in positions], sig)
        return P[: self.n_vis] + 1j * P[self.n_vis:]

    def _column_terms(self, positions, sigmas=None):
        """(P, B, Dp) for the given columns: stacked columns, A^T W P, P^T W d.

        Memoised per column on ``(y, x, sigma)``.  The callers repeat columns
        heavily: `retune_regularization` solves the same positions 20-40
        times while only the prior scale changes, and `refine_position` moves
        one column ~150 times while the others stand still.  The A^T W P
        column (one pass over the whole of `A`) is the expensive part and
        depends on neither, so it is computed once per distinct position.
        The cache is LRU, bounded to `COLUMN_CACHE_BYTES`; positions in use
        are touched on every solve, so they are never the ones evicted.
        """
        positions = list(positions)
        k = len(positions)
        if sigmas is None:
            sigmas = [0.0] * k
        keys = [(float(y), float(x), float(s))
                for (y, x), s in zip(positions, sigmas)]
        missing = [i for i, key in enumerate(keys) if key not in self._columns]
        if missing:
            P_new = self._stacked_columns(
                [keys[i][0] for i in missing], [keys[i][1] for i in missing],
                [keys[i][2] for i in missing])
            B_new = self.mesh.cross(self.w_stack[:, None] * P_new)
            Dp_new = self._dvec(P_new)
            for j, i in enumerate(missing):
                self._columns[keys[i]] = (
                    np.ascontiguousarray(P_new[:, j]), B_new[:, j], Dp_new[j])
            while len(self._columns) > self._column_cache_max:
                self._columns.popitem(last=False)
        P = np.empty((2 * self.n_vis, k))
        B = np.empty((self.n_mesh, k))
        Dp = np.empty(k)
        for j, key in enumerate(keys):
            self._columns.move_to_end(key)
            P[:, j], B[:, j], Dp[j] = self._columns[key]
        return P, B, Dp

    def _lattice_chunk(self, ys, xs, chunk):
        """Chunk size for `scan`: `chunk` if given, else from the memory budget."""
        if chunk is not None:
            return max(1, int(chunk))
        per_column = 32 * self.n_vis
        return int(max(16, min(ys.size, SCAN_CHUNK_BYTES // per_column)))

    def _lattice_terms(self, ys, xs, chunk):
        """Per-chunk ``(Pw, b, dp, c)`` for a detection lattice, memoised.

        `scan` needs, for every trial column p_j: ``b_j = A^T W p_j``,
        ``dp_j = p_j^T W d`` and ``c_j = p_j^T W p_j``.  None of these depends
        on the points already accepted or on the regularisation scale, yet the
        detection loop rescans the same lattice once per candidate (5-8 times
        for a two-point field), and the ``A^T W P`` GEMM is the bulk of a scan
        (2 n_vis n_mesh n_lattice flops: 4.7e11 at 1e5 visibilities, 576 mesh
        pixels and a 64x64 lattice).  So the terms are kept for the most
        recent lattice.  The weighted columns ``Pw`` themselves are kept too
        when they fit the budget -- at 500 visibilities a 48x48 lattice is
        35 MB -- because the rows of the accepted points against the lattice
        need them; otherwise they are rebuilt from cos/sin, which is cheap
        next to the GEMM.

        Returns ``(entries, keep_Pw)`` with ``entries`` a dict ``lo -> (Pw or
        None, b, dp, c)``, filled lazily by `scan`.
        """
        L = ys.size
        lat = self._lattice
        if (
            lat is not None and lat["chunk"] == chunk
            and np.array_equal(lat["ys"], ys) and np.array_equal(lat["xs"], xs)
        ):
            return lat["entries"], lat["keep_Pw"]
        terms_bytes = 8 * L * (self.n_mesh + 2)
        keep_terms = terms_bytes <= SCAN_CHUNK_BYTES
        keep_Pw = keep_terms and terms_bytes + 16 * self.n_vis * L <= SCAN_CHUNK_BYTES
        entries: dict = {}
        if keep_terms:
            self._lattice = dict(ys=ys.copy(), xs=xs.copy(), chunk=chunk,
                                 entries=entries, keep_Pw=keep_Pw)
        else:
            self._lattice = None
        return entries, keep_Pw

    def scan(self, positions, ys, xs, chunk: int | None = None):
        """Exact amplitude and significance of adding *one* point, everywhere.

        This is the detector.  The obvious alternative -- take the peak of the
        residual dirty image -- fails badly, because by construction the mesh
        fit has already been driven to chi^2 = N and has absorbed much of the
        compact source into itself; what is left is sidelobe structure, and
        detection wanders off to it.  Here the question asked at every trial
        position is the right one: *how much would chi^2 drop if a point were
        added here*, with the mesh (and any points already accepted) free to
        re-adjust.

        With the mesh block eliminated, one extra column j gives exactly

            a_j = r_j / s_j,   Var(a_j) = 1 / s_j,   a_j / sd(a_j) = r_j/sqrt(s_j)

        where s_j = C_jj - b_j^T M^-1 b_j, r_j = Dp_j - b_j^T M^-1 D and
        M = F + H.  This is a matched filter that already accounts for the
        mesh's ability to mimic a point, and it costs one BLAS call per chunk.
        (r_j^2/s_j is the drop in the *penalised* objective chi^2 + s^T H s,
        not in chi^2 itself -- the regularisation term moves too.)

        The lattice is processed in chunks sized from `SCAN_CHUNK_BYTES`
        (``chunk`` overrides); the lattice-only terms are memoised across
        calls, see `_lattice_terms`.  With accepted points the bordered block
        M is assembled from the cached column terms rather than from
        ``hstack([A, P0])`` -- that copied all of `A` per scan.  M carries a
        1e-12 relative ridge and is factorised here even when there are no
        accepted points, where `self._cho` would do: dropping the ridge would
        change the result at the 1e-12 level and the factorisation costs
        ~5 ms at 576 mesh pixels, so identical output was preferred.

        Returns (amplitude, significance), both flat arrays over the lattice.
        """
        ys = np.asarray(ys, dtype=float).ravel()
        xs = np.asarray(xs, dtype=float).ravel()
        chunk = self._lattice_chunk(ys, xs, chunk)
        entries, keep_Pw = self._lattice_terms(ys, xs, chunk)

        if positions:
            P0, B0, Dp0 = self._column_terms(positions)
            P0w = self.w_stack[:, None] * P0
            M = np.block([
                [self.F + self.h_scale * self.H, B0],
                [B0.T, P0.T @ P0w],
            ])
            D_eff = np.concatenate([self.D, Dp0])
        else:
            P0 = None
            M = self.F + self.h_scale * self.H
            D_eff = self.D
        M = M + np.eye(M.shape[0]) * 1e-12 * max(np.trace(M), 1e-30)
        cho = cho_factor(M, lower=True, check_finite=False)
        MinvD = cho_solve(cho, D_eff, check_finite=False)

        # every cross-term at once when the backend can (see `cross_on_grid`)
        on_grid = getattr(self.mesh, "cross_on_grid", None)
        b_all = None if on_grid is None else on_grid(ys, xs)

        amp = np.empty(ys.size)
        sig = np.empty(ys.size)
        for lo in range(0, ys.size, chunk):
            hi = min(lo + chunk, ys.size)
            hit = entries.get(lo)
            if hit is None or (hit[0] is None and P0 is not None):
                P = self._stacked_columns(ys[lo:hi], xs[lo:hi])
                Pw = self.w_stack[:, None] * P
                if hit is None:
                    b = (
                        b_all[:, lo:hi] if b_all is not None
                        else self.mesh.cross(Pw)
                    )
                    dp = self._dvec(P)
                    c = np.einsum("ij,ij->j", P, Pw)
                    if self._lattice is not None:
                        entries[lo] = (Pw if keep_Pw else None, b, dp, c)
                else:
                    _, b, dp, c = hit
                del P
            else:
                Pw, b, dp, c = hit
            # the accepted points' rows against this chunk: P0^T W P
            B = b if P0 is None else np.vstack([b, P0.T @ Pw])
            r = dp - B.T @ MinvD
            MinvB = cho_solve(cho, B, check_finite=False)
            sch = c - np.einsum("ij,ij->j", B, MinvB)
            sch = np.maximum(sch, 1e-30)
            amp[lo:hi] = r / sch
            sig[lo:hi] = np.abs(r) / np.sqrt(sch)
        return amp, sig

    def chi_squared_with_width(self, positions, index, sigma_arcsec) -> float:
        """chi^2 with one component widened to a Gaussian of this sigma."""
        sigmas = [0.0] * len(positions)
        sigmas[index] = float(sigma_arcsec)
        return self.solve(positions, sigmas=sigmas)[2]

    def solve(
        self, positions, sigmas=None
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """Solve for (mesh values, point amplitudes, chi^2, amplitude covariance).

        ``sigmas`` optionally widens columns to Gaussians (0 = point); it is
        how `chi_squared_with_width` asks its question through the same code.
        """
        if not positions:
            s = self.MinvD
            chi2 = self.chi2_const + s @ self.F @ s - 2.0 * s @ self.D
            return s, np.array([]), float(chi2), np.zeros((0, 0))

        P, B, Dp = self._column_terms(positions, sigmas)
        C = self._point_gram(positions, sigmas, P)

        # Schur complement: eliminate the mesh block, which is already factorised
        MinvB = cho_solve(self._cho, B, check_finite=False)
        MinvD = self.MinvD
        S = C - B.T @ MinvB
        rhs = Dp - B.T @ MinvD
        # a tiny ridge keeps two coincident points from making S singular
        S_reg = S + np.eye(S.shape[0]) * 1e-10 * max(np.trace(S), 1e-30)
        a = np.linalg.solve(S_reg, rhs)
        s = MinvD - MinvB @ a
        theta = np.concatenate([s, a])
        F_aug = np.block([[self.F, B], [B.T, C]])
        D_aug = np.concatenate([self.D, Dp])
        chi2 = self.chi2_const + theta @ F_aug @ theta - 2.0 * theta @ D_aug
        # S^-1 is the amplitudes' covariance, mesh uncertainty marginalised out
        return s, a, float(chi2), np.linalg.inv(S_reg)

    def chi_squared(self, positions) -> float:
        return self.solve(positions)[2]

    def log_evidence(self, positions):
        """(mesh, amplitudes, amplitude covariance, ln Z) at the current scale.

        The evidence of the joint mesh + point model with no prior on the
        amplitudes, up to a constant that does not depend on the scale:

            ln Z = -1/2 [chi^2 + s^T H s + ln det(F + H) + ln det S - ln det H]

        ln det(F + H) + ln det S is the log determinant of the whole bordered
        matrix [[F+H, B], [B^T, C]], split the way `solve` eliminates the mesh;
        ln det H is taken as n_mesh ln(scale), dropping ln det H0, which is
        the same at every scale. For comparing scales only -- the absolute
        value is not the mesh-only `LinearSystem.log_evidence`.
        """
        mesh, amps, chi2, Saa = self.solve(positions)
        H = self.h_scale * self.H
        log_det_FH = 2.0 * np.sum(np.log(np.diag(self._cho[0])))
        log_det_S = -np.linalg.slogdet(Saa)[1] if len(amps) else 0.0
        log_det_H = self.n_mesh * np.log(self.h_scale)
        z = -0.5 * (chi2 + mesh @ H @ mesh + log_det_FH + log_det_S - log_det_H)
        return mesh, amps, Saa, float(z)

    def model_visibilities(self, mesh_values, positions, amplitudes) -> np.ndarray:
        vis = self.mesh.forward(mesh_values)
        if len(positions):
            vis = vis + self.columns_for(positions) @ amplitudes
        return vis


def refine_position(
    system: AugmentedSystem,
    positions: list,
    index: int,
    step: float,
    n_steps: int = 2,
) -> tuple[float, float]:
    """Optimise one point's position, amplitudes profiled out analytically.

    A coarse scan on a sub-pixel lattice, then Nelder-Mead.  The scan matters:
    chi^2(position) oscillates on the scale of the synthesised beam, so a
    local method started at the wrong fringe converges to the wrong peak.
    """
    y0, x0 = positions[index]

    def chi2_at(y, x):
        trial = list(positions)
        trial[index] = (y, x)
        return system.chi_squared(trial)

    offsets = np.arange(-n_steps, n_steps + 1) * step
    best = (chi2_at(y0, x0), y0, x0)
    for dy in offsets:
        for dx in offsets:
            if dy == 0 and dx == 0:
                continue
            c = chi2_at(y0 + dy, x0 + dx)
            if c < best[0]:
                best = (c, y0 + dy, x0 + dx)
    _, ys, xs = best
    res = minimize(
        lambda p: chi2_at(p[0], p[1]), np.array([ys, xs]),
        method="Nelder-Mead",
        options={"xatol": step / 20.0, "fatol": 1e-3, "maxfev": 120},
    )
    return (float(res.x[0]), float(res.x[1])) if res.success else (ys, xs)


DEFAULT_RESOLVED_DELTA_CHI2 = 9.0

# Gaussian widths tried when asking "is this candidate actually a point?",
# as fractions of the synthesised beam's sigma.
_WIDTH_FRACTIONS = (0.15, 0.3, 0.5, 0.75, 1.0, 1.5)


def unresolved_test(
    system: AugmentedSystem,
    positions: list,
    index: int,
    beam_fwhm: float,
    delta_chi2: float = DEFAULT_RESOLVED_DELTA_CHI2,
) -> tuple[bool, float, float]:
    """Is component `index` consistent with being a true point source?

    A delta and a small Gaussian describe an unresolved source equally well,
    so letting the width float should buy nothing.  A *resolved* feature --
    for instance the central cusp of an exponential disc, which the smoothed
    mesh cannot render and which a delta would otherwise be recruited to
    absorb -- is fitted markedly better once the width is free.

    Returns (unresolved, best_sigma_arcsec, delta_chi2_gained).
    """
    chi2_point = system.chi_squared(positions)
    sigma_beam = beam_fwhm / 2.3548
    best, best_sigma = chi2_point, 0.0
    for frac in _WIDTH_FRACTIONS:
        s = frac * sigma_beam
        c = system.chi_squared_with_width(positions, index, s)
        if c < best:
            best, best_sigma = c, s
    gain = chi2_point - best
    return gain < delta_chi2, best_sigma, gain


def detection_lattice(geometry) -> tuple[np.ndarray, np.ndarray]:
    """Trial positions for the detector: the product grid, in grid (y, x)."""
    n = geometry.shape_native[0]
    pix = geometry.pixel_scale
    iy, ix = np.mgrid[0:n, 0:n]
    return (((n - 1) / 2 - iy) * pix).ravel(), ((ix - (n - 1) / 2) * pix).ravel()


def _best_candidate(system, accepted, ys, xs, excluded, radius):
    """Most significant *positive* trial position, avoiding earlier tries.

    The exclusion is ``<= radius``: with no beam size the radius is 0, and a
    strict ``<`` then excluded nothing, so a rejected lattice point was picked
    again on every iteration until the loop budget ran out.  At radius 0 the
    lattice point itself is now excluded (its own distance is exactly 0).
    """
    amp, sig = system.scan(accepted, ys, xs)
    score = np.where(amp > 0, sig, -np.inf)
    for (ey, ex) in excluded:
        score[np.hypot(ys - ey, xs - ex) <= radius] = -np.inf
    j = int(np.argmax(score))
    if not np.isfinite(score[j]):
        return None
    return (float(ys[j]), float(xs[j]))



def augmented_structure_ratio(
    system: AugmentedSystem, positions: list, imager,
) -> float | None:
    """The structure ratio of the mesh *plus* point components.

    The same statistic `--criterion structure` bisects on -- the residual
    dirty image's rms against what white residuals of this chi^2 would give
    (`fitting._structure_ratio`) -- but of the combined model. The criterion's
    own search only ever sees the mesh, so the point's flux sits in its
    residual; see `retune_regularization`.
    """
    from . import fitting

    try:
        mesh, amps, chi2, _ = system.solve(positions)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if hasattr(system, "residual_dirty_image"):     # streamed: image plane only
        resid_map = system.residual_dirty_image(mesh, positions, amps, imager)
        ratio = fitting._structure_ratio_from_map(
            resid_map, chi2, imager, system.n_data)
        return float(ratio) if np.isfinite(ratio) else None
    model = system.model_visibilities(mesh, positions, amps)
    resid = (system.d_re + 1j * system.d_im) - model
    ratio = fitting._structure_ratio(resid, chi2, imager, system.n_data)
    return float(ratio) if np.isfinite(ratio) else None


def retune_regularization(
    system: AugmentedSystem, positions: list, chi2_target: float = 1.0,
    max_iter: int = 40, min_factor: float = 1e-8, max_factor: float = 1e12,
    criterion: str = "discrepancy", imager=None,
) -> float:
    """Re-hit the criterion now that point components carry some of the flux.

    ``criterion="discrepancy"`` re-hits chi^2 = target*N;
    ``criterion="structure"`` re-hits a structure ratio of 1 for the combined
    (mesh + point) residual, which needs the ``imager``.

    The structure form is the one that matters on large datasets, and it was
    missing: the retune ran only under `discrepancy`, whose chi^2 is flat on
    anything big (Teresa's 1.8e7 data: chi^2/N 0.99995-1.00076 over twelve
    decades of the coefficient). Everywhere else the coefficient stayed where
    the *mesh-only* search left it -- and that search tunes the prior to let
    the mesh chase the point's residual. With the point taking that flux the
    prior is then decades too weak and the mesh fits noise: on a mock with a
    true 10 mJy point the delivered structure ratio was 0.14, and still only
    0.66 with the prior 1e4 x stronger (`claude/central-point-mock-
    reproduction.md`). Teresa's 0.40 is the same thing.

    The regularisation strength was chosen for the mesh alone.  A point
    absorbs signal the mesh had been straining to reproduce, so the same
    strength leaves the combined fit *below* the target -- the extended model
    keeps freedom it no longer needs and spends it on noise.  chi^2 rises
    monotonically with the strength, so a bracket-and-bisect on the scale
    factor restores the criterion.  Returns the factor applied to the prior
    coefficient; 1.0 means the retune was abandoned and nothing changed.

    Every step goes through `set_regularization_scale`, which refuses a
    factorisation that is not positive definite: weakening the prior too far
    makes F singular whenever the mesh has pixels the uv coverage does not
    constrain.  The bracket stops there rather than crashing.
    """
    if criterion == "structure":
        if imager is None:
            raise ValueError("a structure retune needs the dirty imager")
        target = 1.0
        what = "a structure ratio of 1"

        def chi2_at(factor) -> float | None:
            # the metric, whichever it is; the name is kept from when it was
            # always chi^2, and both rise monotonically with the prior
            if not system.set_regularization_scale(factor):
                return None
            return augmented_structure_ratio(system, positions, imager)
    elif criterion == "discrepancy":
        target = chi2_target * system.n_data
        what = f"chi^2 = {chi2_target:.2f} N"

        def chi2_at(factor) -> float | None:
            if not system.set_regularization_scale(factor):
                return None
            try:
                return system.chi_squared(positions)
            except (np.linalg.LinAlgError, ValueError):
                return None
    else:
        raise ValueError(f"cannot retune on criterion {criterion!r}")

    def give_up(reason: str) -> float:
        system.set_regularization_scale(1.0)
        logger.warning(
            "  could not restore %s with point components present (%s); "
            "keeping the mesh-only regularisation", what, reason,
        )
        return 1.0

    start = chi2_at(1.0)
    if start is None:
        return give_up("the mesh-only system does not factorise")

    if start > target:
        # too stiff already: loosen, but only as far as F stays invertible
        lo, hi = 1.0, 1.0
        while lo > min_factor:
            trial = lo * 0.1
            c = chi2_at(trial)
            if c is None:
                return give_up(
                    f"the prior cannot be weakened below {lo:.1e}x without "
                    "the curvature matrix becoming singular"
                )
            lo = trial
            if c <= target:
                break
        else:
            return give_up("the floor on the scale factor was reached")
    else:
        lo, hi = 1.0, 1.0
        while hi < max_factor:
            hi *= 10.0
            c = chi2_at(hi)
            if c is None:
                return give_up(f"the system stops factorising above {hi:.1e}x")
            if c >= target:
                break
        else:
            return give_up("the ceiling on the scale factor was reached")

    for _ in range(max_iter):
        mid = np.sqrt(lo * hi)
        c = chi2_at(mid)
        if c is None:
            break
        if c < target:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1.01:
            break
    factor = float(np.sqrt(lo * hi))
    if not system.set_regularization_scale(factor):
        return give_up("the final factor does not factorise")
    return factor


def fit_point_sources(
    inversion,
    dataset,
    geometry,
    positions=None,
    significance: float = DEFAULT_SIGNIFICANCE,
    max_points: int = DEFAULT_MAX_POINTS,
    refine: bool = True,
    dirty_imager=None,
    beam_fwhm: float | None = None,
    resolved_delta_chi2: float = DEFAULT_RESOLVED_DELTA_CHI2,
    retune: bool = True,
    chi2_target: float = 1.0,
    retune_criterion: str = "discrepancy",
    check_positions: bool = True,
    system: AugmentedSystem | None = None,
):
    """Fit analytic point components alongside the pixelized model.

    Parameters
    ----------
    system
        A prebuilt bordered system, used instead of building one from
        ``inversion`` and ``dataset`` -- the streamed path passes a
        `streamed_points.StreamedAugmentedSystem`, with ``dirty_imager`` the
        kernel imager its structure retune reads.
    positions
        Optional list of (dRA, dDec) offsets in arcsec.  Supplied positions are
        kept (and refined, if ``refine``) regardless of significance -- the
        user asked for them.  If ``None``, candidates are detected from the
        residual map and each is kept only if it clears ``significance``
        *and* passes the unresolved test.
    beam_fwhm
        Synthesised beam FWHM [arcsec].  Sets the minimum separation between
        detections and the width scale of the unresolved test.  Auto-detection
        without it is far more trigger-happy, so it is strongly recommended.
    retune_criterion
        What the regularisation is re-tuned to once points are present:
        ``"discrepancy"`` (chi^2 = target N) or ``"structure"`` (a structure
        ratio of 1 for the combined residual).
    check_positions
        For supplied ``positions``: drop any that come back negative, and warn
        when one does not look unresolved. Off for the per-channel fits of a
        cube, whose positions come from the MFS pass and whose flux may
        legitimately scatter negative in a line-free channel -- dropping those
        would bias the spectrum.
    dirty_imager
        A `beam.DirtyImager` for the dataset.  Used only when ``beam_fwhm`` is
        not given: the FWHM is then taken as the geometric mean of the fitted
        dirty-beam axes, exactly as `api.run` derives the value it passes as
        ``beam_fwhm``.  (This argument was accepted and ignored until 1 Sep
        2026, so a caller passing only the imager got the trigger-happy
        beam-less detection without being told.)
    """
    if beam_fwhm is None and dirty_imager is not None:
        from .beam import fit_beam

        b = fit_beam(dirty_imager.dirty_beam, geometry.pixel_scale)
        beam_fwhm = float(np.sqrt(b.bmaj_arcsec * b.bmin_arcsec))
    if system is None:
        system = AugmentedSystem(inversion, dataset)

    if retune and retune_criterion == "structure" and dirty_imager is None:
        from .beam import DirtyImager

        dirty_imager = DirtyImager(dataset)

    def _retune(points_now):
        return retune_regularization(
            system, points_now, chi2_target,
            criterion=retune_criterion, imager=dirty_imager,
        )

    def _metric_now():
        if retune_criterion == "structure":
            r = augmented_structure_ratio(system, accepted, dirty_imager)
            return "structure ratio", (float("nan") if r is None else r)
        return "chi2/N", system.chi_squared(accepted) / system.n_data
    pixel = geometry.pixel_scale
    accepted: list = []
    user_flags: list = []

    if positions:
        grid_positions = [sky_to_grid(*p) for p in positions]
        for i in range(len(grid_positions)):
            if refine:
                grid_positions[i] = refine_position(
                    system, grid_positions, i, step=pixel / 2.0
                )
        accepted = grid_positions
        user_flags = [True] * len(accepted)
    else:
        # Detect: take the strongest residual peak, fit it, and keep it only if
        # it is both significant and genuinely unresolved.  Two guards matter
        # here.  Without a minimum separation, several deltas stack inside one
        # beam and split a single feature between them; without the unresolved
        # test, deltas are recruited to absorb the central cusp of a smooth
        # source that the mesh cannot render.  Both were seen in practice.
        beam = float(beam_fwhm) if beam_fwhm else 0.0
        min_separation = 0.75 * beam
        excluded: list = []
        lat_y, lat_x = detection_lattice(geometry)
        for _ in range(max_points + 3):
            if len(accepted) >= max_points:
                break
            peak = _best_candidate(
                system, accepted, lat_y, lat_x, excluded, min_separation
            )
            if peak is None:
                break
            trial = accepted + [peak]
            if refine:
                trial[-1] = refine_position(system, trial, len(trial) - 1,
                                            step=pixel / 2.0)
            # exclude both the lattice pick and where refinement took it:
            # otherwise a rejected candidate is found again from the next
            # lattice point just outside the exclusion radius, and refinement
            # walks straight back to the same minimum
            excluded.extend([peak, trial[-1]])
            sky = grid_to_sky(*trial[-1])
            _, amps, _, cov = system.solve(trial)
            sig = abs(amps[-1]) / np.sqrt(max(cov[-1, -1], 1e-300))
            if amps[-1] <= 0:
                # a negative "source" is the fit patching a trough, not sky
                logger.info(
                    "  candidate at dRA %.3f\", dDec %.3f\" rejected: "
                    "negative amplitude (%.3g Jy)", *sky, amps[-1],
                )
                continue
            if sig < significance:
                logger.info(
                    "  candidate at dRA %.3f\", dDec %.3f\" rejected: "
                    "%.1f sigma < %.1f", *sky, sig, significance,
                )
                break
            gain = 0.0
            if beam > 0:
                ok, best_sigma, gain = unresolved_test(
                    system, trial, len(trial) - 1, beam, resolved_delta_chi2
                )
                if not ok:
                    logger.info(
                        "  candidate at dRA %.3f\", dDec %.3f\" rejected: "
                        "resolved (a %.3f\" sigma Gaussian fits better by "
                        "delta chi2 = %.1f)", *sky, best_sigma, gain,
                    )
                    continue
            accepted = trial
            user_flags.append(False)
            logger.info(
                "  point source accepted at dRA %.3f\", dDec %.3f\": "
                "%.4g Jy (%.1f sigma, unresolved: widening gains only "
                "delta chi2 = %.1f)", *sky, amps[-1], sig, gain,
            )

    # With points present, three things have to settle together: the
    # regularisation strength (the points took flux the mesh was straining to
    # reproduce, so chi^2 falls below target), the positions (refined under
    # the pre-retune prior, and a stiffer mesh moves where the best position
    # is), and which candidates still clear the significance cut (the retune
    # changes the errors).  Each depends on the others, so iterate.
    #
    # Skipping the re-polish was a real bug: at high S/N it left amplitudes
    # read off stale positions, 20% flux errors with 30 mas offsets.
    factor = 1.0
    if accepted:
        chi2_before = system.chi_squared(accepted) / system.n_data
        metric_name, metric_before = _metric_now()
        for _ in range(3):
            if retune:
                factor = _retune(accepted)
            if not refine or factor == 1.0:
                break
            moved = 0.0
            for i in range(len(accepted)):
                before = accepted[i]
                accepted[i] = refine_position(
                    system, accepted, i, step=pixel / 2.0
                )
                moved = max(moved, float(np.hypot(
                    accepted[i][0] - before[0], accepted[i][1] - before[1])))
            if moved < 0.01 * pixel:
                break
        # the loop can exit on a position move, which leaves chi^2 below the
        # target again -- so always finish on a retune, never on a refine
        if retune:
            factor = _retune(accepted)
        if retune:
            logger.info(
                "  regularisation rescaled by %.3g with point components "
                "present (%s %.3f -> %.3f)", factor, metric_name,
                metric_before, _metric_now()[1],
            )
        elif chi2_before < 0.9 * chi2_target:
            logger.info(
                "  chi2/N is %.3f with the point components and no retune: "
                "the mesh keeps freedom it no longer needs. Drop "
                "point_retune=False to re-impose chi^2 = %.2f N.",
                chi2_before, chi2_target,
            )

    mesh, amps, chi2, cov = system.solve(accepted)

    # Candidates were accepted on their significance under the pre-retune
    # prior.  The retune changes the errors, so apply the cut again and drop
    # anything that no longer clears it -- at high S/N this is what removes
    # the last spurious detection, which fell from 20 sigma to 3.
    if accepted and not positions:
        while len(accepted) > 0:
            errs = np.sqrt(np.clip(np.diag(cov), 0.0, None))
            sigs = np.where(
                errs > 0, np.abs(amps) / np.maximum(errs, 1e-300), np.inf)
            # a sign flip is as disqualifying as a low significance: the
            # amplitude is re-solved at the retuned prior, and a component
            # that has gone negative is patching a trough, not a source
            sigs = np.where(np.asarray(amps) > 0, sigs, -1.0)
            weakest = int(np.argmin(sigs))
            if sigs[weakest] >= significance:
                break
            logger.info(
                "  point at dRA %.3f\", dDec %.3f\" dropped after the "
                "regularisation retune: %s",
                *grid_to_sky(*accepted[weakest]),
                f"amplitude went negative ({amps[weakest]:.3g} Jy)"
                if amps[weakest] <= 0 else
                f"{sigs[weakest]:.1f} sigma < {significance:.1f}",
            )
            del accepted[weakest]
            if weakest < len(user_flags):
                del user_flags[weakest]
            if accepted and retune:
                factor = _retune(accepted)
            mesh, amps, chi2, cov = system.solve(accepted)

    # User positions are kept whatever their significance -- the user asked
    # for them -- but not whatever their sign. This branch used to have no
    # check at all, so a user point came back at -4.3 mJy and 41.6 sigma on
    # Teresa's field (|flux| 45% of the peak) and was delivered without a
    # word, while auto-detection rejects the same thing twice over. On mocks a
    # negative component at a user position is the signature of a *resolved*
    # compact source: the mesh already describes it and overshoots slightly
    # at the centre, and the delta models that shape error. It stays negative
    # at every prior strength, so no retune rescues it.
    if accepted and positions and check_positions:
        while accepted and np.min(amps) <= 0:
            i = int(np.argmin(amps))
            err = float(np.sqrt(max(cov[i, i], 0.0)))
            logger.warning(
                "the point component at dRA %.3f\", dDec %.3f\" came back "
                "with a negative flux (%.3g +- %.2g Jy) and has been dropped. "
                "A negative component is the fit patching a dip, not a "
                "source. Two usual causes: the source there is resolved (the "
                "pixelized model already describes it, overshoots slightly at "
                "its centre, and the point models that shape error), or the "
                "position is a fraction of a beam off a real point and the "
                "refinement, which only searches +-1 pixel, settled on the "
                "trough beside it. If the position is approximate, "
                "--point-sources (auto-detection) searches the whole field.",
                *grid_to_sky(*accepted[i]), amps[i], err,
            )
            del accepted[i]
            if i < len(user_flags):
                del user_flags[i]
            if accepted and retune:
                factor = _retune(accepted)
            mesh, amps, chi2, cov = system.solve(accepted)
        if not accepted and system.h_scale != 1.0:
            # nothing left for a retuned prior to be tuned against
            system.set_regularization_scale(1.0)
            factor = 1.0
            mesh, amps, chi2, cov = system.solve(accepted)
        # and say when a kept one does not look like a point
        if beam_fwhm:
            for i in range(len(accepted)):
                ok, best_sigma, gain = unresolved_test(
                    system, accepted, i, float(beam_fwhm), resolved_delta_chi2)
                if not ok:
                    logger.warning(
                        "the point component at dRA %.3f\", dDec %.3f\" does "
                        "not look unresolved: a Gaussian of FWHM %.3g\" "
                        "(%.2f beams) fits better by delta chi2 = %.1f. Its "
                        "flux is then split between the point and the "
                        "pixelized model by the prior rather than by the data, "
                        "so read it as a lower limit on the compact flux.",
                        *grid_to_sky(*accepted[i]), 2.3548 * best_sigma,
                        2.3548 * best_sigma / float(beam_fwhm), gain,
                    )

    points = [
        PointSource(
            *grid_to_sky(y, x), flux=float(a),
            flux_error=float(np.sqrt(max(cov[i, i], 0.0))),
            user_supplied=user_flags[i] if i < len(user_flags) else False,
        )
        for i, ((y, x), a) in enumerate(zip(accepted, amps))
    ]
    return PointSolution(
        system=system, mesh_values=mesh, points=points, chi_squared=chi2,
        grid_positions=accepted, amplitudes=amps, amplitude_covariance=cov,
        regularization_factor=factor,
        retune_criterion=retune_criterion if retune else None,
    )


@dataclass
class PointSolution:
    """The combined pixelized + point-source solution."""

    system: AugmentedSystem
    mesh_values: np.ndarray
    points: list
    chi_squared: float
    grid_positions: list
    amplitudes: np.ndarray
    amplitude_covariance: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    regularization_factor: float = 1.0
    #: what the factor was tuned to -- "discrepancy", "structure", or None
    #: when there was no retune. The search's own criterion in
    #: `prior_scan.json` can differ (e.g. "structure->evidence").
    retune_criterion: str | None = None

    @property
    def model_visibilities(self) -> np.ndarray:
        return self.system.model_visibilities(
            self.mesh_values, self.grid_positions, self.amplitudes
        )

    @property
    def total_point_flux(self) -> float:
        return float(np.sum([p.flux for p in self.points]))

    def as_dict(self) -> dict:
        return {
            "n_points": len(self.points),
            "total_point_flux_jy": self.total_point_flux,
            "chi_squared": float(self.chi_squared),
            "regularization_rescaled_by": float(self.regularization_factor),
            "regularization_retuned_on": (
                self.retune_criterion if self.regularization_factor != 1.0
                else None
            ),
            "points": [p.as_dict() for p in self.points],
        }


def restore_points(
    image_shape, pixel_scale, points, beam, existing=None
) -> np.ndarray:
    """Add point sources to a restored image as beam-shaped Gaussians.

    Evaluated analytically at the fitted sub-pixel position -- the restoring
    beam is smooth, so unlike the model grid this placement is exact.
    """
    from .beam import SIGMA_TO_FWHM

    ny, nx = image_shape
    out = np.zeros(image_shape) if existing is None else np.array(existing)
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    smaj = beam.bmaj_arcsec / SIGMA_TO_FWHM
    smin = beam.bmin_arcsec / SIGMA_TO_FWHM
    theta = np.radians(beam.bpa_deg)
    ct, st = np.cos(theta), np.sin(theta)
    for p in points:
        dy = (cy - yy) * pixel_scale - p.d_dec
        dx = (xx - cx) * pixel_scale - (-p.d_ra)
        xr = dx * ct + dy * st
        yr = -dx * st + dy * ct
        out += p.flux * np.exp(-0.5 * ((xr / smin) ** 2 + (yr / smaj) ** 2))
    return out


class PointAugmentedFit:
    """Adapter presenting a point-augmented solution like a plain `SingleFit`.

    Delegates everything to the underlying mesh fit except the quantities the
    point components change: the mesh values, the model visibilities, chi^2,
    and the mesh uncertainty (which must now be marginalised over the point
    amplitudes).
    """

    def __init__(self, single_fit, solution: PointSolution):
        self._sf = single_fit
        self.solution = solution

    def __getattr__(self, item):          # geometry, scan, positive_only, ...
        return getattr(self._sf, item)

    @property
    def prior(self) -> dict:
        """The prior that produced *this* fit, retune included.

        `retune_regularization` re-imposes chi^2 = N once the points carry the
        compact flux, by scaling H by `regularization_factor` -- so the prior
        actually delivered has coefficient x factor, and the factor is
        routinely large (334 on the demo mock, 8e6 on the knot mock).

        Delegating this to the mesh-only fit, as everything else here does,
        therefore misreported the delivered prior by that factor in
        `fit_parameters.json`, and handed cube mode a coefficient hundreds of
        times too weak to freeze into its channels. `SingleFit.coefficient`
        and the `REGCOEF` header follow this property, so they are corrected
        with it.
        """
        prior = dict(self._sf.prior)
        factor = float(getattr(self.solution, "regularization_factor", 1.0))
        if "coefficient" in prior and factor != 1.0:
            prior["coefficient"] = float(prior["coefficient"]) * factor
        return prior

    @property
    def coefficient(self) -> float:
        """The delivered prior strength -- retune included.

        Not inherited: `SingleFit.coefficient` reads the *mesh* fit's own
        `prior`, so delegating it would report the un-retuned value even
        though `prior` above is corrected. `REGCOEF` in the FITS headers
        comes through here.
        """
        return float(self.prior["coefficient"])

    @property
    def points(self) -> list:
        return self.solution.points

    @property
    def chi_squared(self) -> float:
        return self.solution.chi_squared

    @property
    def model_visibilities(self) -> np.ndarray:
        return self.solution.model_visibilities

    @property
    def model_mesh_image(self) -> np.ndarray:
        geom = self._sf.geometry
        if getattr(geom, "mesh", None) is not None:
            # an irregular mesh has no grid: its values, one per point
            return np.asarray(self.solution.mesh_values)
        k2 = (geom.shape_native[0] // geom.mesh_shape[0]) ** 2
        return self.solution.mesh_values.reshape(geom.mesh_shape) * k2

    @property
    def model_image(self) -> np.ndarray:
        """The *extended* model on the product grid; points are separate."""
        return self._mesh_image(self.solution.mesh_values)

    @property
    def sampling_covariance(self) -> np.ndarray:
        """Estimator covariance under the (possibly rescaled) regularisation."""
        sysm = self.solution.system
        if not self.solution.grid_positions:
            return self._sf.sampling_covariance
        M_inv = cho_solve(sysm._cho, np.eye(sysm.n_mesh), check_finite=False)
        return M_inv @ sysm.F @ M_inv

    @functools.cached_property
    def model_uncertainty(self) -> np.ndarray:
        """`SingleFit.model_uncertainty` from *this* fit's mesh covariance.

        Delegating it, as everything else here is, propagated the mesh-only
        fit's (F+H)^-1: before the point retune, so with a prior weaker by the
        retune factor, and without the point amplitudes marginalised out. On
        the demo S/N series that made `uncertainty.fits` 30x too large at
        300 sigma, where the retune is largest, while `snr.fits` (built from
        `posterior_covariance` here) was right.
        """
        return self._sf._propagate(self.posterior_covariance)

    @functools.cached_property
    def model_uncertainty_sampling(self) -> np.ndarray:
        return self._sf._propagate(self.sampling_covariance)

    def model_uncertainty_statistical(self, deblock: bool = True):
        """`SingleFit.model_uncertainty_statistical` on `model_uncertainty` above."""
        from .fitting import SingleFit

        return SingleFit.model_uncertainty_statistical(self, deblock)

    def _mesh_image(self, mesh_values: np.ndarray) -> np.ndarray:
        """Mesh values on the product grid, through the mesh's mapping matrix."""
        import autogalaxy as ag

        for obj, _ in self._sf.fit.inversion.reconstruction_dict.items():
            if type(obj).__name__ == "Mapper":
                from .fitting import mesh_mapping, primary_beam_slim_of

                slim = mesh_mapping(obj, primary_beam_slim_of(self._sf.fit.dataset)) \
                    @ np.asarray(mesh_values)
                return np.asarray(
                    ag.Array2D(
                        values=slim, mask=self._sf.fit.dataset.real_space_mask
                    ).native
                )
        raise RuntimeError("no mesh in the inversion")

    def _joint_covariance(self) -> np.ndarray:
        """Covariance of (mesh values, point amplitudes) at the delivered prior."""
        sysm, sol = self.solution.system, self.solution
        _, B, _ = sysm._column_terms(sol.grid_positions)
        MinvB = cho_solve(sysm._cho, B, check_finite=False)
        Caa = np.asarray(sol.amplitude_covariance)
        Csa = -MinvB @ Caa
        return np.block([[self.posterior_covariance, Csa], [Csa.T, Caa]])

    @functools.cached_property
    def bayesian_posterior(self) -> dict:
        """`SingleFit.bayesian_posterior` with the point amplitudes in it.

        For each strength lambda on the evidence grid the mesh and the
        amplitudes are solved together (positions held at the fitted ones,
        unconstrained, no prior on the amplitudes), and the evidence is

            ln Z = -1/2 [chi^2 + s^T H s + ln det(F + H) + ln det S - ln det H] + const

        with S = C - B^T (F+H)^-1 B the amplitudes' curvature once the mesh
        is allowed to trade flux with them (`AugmentedSystem.solve`). The
        flat prior on the amplitudes adds only a constant, which cancels in
        the weights. The mixture is then taken over the joint vector
        (s, a), so the amplitudes' marginal error includes how far they move
        with lambda -- what the old +-0.5 dex point-flux systematic tried to
        capture by hand.

        Returns `SingleFit.bayesian_posterior`'s keys for the mesh ("mean",
        "cov", "info") plus "amp_mean", "amp_cov" and "joint_cov", and
        records each point's Bayesian flux and error on the point itself
        (`PointSource.flux_bayesian`, `flux_error_bayesian`), so
        `point_sources.json` carries them.
        """
        import time

        from .fitting import evidence_grid, lambda_posterior_info

        sol = self.solution
        if not sol.grid_positions:
            return self._sf.bayesian_posterior
        system, positions = sol.system, sol.grid_positions
        held = float(system.h_scale)
        n_mesh = system.n_mesh
        _, B, _ = system._column_terms(positions)
        cache: dict[float, tuple] = {}

        def at(dex):
            key = round(float(dex), 6)
            if key not in cache:
                scale = held * 10.0 ** key
                try:
                    if not system.set_regularization_scale(scale):
                        raise np.linalg.LinAlgError("F + H not positive definite")
                    mesh, amps, Saa, z = system.log_evidence(positions)
                    cache[key] = ((mesh, amps, Saa), z)
                except Exception:                 # singular: no weight
                    cache[key] = (None, -np.inf)
            return cache[key][1]

        started = time.perf_counter()
        try:
            fine, w, keep = evidence_grid(at)
            w_k = w[keep] / w[keep].sum()
            mean = second = None
            for wk, d in zip(w_k, fine[keep]):
                mesh, amps, Saa = cache[round(float(d), 6)][0]
                system.set_regularization_scale(held * 10.0 ** d)
                Minv = cho_solve(system._cho, np.eye(n_mesh), check_finite=False)
                MinvB = Minv @ B
                Csa = -MinvB @ Saa
                C = np.block([[Minv + MinvB @ Saa @ MinvB.T, Csa], [Csa.T, Saa]])
                theta = np.concatenate([mesh, amps])
                mean = wk * theta if mean is None else mean + wk * theta
                term = wk * (C + np.outer(theta, theta))
                second = term if second is None else second + term
        finally:
            # the system is shared with everything else: hand it back as found
            system.set_regularization_scale(held)
        cov = second - np.outer(mean, mean)
        cov = 0.5 * (cov + cov.T)
        info = lambda_posterior_info(self.coefficient, fine, w, keep, len(cache), started)
        amp_mean, amp_cov = mean[n_mesh:], cov[n_mesh:, n_mesh:]
        for i, pt in enumerate(sol.points):
            pt.flux_bayesian = float(amp_mean[i])
            pt.flux_error_bayesian = float(np.sqrt(max(amp_cov[i, i], 0.0)))
        return {"mean": mean[:n_mesh], "cov": cov[:n_mesh, :n_mesh],
                "amp_mean": amp_mean, "amp_cov": amp_cov, "joint_cov": cov,
                "info": info}

    @functools.cached_property
    def bayesian_mean_image(self) -> np.ndarray:
        """The extended part of the marginal posterior mean, on the image grid."""
        if not self.solution.grid_positions:
            return self._sf.bayesian_mean_image
        return self._mesh_image(self.bayesian_posterior["mean"])

    def model_uncertainty_bayesian(self, deblock: bool = True):
        """`SingleFit.model_uncertainty_bayesian` on the joint posterior above:
        the extended model's marginal 1-sigma, amplitudes marginalised out."""
        from .fitting import SingleFit

        if not self.solution.grid_positions:
            return self._sf.model_uncertainty_bayesian(deblock)
        return SingleFit.model_uncertainty_bayesian(self, deblock)

    def beam_snr(self, beam, mode: str = "statistical") -> tuple[np.ndarray, np.ndarray]:
        """`SingleFit.beam_snr` for the extended model *plus* the points.

        The points enter the smoothed model as the restoring beam at their
        fitted positions -- exactly what the restored image adds -- and the
        error uses the joint covariance of mesh and amplitudes, whose
        cross-term matters: a point and the mesh under it trade flux, so
        their errors are anticorrelated and adding them independently would
        overstate the error at the point. ``mode="bayesian"`` uses the
        marginal posterior's mean and joint covariance (`bayesian_posterior`).
        """
        from scipy.signal import fftconvolve

        from .beam import gaussian_kernel

        sf, sol = self._sf, self.solution
        if not sol.grid_positions:
            return sf.beam_snr(beam, mode=mode)
        if mode == "bayesian":
            post = self.bayesian_posterior
            mesh_img, amps, joint = (self.bayesian_mean_image, post["amp_mean"],
                                     post["joint_cov"])
        else:
            mesh_img, amps, joint = (self.model_image, np.asarray(sol.amplitudes),
                                     self._joint_covariance())
        kernel = gaussian_kernel(beam, sf.geometry.pixel_scale,
                                 tuple(sf.geometry.shape_native))
        geom = sf.geometry
        unit = [restore_points(geom.shape_native, geom.pixel_scale,
                               [PointSource(p.d_ra, p.d_dec, flux=1.0,
                                            flux_error=0.0)], beam)
                for p in self.points]
        extra = np.asarray(unit)
        smooth = fftconvolve(np.nan_to_num(mesh_img), kernel, mode="same")
        smooth = smooth + np.tensordot(np.asarray(amps), extra, axes=1)
        sigma = sf.smoothed_std(kernel, cov=joint, extra=extra)
        with np.errstate(invalid="ignore", divide="ignore"):
            snr = np.where(sigma > 0, smooth / sigma, 0.0)
        return snr, sigma

    @property
    def posterior_covariance(self) -> np.ndarray:
        """Mesh covariance marginalised over the point amplitudes.

        Cov = M^-1 + (M^-1 B) S^-1 (M^-1 B)^T -- ignoring the second term would
        understate the mesh error wherever a point competes with it for flux.
        """
        sysm = self.solution.system
        if not self.solution.grid_positions:
            return self._sf.posterior_covariance
        # rebuilt from the system, not from the mesh-only fit: the point solve
        # may have rescaled the regularisation, so (F+H)^-1 has changed
        M_inv = cho_solve(
            sysm._cho, np.eye(sysm.n_mesh), check_finite=False
        )
        _, B, _ = sysm._column_terms(self.solution.grid_positions)
        MinvB = cho_solve(sysm._cho, B, check_finite=False)
        return M_inv + MinvB @ self.solution.amplitude_covariance @ MinvB.T
