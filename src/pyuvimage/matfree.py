"""Matrix-free solve for large meshes (after Powell et al. 2021).

The dense path forms F + H, an N_mesh x N_mesh matrix, and factorises it:
O(N_mesh^2) memory and O(N_mesh^3) time -- 11 GB per copy and ~2e13 flops per
factorisation at a 192 x 192 mesh, and the non-negative solver needs many.
Above `MATRIX_FREE_MIN_MESH_PIXELS` (a 100 x 100 mesh) this module is used
instead, and nothing N_mesh x N_mesh is ever formed.

The algebra is autoarray's (>= 2026.10.23.1,
`inversion_interferometer_matrix_free_util`, built from this module's
original implementation, PyAutoArray #638); this module adds the strength
search, the criteria and the products:

* **Data term.** F s = M^T (W~ (M s)): the w-tilde convolution, one FFT pair
  on the 2x padded image grid, with M the mapper's own sparse interpolation
  matrix (`MatrixFreeDataOperator`). D = M^T (dirty image of d / sigma^2).
  Both equal the dense path's F and D to ~1e-16.

* **Prior.** The Matern prior in its sparse-precision (SPDE) form,
  `aa.reg.MaternSparse`: nu = 1 rather than the dense path's 1.5, which has
  no sparse form.

* **Solve.** Conjugate gradients on (F + lambda C^-1) s = D, preconditioned
  by Powell et al.'s sparse P = kappa_0 M^T M + lambda C^-1 (W~ replaced by
  its peak), factorised once per lambda (`reconstruction_via_pcg_from`).
  This replaced pyuvimage's own uv-density (Fourier) preconditioner for
  unweighted priors: the same whole-fit time on NGC 4274 (78 vs 79 s), and
  it converges where that one did not (a 48^2 mock at a weak prior: 1e-5
  against 2% after 5000 iterations).

* **Evidence.** ln det H exactly (sparse); ln det(F + H) = ln det P (exact)
  + ln det(P^-1 A) by stochastic Lanczos quadrature with fixed probes
  (`log_det_curvature_reg_via_slq_from`).

* **Positivity** (`positive_only`): the same quadratic with s >= 0, by a
  primal-dual interior point (Mehrotra predictor-corrector) whose steps are
  CG solves preconditioned by P plus the barrier's diagonal, then the support
  it finds solved exactly with active-set corrections
  (`reconstruction_positive_via_interior_point_from`). The strength search
  follows the dense path: constrained throughout under `structure`
  (positivity changes the residual map), unconstrained under the other
  criteria with the delivered fit made non-negative at the chosen strength.

* **Primary beam** (`--pb-in-model`): carried by the mapping, M -> P M,
  exactly as autoarray's sparse inversion does with a dataset's
  `primary_beam`; the mesh values are then the true sky.

Not available on this path (yet): point components, and the uncertainty
products, which need diag((F + H)^-1).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
try:
    from autoarray.inversion.inversion.interferometer import (
        inversion_interferometer_matrix_free_util as mfu,
    )
except ImportError as e:                      # pragma: no cover - old autoarray
    raise ImportError(
        "pyuvimage needs autoarray >= 2026.10.23.1 (its matrix-free utilities). "
        "Install it with: pip install --force-reinstall --no-deps "
        "\"autoarray>=2026.10.23.1\" \"autogalaxy>=2026.10.23.1\" (--force-reinstall "
        "because an autoarray installed from git reports version 9999.0.0.dev0)"
    ) from e

logger = logging.getLogger("pyuvimage")

#: mesh pixels above which `run` / `run_streamed` take this path (100 x 100)
MATRIX_FREE_MIN_MESH_PIXELS = 100 * 100

#: relative residual at which the Krylov solve stops
CG_RTOL = 1e-8
CG_MAXITER = 5000

#: stochastic Lanczos quadrature: probe vectors, Lanczos steps per probe, seed
SLQ_PROBES = 10
SLQ_STEPS = 40
SLQ_SEED = 20221



def memory_gb(n_mesh: int, n_image: int) -> float:
    """Rough peak of the matrix-free fit [GB]: a handful of padded-image FFT
    buffers (4 n_image each), the kernel's spectrum, and the sparse factor of
    the preconditioner, whose fill grows like n_mesh^1.5 for a 2-D grid."""
    fft = 12 * 4 * n_image * 8
    factor = 40 * n_mesh ** 1.5 * 8 / 2 ** 0.5
    return (fft + factor + 50 * n_mesh * 8) / 1e9


# ---------------------------------------------------------------------------
# geometry: the mapper's sparse M and the mesh's grid order
# ---------------------------------------------------------------------------

def sparse_mapping(mapper) -> sp.csr_matrix:
    """The mapper's interpolation matrix M (image slim x mesh), sparse: see
    `fitting.sparse_mapping`."""
    from .fitting import sparse_mapping as _sparse_mapping

    return _sparse_mapping(mapper)


# ---------------------------------------------------------------------------
# operators: autoarray's, with what the fits read
# ---------------------------------------------------------------------------

def _kernel_on_extent(kernel, extent) -> np.ndarray:
    """The w-tilde kernel (FFT wraparound order on twice the image) cut to
    twice the mask's unmasked extent, the grid autoarray's operator uses:
    lags 0..e-1 and -e..-1 along each axis."""
    k = np.asarray(kernel, dtype=float)
    ye, xe = (int(v) for v in extent)
    ny2, nx2 = k.shape
    if (ny2, nx2) == (2 * ye, 2 * xe):
        return k
    rows = np.r_[0:ye, ny2 - ye:ny2]
    cols = np.r_[0:xe, nx2 - xe:nx2]
    return k[np.ix_(rows, cols)]


class DataOperator(mfu.MatrixFreeDataOperator):
    """autoarray's `MatrixFreeDataOperator` (F s = M^T W~ M s, D = M^T d~) on
    pyuvimage's streamed terms, counting its matrix-vector products and
    adding chi^2 and the model image."""

    def __init__(self, terms, M: sp.csr_matrix, mask):
        native = mask.native if hasattr(mask, "native") else mask
        self.inside = ~np.asarray(native, dtype=bool)
        if not hasattr(mask, "shape_native_masked_pixels"):
            raise TypeError("DataOperator needs the real-space Mask2D")
        super().__init__(_kernel_on_extent(terms.kernel, mask.shape_native_masked_pixels),
                         np.asarray(terms.dirty_image, dtype=float)[self.inside],
                         sp.csr_matrix(M), mask)
        self.shape = self.inside.shape
        self.M, self.MT = self.mapping_matrix, self.mapping_matrix_transpose
        self.D = np.asarray(self.data_vector)
        self.kernel_peak = self.kappa0
        self.data_term = float(terms.data_term)
        self.noise_normalization = float(terms.noise_normalization)
        self.n_data = 2 * int(terms.n_vis)
        self.n_mesh = self.params
        self.matvecs = 0

    def curvature_matvec(self, s: np.ndarray) -> np.ndarray:
        self.matvecs += 1
        return super().curvature_matvec(s)

    def F(self, s: np.ndarray) -> np.ndarray:
        return self.curvature_matvec(s)

    def image(self, s: np.ndarray) -> np.ndarray:
        """M s on the native image grid (zero outside the mask)."""
        out = np.zeros(self.shape)
        out[self.inside] = self.M @ s
        return out

    def chi_squared(self, s: np.ndarray) -> float:
        return float(self.data_term - 2.0 * s @ self.D + s @ self.F(s))


class SparseMaternPrior:
    """The Matern prior as a sparse precision: autoarray's `MaternSparse`
    (Lindgren, Rue & Lindstrom 2011; nu = 1):

        C^-1 = W^-1 c L^2 W^-1 = R^T R,   L = kappa^2 I - Laplacian (reflecting edges)

    with c setting the variance at the mesh centre to 1 (as K(0) = 1 for the
    dense kernel) and W the per-pixel weights of the envelope / adaptive priors
    (C = W K W, as `envelope.py`). The dense path's nu = 1.5 has no sparse
    form; nu = 1 is the nearest. The reflecting edges raise the variance within
    ~1 correlation length of the mesh edge (to ~2x at a corner), where the
    field of view should hold no emission anyway.
    """

    nu_effective = 1.0

    def __init__(self, mapper, scale: float, weights=None):
        import autoarray as aa

        n = int(mapper.params)
        self.w = np.ones(n) if weights is None else np.asarray(weights, float).ravel()
        if self.w.size != n:
            raise ValueError("prior weights do not match the mesh")
        reg = aa.reg.MaternSparse(coefficient=1.0, scale=float(scale),
                                  weights=None if weights is None else self.w)
        self.Qw = reg.regularization_matrix_sparse_from(mapper).tocsr()     # C^-1
        self.R = reg.regularization_factor_sparse_from(mapper).tocsr()      # C^-1 = R^T R
        self.log_det_Cinv = float(reg.log_det_regularization_matrix_term_from(mapper))
        self.mesh_shape, self.pixel_scales = reg.mesh_shape_and_pixel_scales_from(mapper)
        self.n = n
        self.scale = float(scale)
        self.kappa = np.sqrt(2.0 * self.nu_effective) / self.scale
        self.weighted = weights is not None


@dataclass
class Solution:
    coefficient: float
    s: np.ndarray
    chi_squared: float
    prior_term: float          # s^T H s
    iterations: int            # matrix-vector products with F


class MatrixFreeSystem:
    """(F + lambda C^-1) s = D for one prior shape and any strength lambda,
    solved with autoarray's matrix-free utilities (see the module docstring)."""

    def __init__(self, data: DataOperator, prior: SparseMaternPrior):
        self.data, self.prior = data, prior
        self._last = None

    def _solution(self, lam, s, before):
        Qw = self.prior.Qw
        return Solution(lam, s, self.data.chi_squared(s), lam * float(s @ (Qw @ s)),
                        self.data.matvecs - before)

    def solve(self, coefficient: float, x0=None, positive: bool = False) -> Solution:
        if positive:
            return self.solve_positive(coefficient)
        lam = float(coefficient)
        before = self.data.matvecs
        x0 = self._last if x0 is None else x0
        s, info = mfu.reconstruction_via_pcg_from(self.data, self.prior.Qw, lam, x0=x0,
                                                  rtol=CG_RTOL, maxiter=CG_MAXITER)
        if info > 0:
            logger.warning("matrix-free CG did not converge in %d iterations at "
                           "coefficient %.4g", info, lam)
        self._last = s
        return self._solution(lam, s, before)

    def solve_positive(self, coefficient: float, x0=None) -> Solution:
        """min 1/2 s^T A s - D^T s subject to s >= 0, A = F + lambda C^-1, by
        autoarray's interior point (exact zeros on the held pixels). ``x0`` is
        accepted for symmetry with `solve`; the interior point starts itself."""
        lam = float(coefficient)
        before = self.data.matvecs
        out = mfu.reconstruction_positive_via_interior_point_from(
            self.data, self.prior.Qw, lam, maxiter=CG_MAXITER)
        if not out.converged:
            logger.warning("non-negative matrix-free solve at coefficient %.4g did not end "
                           "on a KKT point (gap %.2g); clipped at zero", lam, out.gap)
        s = np.asarray(out.reconstruction, dtype=float)
        logger.debug("  non-negative solve at %.4g: %d steps, %d polish solves, %d of %d "
                     "pixels at zero", lam, out.interior_point_steps, out.polish_iterations,
                     int((s == 0).sum()), s.size)
        return self._solution(lam, s, before)

    # -- evidence -------------------------------------------------------
    def log_det_A(self, lam: float) -> float:
        """ln det(F + lambda C^-1) = ln det P (exact) + ln det(P^-1 A) by
        stochastic Lanczos quadrature with fixed probes, so a deterministic,
        smooth function of lambda."""
        est, _ = mfu.log_det_curvature_reg_via_slq_from(
            self.data, self.prior.Qw, self.prior.R, float(lam),
            n_probes=SLQ_PROBES, n_steps=SLQ_STEPS, seed=SLQ_SEED)
        return float(est)

    def log_evidence(self, sol: Solution) -> float:
        lam = sol.coefficient
        log_det_H = self.data.n_mesh * np.log(lam) + self.prior.log_det_Cinv
        return -0.5 * (sol.chi_squared + sol.prior_term + self.log_det_A(lam)
                       - log_det_H + self.data.noise_normalization)


# ---------------------------------------------------------------------------
# the fit
# ---------------------------------------------------------------------------

@dataclass
class _Scan:
    criterion: str
    trials: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"criterion": self.criterion, "solver": "matrix-free",
                "trials": self.trials}


@dataclass
class MatrixFreeFit:
    """What `api._products_for` and the parameter record need from a fit.

    Duck-types the parts of `fitting.SingleFit` they read; the uncertainty
    and S/N methods are deliberately absent (see the module docstring).
    """

    geometry: object
    prior: dict
    scan: _Scan | None
    model_image: np.ndarray
    model_mesh_values: np.ndarray
    chi_squared: float
    log_evidence: float
    positive_only: bool = False
    points: list = field(default_factory=list)

    @property
    def coefficient(self) -> float:
        return float(self.prior["coefficient"])

    @property
    def model_mesh_image(self) -> np.ndarray:
        """As `SingleFit.model_mesh_image`: [Jy / mesh pixel], mesh order."""
        g = self.geometry
        k2 = (g.shape_native[0] // g.mesh_shape[0]) ** 2
        return np.asarray(self.model_mesh_values).reshape(g.mesh_shape) * k2


def _structure_ratio(data: DataOperator, imager, s, chi2):
    from .fitting import _structure_ratio_from_map

    model = data.image(s)
    resid = imager.dirty_image_of_data() - imager.dirty_image_of_model(model)
    return float(_structure_ratio_from_map(resid, chi2, imager, data.n_data))


def _search(system: MatrixFreeSystem, criterion: str, imager, chi2_target: float,
            scan: _Scan, label: str, positive: bool = False) -> Solution:
    """The strength by `criterion`: a coarse pass in whole decades from the
    strong end (warm starts run downhill in lambda), then bisection to 0.1 dex
    (structure, discrepancy) or a golden refinement of the evidence.
    ``positive``: every trial solve non-negative."""
    data = system.data

    def metric(sol):
        if criterion == "structure":
            return _structure_ratio(data, imager, sol.s, sol.chi_squared) - 1.0
        if criterion == "discrepancy":
            return sol.chi_squared / data.n_data - chi2_target
        return system.log_evidence(sol)

    cache = {}

    def at(logc):
        key = round(float(logc), 4)
        if key not in cache:
            sol = system.solve(10.0 ** key, positive=positive)
            m = metric(sol)
            cache[key] = (sol, m)
            scan.trials.append({"pass": label, "coefficient": float(10.0 ** key),
                                "metric": float(m), "chi2_per_datum": sol.chi_squared / data.n_data,
                                "matvecs": sol.iterations})
            logger.info("  coefficient=%.4g  %s=%.4g  chi2/N=%.4f  (%d matrix-vector products)",
                        10.0 ** key, "log_evidence" if criterion == "evidence" else
                        f"{criterion}-target", m, sol.chi_squared / data.n_data, sol.iterations)
        return cache[key]

    # walk down from the strong end in whole decades, stopping at the first
    # crossing (structure, discrepancy) or once the evidence has turned over:
    # the weak-prior solves are the expensive ones, and are only made if needed
    grid, vals = [], []
    for g in np.arange(12.0, -0.5, -1.0):
        grid.append(g)
        vals.append(at(g)[1])
        if criterion == "evidence":
            if len(vals) >= 3 and vals[-1] < vals[-2] < max(vals):
                break
        elif len(vals) >= 2 and np.sign(vals[-1]) != np.sign(vals[-2]):
            break
    grid = np.asarray(grid)
    if criterion == "evidence":
        i = int(np.argmax(vals))
        lo, hi = grid[min(i + 1, len(grid) - 1)], grid[max(i - 1, 0)]
        gr = (np.sqrt(5) - 1) / 2
        a, b = lo, hi
        while b - a > 0.05:
            c, d = b - gr * (b - a), a + gr * (b - a)
            if at(c)[1] > at(d)[1]:
                b = d
            else:
                a = c
        best = max(cache, key=lambda k: cache[k][1])
        return cache[best][0]
    # structure ratio and chi^2 both rise with lambda: bisect the crossing
    if np.sign(vals[-1]) == np.sign(vals[0]):
        k = int(np.argmin(np.abs(vals)))
        logger.warning("matrix-free search: the %s target is not reached in "
                       "1e0..1e12; using the closest strength", criterion)
        return at(grid[k])[0]
    hi, lo = grid[-2], grid[-1]                     # metric(hi) > 0 > metric(lo)
    while hi - lo > 0.1:
        mid = 0.5 * (hi + lo)
        if at(mid)[1] > 0:
            hi = mid
        else:
            lo = mid
    return at(hi if abs(at(hi)[1]) < abs(at(lo)[1]) else lo)[0]


def fit_matrix_free(terms, geometry, mask, stub, imager, *, reg_kind: str, criterion: str,
                    scale: float, nu: float, envelope: dict | None,
                    coefficient: float | None = None, chi2_target: float = 1.0,
                    positive_only: bool = False) -> MatrixFreeFit:
    """The matrix-free counterpart of `fitting.fit_dataset` on streamed terms.

    ``coefficient`` fixes the strength (a cube channel's frozen prior);
    otherwise it is chosen by ``criterion``. ``reg_kind`` "matern", "gaussian"
    (envelope) or "adaptive" (two passes: plain Matern, then weights from
    that model, as `fitting.fit_dataset` does). ``positive_only``: both
    passes non-negative (`MatrixFreeSystem.solve_positive`); the search runs
    on the constrained solve under `structure` only, as on the dense path.
    """
    from . import fitting

    if reg_kind not in ("matern", "gaussian", "adaptive", "exponential"):
        raise NotImplementedError(
            f"--reg {reg_kind} is not available on the matrix-free path (meshes "
            f"above {MATRIX_FREE_MIN_MESH_PIXELS} pixels); use matern, gaussian "
            "or adaptive, or a coarser --mesh")
    if reg_kind == "exponential":
        nu = 0.5
    started = time.perf_counter()
    fit = fitting.fit_at(stub, geometry.mesh_shape, "constant", 1.0, positive_only=False)
    mapper = fit.inversion.linear_obj_list[0]
    M = sparse_mapping(mapper)
    # --pb-in-model: the response is P M (autoarray's beamed operator), so the
    # mesh is the true sky and data.image(s) = P M s the apparent model
    pb = None
    if (envelope or {}).get("primary_beam"):
        fitting.attach_primary_beam(stub, envelope["primary_beam"])
        pb = fitting.primary_beam_slim_of(stub)
        M = (sp.diags(pb) @ M).tocsr()
    data = DataOperator(terms, M, mask)
    pts = np.asarray(mapper.source_plane_mesh_grid.array)
    logger.info("matrix-free solve: %d mesh pixels, operators ready in %.1f s "
                "(no %d x %d matrix is formed)", data.n_mesh,
                time.perf_counter() - started, data.n_mesh, data.n_mesh)

    def weights_for(env, brightness=None):
        if reg_kind == "gaussian" and env:
            sigma = env["fwhm"] / (2.0 * np.sqrt(2.0 * np.log(2.0)))
            c = env.get("centre", (0.0, 0.0))
            g = np.exp(-0.5 * ((pts[:, 0] - c[0]) ** 2 + (pts[:, 1] - c[1]) ** 2) / sigma ** 2)
            fl = env.get("floor", 1e-2)
            return fl + (1.0 - fl) * g
        if reg_kind == "adaptive" and brightness is not None:
            b = np.clip(np.asarray(brightness, float).ravel(), 0.0, None)
            b = b / b.max() if b.max() > 0 else b
            fl, pw = env.get("floor", 1e-2), env.get("power", 1.0)
            return fl + (1.0 - fl) * b ** pw
        return None

    scan = None if coefficient is not None else _Scan(criterion=criterion)

    def one_pass(weights, label):
        prior = SparseMaternPrior(mapper, scale, weights=weights)
        system = MatrixFreeSystem(data, prior)
        if coefficient is not None:
            return system, system.solve(float(coefficient), positive=positive_only)
        logger.info("matrix-free %s (%s%s)...", label, criterion,
                    ", non-negative" if positive_only else "")
        search_positive = positive_only and criterion == "structure"
        sol = _search(system, criterion, imager, chi2_target, scan, label,
                      positive=search_positive)
        if positive_only and not search_positive:
            sol = system.solve(sol.coefficient, positive=True)
        return system, sol

    brightness = (envelope or {}).get("brightness") if reg_kind == "adaptive" else None
    if reg_kind == "adaptive" and brightness is None:
        _, first = one_pass(None, "adaptive first pass (plain Matern)")
        brightness = first.s                      # the true sky with the PB in the model
    system, sol = one_pass(weights_for(envelope, brightness),
                           "fit" if reg_kind != "adaptive" else "adaptive second pass")
    try:
        lnz = system.log_evidence(sol)
    except Exception as e:                        # pragma: no cover - diagnostic
        logger.debug("matrix-free evidence failed: %s", e)
        lnz = float("nan")
    model = data.image(sol.s)
    logger.info("matrix-free fit: coefficient %.4g, chi2/N %.4f, %.0f s in all",
                sol.coefficient, sol.chi_squared / data.n_data,
                time.perf_counter() - started)
    prior = {"coefficient": float(sol.coefficient), "scale": float(scale), "nu": float(nu)}
    out = MatrixFreeFit(geometry=geometry, prior=prior, scan=scan, model_image=model,
                        model_mesh_values=sol.s, chi_squared=sol.chi_squared,
                        log_evidence=lnz, positive_only=bool(positive_only))
    return out
