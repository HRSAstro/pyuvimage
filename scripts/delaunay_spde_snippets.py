"""Snippets for PyAutoArray: the sparse Matérn (SPDE) prior on a Delaunay mesh.

    python scripts/delaunay_spde_snippets.py      # run the checks, print the numbers

The triangulated counterpart of `aa.reg.MaternSparse` (Lindgren, Rue &
Lindström 2011, their native setting), for the matrix-free route. NumPy /
SciPy only. Each block is self-contained and maps onto one `MaternSparse`
method; `__main__` runs the four tests proposed in the PyAutoArray issue,
plus the two questions raised there (normalisation cost, the edge ring).

Notation: N mesh vertices x_i (points, any order), triangles T (the
Delaunay simplices), the tent basis phi_i (the barycentric interpolation
the Delaunay mapper already uses), correlation length `scale`,
kappa = sqrt(2 nu) / scale with nu = 1 (alpha = 2).

Results (Nov 2026, scipy splu):
  1. a grid split into right triangles: G = -h^2 x 5-point Laplacian in the
     interior to 2e-15, mass h^2
  2. adaptive mesh, scale 0.5: correlation vs kappa r K1(kappa r), rms 0.007
  3. continuum normalisation, variance median 1.02 where h < scale/4, 1.06
     where coarser, 1.14 at a reflecting edge; exact per-vertex rescaling 1.000000
  4. sparse log det = dense to 1e-6 relative
  Q1 7008 vertices: probing at 6 scales 496 solves, 1.3 s, 24x the build + LU
     of K, error < 0.7%; at 4 scales 245 solves, 12x, < 7.5%. Without the edge
     ring, hull slivers give 44 positive off-diagonals in G, variances
     0.14 .. 3.06 and probing errors > 100%
  Q2 ring kept (zero mapping columns) vs marginalised: ln Z equal to 1e-9;
     marginalising grows the data block from 7666 to 11136 non-zeros
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import Delaunay


# ---------------------------------------------------------------------------
# 1. finite-element matrices
# ---------------------------------------------------------------------------

def fem_matrices_from(points: np.ndarray, simplices: np.ndarray):
    """(c, G): lumped mass c_i = int phi_i (a third of the area of the
    triangles at vertex i: autoarray's `barycentric_dual_area_from`) and the
    stiffness G_ij = int grad phi_i . grad phi_j, by the cotangent formula,

        G_ij = -1/2 (cot a_ij + cot b_ij)   (i != j, an edge; a, b the angles
                                             opposite it), G_ii = -sum_j G_ij.

    G is the Laplacian for uneven spacing: on a regular grid split into right
    triangles it is h^2 times the 5-point Laplacian (the diagonals' opposite
    angles are 90 degrees and drop out). Its rows sum to zero; with no
    boundary term it carries the reflecting (zero-flux) edge, as the
    rectangular `MaternSparse` does.

    Delaunay keeps cot a + cot b >= 0 on interior edges, but a hull edge has
    one triangle, and a sliver there gives a large *positive* G_ij: surround
    the mesh with a regular ring (`with_edge_ring`) before triangulating.
    """
    p = np.asarray(points, dtype=float)
    t = np.asarray(simplices, dtype=int)
    n = p.shape[0]
    e0 = p[t[:, 2]] - p[t[:, 1]]          # edge opposite vertex 0
    e1 = p[t[:, 0]] - p[t[:, 2]]          # opposite vertex 1
    e2 = p[t[:, 1]] - p[t[:, 0]]          # opposite vertex 2
    area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    mass = np.bincount(t.ravel(), weights=np.repeat(area / 3.0, 3), minlength=n)
    rows, cols, vals = [], [], []
    # the cotangent of the angle at vertex k is (e_i . e_j) / (2 area) ... per
    # triangle, the off-diagonal entry for edge (i, j) is -cot(angle at k) / 2
    for (i, j, k, ea, eb) in ((1, 2, 0, e1, e2), (2, 0, 1, e2, e0), (0, 1, 2, e0, e1)):
        cot = -np.einsum("ij,ij->i", ea, eb) / (2.0 * area)      # angle at vertex k
        w = -0.5 * cot
        rows += [t[:, i], t[:, j]]
        cols += [t[:, j], t[:, i]]
        vals += [w, w]
    G = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n))
    G = G - sp.diags(np.asarray(G.sum(axis=1)).ravel())
    return mass, G.tocsr()


# ---------------------------------------------------------------------------
# 2. the precision, its factor and log-determinant
# ---------------------------------------------------------------------------

def _splu(A):
    return spla.splu(sp.csc_matrix(A), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                     options=dict(SymmetricMode=True))


def matern_sparse_delaunay(points, simplices, scale, weights=None, variances=None):
    """(H, R, log_det_H) of the unit-variance nu = 1 Matérn prior on the mesh.

        K = kappa^2 C + G,  C = diag(mass)
        H = c W^-1 V^1/2 K C^-1 K V^1/2 W^-1 = R^T R,
        R = sqrt(c) C^-1/2 K V^1/2 W^-1

    c = 1 / (4 pi kappa^2) is the continuum normalisation: the SPDE
    (kappa^2 - Laplacian) u = white noise has variance 1 / (4 pi kappa^2) in
    2D, so c gives unit prior variance wherever the mesh resolves `scale` --
    independent of the mesh, so nothing is recomputed when it moves. (The
    rectangular `MaternSparse` normalises at the centre pixel instead; for
    h << scale the two agree.) ``variances`` v_i, if given, rescale each
    vertex to unit variance exactly (`vertex_variances_from`); ``weights``
    w_i are the adaptive / envelope amplitudes, as in `MaternSparse`.

    log det H = N ln c + 2 ln|det K| - ln det C + sum ln v_i - 2 sum ln w_i,
    from one sparse LU of K.
    """
    mass, G = fem_matrices_from(points, simplices)
    n = mass.size
    kappa = np.sqrt(2.0) / float(scale)
    c = 1.0 / (4.0 * np.pi * kappa ** 2)
    K = (kappa ** 2 * sp.diags(mass) + G).tocsc()
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    v = np.ones(n) if variances is None else np.asarray(variances, dtype=float)
    right = sp.diags(np.sqrt(v) / w)
    R = (np.sqrt(c) * sp.diags(1.0 / np.sqrt(mass)) @ K @ right).tocsr()
    H = (R.T @ R).tocsr()
    lu = _splu(K)
    log_det_K = float(np.sum(np.log(np.abs(lu.U.diagonal()))))
    log_det = (n * np.log(c) + 2.0 * log_det_K - np.sum(np.log(mass))
               + np.sum(np.log(v)) - 2.0 * np.sum(np.log(w)))
    return H, R, float(log_det)


# ---------------------------------------------------------------------------
# 3. per-vertex variances (optional exact normalisation)
# ---------------------------------------------------------------------------

def vertex_variances_from(points, simplices, scale, radius_scales=4.0):
    """diag(C) of the continuum-normalised prior, C = (c K C^-1 K)^-1 = K^-1 C K^-1 / c,
    by probing. Vertices are coloured so that two of one colour are more than
    `radius_scales` x scale apart, where the nu = 1 correlation
    kappa r K1(kappa r) is ~1e-2 (4 scales) or ~1e-3 (6 scales); each colour
    costs one solve with K's LU (four triangular solves):

        z = indicator of the colour,  y = K^-1 C K^-1 z / c,  v_i ~ y_i (i of that colour)

    The number of colours is the most vertices within `radius_scales` x scale
    of one another, ~ pi (radius / h_min)^2: set by the finest mesh spacing,
    not by N. Returns (variances, number of solves).
    """
    from scipy.spatial import cKDTree

    p = np.asarray(points, dtype=float)
    mass, G = fem_matrices_from(p, simplices)
    kappa = np.sqrt(2.0) / float(scale)
    c = 1.0 / (4.0 * np.pi * kappa ** 2)
    K = (kappa ** 2 * sp.diags(mass) + G).tocsc()
    lu = _splu(K)
    near = cKDTree(p).query_ball_point(p, radius_scales * float(scale))
    colour = np.full(p.shape[0], -1)
    for i in np.argsort(-np.array([len(x) for x in near])):        # greedy, busiest first
        used = set(colour[near[i]].tolist())
        k = 0
        while k in used:
            k += 1
        colour[i] = k
    out = np.empty(p.shape[0])
    for k in range(colour.max() + 1):
        z = (colour == k).astype(float)
        y = lu.solve(mass * lu.solve(z)) / c
        out[colour == k] = y[colour == k]
    return out, int(colour.max() + 1)


# ---------------------------------------------------------------------------
# 4. the edge ring
# ---------------------------------------------------------------------------

def with_edge_ring(points, scale, width_scales=1.5, spacing_scales=0.5):
    """Points plus a ring of coarse vertices around them, `width_scales` x scale
    wide at `spacing_scales` x scale spacing, so the reflecting edge sits where
    there are no data. Returns (points, is_data)."""
    p = np.asarray(points, dtype=float)
    lo, hi = p.min(axis=0), p.max(axis=0)
    step = spacing_scales * scale
    pad = width_scales * scale
    gx = np.arange(lo[0] - pad, hi[0] + pad + step / 2, step)
    gy = np.arange(lo[1] - pad, hi[1] + pad + step / 2, step)
    X, Y = np.meshgrid(gx, gy)
    ring = np.column_stack([X.ravel(), Y.ravel()])
    outside = ((ring[:, 0] < lo[0] - step / 2) | (ring[:, 0] > hi[0] + step / 2)
               | (ring[:, 1] < lo[1] - step / 2) | (ring[:, 1] > hi[1] + step / 2))
    ring = ring[outside]
    pts = np.vstack([p, ring])
    return pts, np.arange(pts.shape[0]) < p.shape[0]


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------

def _grid_triangulation(n, h):
    """An n x n grid split into right triangles (row-major, row 0 at the top)."""
    ys, xs = np.mgrid[0:n, 0:n]
    pts = np.column_stack([xs.ravel() * h, -ys.ravel() * h])
    idx = np.arange(n * n).reshape(n, n)
    a, b, c_, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    tri = np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3),
                          np.stack([a, d, c_], -1).reshape(-1, 3)])
    return pts, tri


def _adaptive_points(n, seed=0):
    """Hilbert-like: dense in a bright blob, sparse elsewhere, in [-3, 3]^2."""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        q = rng.uniform(-3, 3, size=(4 * n, 2))
        dens = 0.15 + np.exp(-0.5 * np.sum((q - [0.5, -0.3]) ** 2, axis=1) / 0.8 ** 2)
        keep = rng.uniform(0, 1.15, size=q.shape[0]) < dens
        pts.extend(q[keep][: n - len(pts)])
    return np.asarray(pts)


def check_grid_limit():
    """1. A grid split into triangles gives the rectangular stencil (interior)."""
    from autoarray.inversion.regularization.matern_sparse import rectangular_laplacian_sparse_from

    n, h = 20, 0.1
    pts, tri = _grid_triangulation(n, h)
    mass, G = fem_matrices_from(pts, tri)
    lap = rectangular_laplacian_sparse_from((n, n), (h, h))
    interior = np.zeros((n, n), bool)
    interior[1:-1, 1:-1] = True
    I = np.flatnonzero(interior.ravel())
    diff = abs(G[I] - (-h ** 2) * lap[I]).max()
    print(f"1. grid limit: interior rows of G vs -h^2 x 5-point Laplacian: max |diff| "
          f"{diff:.1e}; interior mass = h^2: {np.allclose(mass[I], h * h)}")
    return diff < 1e-12


def check_correlation(scale=0.5):
    """2. Away from the edges the correlation follows kappa r K1(kappa r)."""
    from scipy.special import kv

    pts = _adaptive_points(3000, seed=1)
    tri = Delaunay(pts).simplices
    H, _, _ = matern_sparse_delaunay(pts, tri, scale)
    C = np.linalg.inv(H.toarray())
    kappa = np.sqrt(2.0) / scale
    near = np.flatnonzero(np.hypot(*(pts - [0.5, -0.3]).T) < 0.4)     # dense, interior
    errs = []
    for i in near[:20]:
        r = np.hypot(*(pts - pts[i]).T)
        sel = (r > 0.05) & (r < 1.5) & (np.hypot(*pts.T) < 2.0)
        corr = C[i, sel] / np.sqrt(C[i, i] * np.diag(C)[sel])
        model = kappa * r[sel] * kv(1, kappa * r[sel])
        errs.append(np.sqrt(np.mean((corr - model) ** 2)))
    print(f"2. correlation vs kappa r K1(kappa r) (scale {scale}): rms difference "
          f"{np.mean(errs):.3f}")
    return C, pts, tri


def check_variance(C, pts, tri, scale=0.5):
    """3. Continuum normalisation: variance ~1 where the mesh resolves `scale`;
    exact with the per-vertex rescaling. Also: what the probing costs."""
    var = np.diag(C)
    interior = np.max(np.abs(pts), axis=1) < 3.0 - 1.5 * scale
    mass, _ = fem_matrices_from(pts, tri)
    h = np.sqrt(2 * mass)
    fine, coarse = interior & (h < 0.25 * scale), interior & (h >= 0.25 * scale)
    print(f"3. continuum-normalised variance, interior: median {np.median(var[interior]):.3f}, "
          f"fine part (h < scale/4) {np.median(var[fine]):.3f} "
          f"[{np.percentile(var[fine], 5):.2f}, {np.percentile(var[fine], 95):.2f}], "
          f"coarse part {np.median(var[coarse]):.3f}; edge (within 0.5 scale) "
          f"{np.median(var[np.max(np.abs(pts), axis=1) > 3.0 - 0.5 * scale]):.2f}")
    Hx, _, _ = matern_sparse_delaunay(pts, tri, scale, variances=var)
    vx = np.diag(np.linalg.inv(Hx.toarray()))
    print(f"   rescaled with the exact variances: {vx.min():.6f} .. {vx.max():.6f}")


def check_probing(scale=0.9):
    """Q1: what per-vertex normalisation costs and how good it is, on an
    adaptive mesh 40 scales across, without and with the edge ring.

    Without the ring the convex hull of the Delaunay mesh has sliver triangles
    whose obtuse angles give *positive* off-diagonal stiffness entries
    (negative cotangent weights): G stops being an M-matrix, the prior there
    has long-range anticorrelations, the variances spread and probing fails.
    The ring makes the hull a regular grid and removes them.
    """
    data = 6.0 * _adaptive_points(6000, seed=7)                 # [-18, 18]^2
    for ring in (False, True):
        pts, is_data = with_edge_ring(data, scale) if ring else (data, np.ones(len(data), bool))
        tri = Delaunay(pts).simplices
        mass, G = fem_matrices_from(pts, tri)
        off = (G - sp.diags(G.diagonal())).tocoo().data
        t0 = time.perf_counter()
        for _ in range(5):
            H, _, _ = matern_sparse_delaunay(pts, tri, scale)
        t_fac = (time.perf_counter() - t0) / 5
        exact = np.diag(np.linalg.inv(H.toarray()))
        print(f"Q1. {'with' if ring else 'no  '} ring: N {pts.shape[0]}, positive off-diagonals of G "
              f"{np.sum(off > 0)}; variance at the data vertices {exact[is_data].min():.2f} .. "
              f"{exact[is_data].max():.2f} (median {np.median(exact[is_data]):.3f}); "
              f"build H + LU of K {t_fac:.3f} s")
        for rs in (4.0, 6.0):
            t0 = time.perf_counter()
            v, n_solves = vertex_variances_from(pts, tri, scale, radius_scales=rs)
            t_probe = time.perf_counter() - t0
            e = np.abs(v / exact - 1)[is_data]
            print(f"      probing at {rs:.0f} scales: {n_solves} solves, {t_probe:.2f} s "
                  f"({t_probe / t_fac:.0f}x), rel err median {np.median(e):.1e}, max {e.max():.1e}")
    print(f"    mesh spacing {np.sqrt(2 * mass).min():.2f} .. {np.sqrt(2 * mass).max():.2f}, "
          f"scale {scale}")


def check_log_det():
    """4. The sparse log det (one LU of K) equals the dense one, weights and
    variances included; H = R^T R."""
    pts = _adaptive_points(800, seed=2)
    tri = Delaunay(pts).simplices
    w = np.random.default_rng(3).uniform(0.2, 1.0, pts.shape[0])
    v = np.random.default_rng(4).uniform(0.5, 2.0, pts.shape[0])
    H, R, ld = matern_sparse_delaunay(pts, tri, 0.5, weights=w, variances=v)
    _, ld_dense = np.linalg.slogdet(H.toarray())
    print(f"4. log det H: sparse {ld:.6f}, dense {ld_dense:.6f}; H = R^T R: "
          f"{abs(H - R.T @ R).max():.1e}")


def check_ring_evidence(scale=0.5, lam=3.0):
    """Q2: the ring vertices kept as parameters (zero mapping columns) or
    marginalised out (Schur complement of H) give the same evidence."""
    rng = np.random.default_rng(5)
    data_pts = _adaptive_points(400, seed=6)
    pts, is_data = with_edge_ring(data_pts, scale)
    tri = Delaunay(pts).simplices
    H0, _, _ = matern_sparse_delaunay(pts, tri, scale)
    H = lam * H0.toarray()
    n, d = pts.shape[0], is_data
    A = rng.normal(size=(300, d.sum()))                  # any linear response
    y = A @ rng.normal(size=d.sum()) + rng.normal(size=300)
    Fd, Dd = A.T @ A, A.T @ y

    def ln_z(F, D, Hm):
        s = np.linalg.solve(F + Hm, D)
        chi2 = y @ y - 2 * s @ D + s @ F @ s
        return -0.5 * (chi2 + s @ Hm @ s + np.linalg.slogdet(F + Hm)[1]
                       - np.linalg.slogdet(Hm)[1]), s

    # (a) ring vertices as parameters, zero mapping columns
    F = np.zeros((n, n)); F[np.ix_(d, d)] = Fd
    D = np.zeros(n); D[d] = Dd
    za, sa = ln_z(F, D, H)
    # (b) marginalised: H_dd - H_dr H_rr^-1 H_rd
    Hm = H[np.ix_(d, d)] - H[np.ix_(d, ~d)] @ np.linalg.solve(H[np.ix_(~d, ~d)], H[np.ix_(~d, d)])
    zb, sb = ln_z(Fd, Dd, Hm)
    print(f"Q2. ring ({(~d).sum()} vertices) as parameters vs marginalised: ln Z "
          f"{za:.6f} vs {zb:.6f}; data-vertex solutions differ by "
          f"{np.max(np.abs(sa[d] - sb)):.1e}; fill-in: the data block of H has "
          f"{np.count_nonzero(H[np.ix_(d, d)])} non-zeros, the marginalised one "
          f"{np.count_nonzero(np.abs(Hm) > 1e-12 * np.abs(Hm).max())}")


if __name__ == "__main__":
    check_grid_limit()
    C, pts, tri = check_correlation()
    check_variance(C, pts, tri)
    check_log_det()
    check_probing()
    check_ring_evidence()
