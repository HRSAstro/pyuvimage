# Large meshes: the matrix-free solve

[← back to the README](../README.md)

Above **100 × 100 mesh pixels** (`matfree.MATRIX_FREE_MIN_MESH_PIXELS`) the
streamed path stops forming the `n_mesh × n_mesh` matrix F + H and solves
without it, after Powell et al. (2021, MNRAS 501, 515).

**Why.** The dense path stores F + H (8 n_mesh² bytes: 11 GB at 192 × 192)
and factorises it (~n_mesh³/3 flops: 2×10¹³ at 192 × 192) at every trial,
and the non-negative solver refactorises many times per solve. On NGC 4274
(`--fov 35`, an automatic 192 × 192 mesh, 2.6 M visibilities) the first
non-negative solve alone extrapolated to days on 2 cores. The matrix-free fit
of the same data takes **78 s on 2 cores with a 0.9 GB peak**.

**How.** The algebra is autoarray's (≥ 2026.10.23.1,
`inversion_interferometer_matrix_free_util` and `aa.reg.MaternSparse`, built
from this path's original implementation, PyAutoArray #638); pyuvimage adds
the strength search, the criteria and the products.

| piece | dense path | matrix-free path |
|---|---|---|
| data term F s | F = Mᵀ W̃ M formed | Mᵀ W̃ (M s): the w-tilde convolution, one FFT pair on the padded image grid; M the mapper's sparse interpolation matrix (`MatrixFreeDataOperator`) |
| prior | Matérn ν = 1.5, C⁻¹ dense | Matérn ν = 1 in its sparse-precision (SPDE) form, C⁻¹ = W⁻¹ c L² W⁻¹, L = κ² − ∇² (Lindgren et al. 2011; `MaternSparse`) |
| solve | Cholesky / NNLS | conjugate gradients, preconditioned by P below (`reconstruction_via_pcg_from`) |
| ln det H | Cholesky | exact, from the sparse factor of L |
| ln det(F + H) | Cholesky | ln det P exactly + ln det(P⁻¹A) by stochastic Lanczos quadrature (10 fixed probes, ≤40 steps; `log_det_curvature_reg_via_slq_from`) |

**The preconditioner** is Powell et al.'s sparse **P = κ₀ MᵀM + λC⁻¹** (W̃
replaced by its peak κ₀), factorised once per λ. It follows per-pixel prior
weights (adaptive, envelope) exactly. pyuvimage used to precondition
unweighted priors with the gridded uv weight density instead (cheaper per
iteration); that one failed to converge on a 48² mock at a weak prior (2%
error after 5000 iterations, against 1e-5 with P), and was dropped with the
move to autoarray's solver.

**What sets the cost.** The iterations depend on how strong the chosen prior
is relative to the data: roughly λ^-0.4 at fixed data. A bright,
high-S/N source picks a weak prior, and then the uneven uv coverage sets the
conditioning; a faint one picks a strong prior, which dominates most modes
and makes the system easy. The prior-to-data ratio per pixel, λ/κ₀, is ~300
for NGC 4274 (23–270 iterations per solve at 192 × 192) and ~0.03 for the
benchmark mock (thousands at 192 × 192, `scripts/bench_solvers.py`). More
visibilities per uv cell help at a given ratio.

F and D agree with the dense path to 1e-16, and the solve and evidence agree
with a dense solve of the same system to 1e-4 and ~0.2%
(`tests/test_matfree.py`). Powell et al. stopped at ln det P, which they
report is 1–20% off; the Lanczos correction removes most of that.

**What differs from the dense path.**

- **The prior's smoothness is ν = 1, not 1.5.** ν = 1.5 has no sparse
  precision. The correlation length is still the beam, and the variance is
  normalised to 1 at the mesh centre, so the coefficient means roughly the
  same thing on both paths. The SPDE's edges are reflecting: the prior
  variance rises within about one correlation length of the mesh edge (to
  ~2× at a corner), where the field of view should hold no emission.
- **Positivity is solved differently** (see below), with the same
  semantics as the dense path: non-negative by default, `--no-positive` for
  the unconstrained solve.
- **Not available:** point components (refused), and the uncertainty
  products (`--uncertainty` is set to none with a warning), which need
  diag((F + H)⁻¹). `--reg gibbs` is refused; `matern`, `exponential`
  (treated as ν = 1 too), `gaussian` and `adaptive` are supported.
- **In-memory runs** (not streamed) do not switch; they warn that a mesh
  this size will be slow and suggest `--streaming` or a coarser `--mesh`.

**Positivity.** The non-negative fit minimises the same quadratic,
½ sᵀ(F + H)s − Dᵀs, subject to s ≥ 0, with matrix-vector products only:

- A **primal-dual interior point** (Mehrotra's predictor-corrector) on the
  KKT conditions (F + H)s − D = z, s·z = 0, s, z ≥ 0. Each step solves
  (F + H + Z S⁻¹) Δs = r by CG, preconditioned by the sparse P + Z S⁻¹ — the
  barrier's diagonal, which grows without bound near the constraints, held
  exactly. The number of steps (~10–15) hardly depends on how many pixels
  end at zero; an active-set method (projected Newton, primal-dual active
  set) was tried first and thrashed at weak priors, where a third of the
  mesh is held.
- Once the support has settled, it is read off (held where z_i > d_i s_i)
  and the free block solved exactly, with a few active-set corrections:
  the model has exact zeros, and matches scipy's NNLS of the same system
  (`tests/test_matfree.py`).
- The strength search follows the dense path: constrained throughout under
  `structure` (positivity changes the residual map), unconstrained under
  `discrepancy` and `evidence` with the delivered fit made non-negative at
  the chosen strength. The adaptive prior's first pass is non-negative too.

Measured on the real datasets (`scripts/bench_real_solvers.py`, streamed
MFS, default adaptive prior, 2 cores, the visibility pass cached). The
matrix-free columns are autoarray's solvers (2026.10.23.1); in brackets,
pyuvimage's own before the switch, which gave the same λ, χ², structure
ratio and flux to every printed digit:

| dataset | mesh | w-tilde, positive | matrix-free, positive | matrix-free, unconstrained | positive models, rms diff at the beam |
|---|---|---|---|---|---|
| PJ0116 | 50² | 34 s, 1.07 GB | 6.1 s (5.1 s) | 3.8 s (4.0 s) | 0.7% |
| PJ1446 | 40² | 15 s, 0.65 GB | 7.5 s (6.6 s) | 2.2 s (2.2 s) | 0.6% |
| Ruby | 36² | 9.3 s, 0.57 GB | 8.4 s (6.5 s) | 2.1 s (2.1 s) | 0.2% |
| 9io9 | 58² | 77 s, 1.46 GB | 22 s (15 s) | 3.8 s (4.4 s) | 0.4% |
| REBELS-25 | 54² | 69 s, 1.21 GB | 10 s (7.0 s) | 35 s (40 s) | 3.0% |
| NGC 4274 | 64² | 429 s, 2.00 GB | 65 s (49 s) | 8.1 s (12 s) | 5.1% |
| NGC 4274 | 192² | — | 486 s (266 s), 0.63 GB | 96 s (60 s) | — |

autoarray's interior point starts cold at every strength (pyuvimage's was
warm-started from the previous strength's solution during the search), and
at 192² its P costs more per iteration than the uv-density preconditioner
did, hence the slower positive fits there.

Positivity costs the matrix-free fit 1.3–4.4× (REBELS-25, where CG is slow
at its very strong prior, is faster with it), against ~2–6× on the w-tilde
path; the positive matrix-free fit is 1.4–10× faster than the positive
w-tilde one. Against the w-tilde fit, the positive models agree better than
the unconstrained ones do with each other; the remaining difference on
REBELS-25 and NGC 4274 is the prior's ν (1 against 1.5) on extended
emission. Under `discrepancy` the dense path aims at the χ² floor *under
positivity*; this path takes the unconstrained target, so PJ0116 lands at a
slightly weaker prior (structure ratio 0.69 against 0.83).

Cube mode streams as before; each channel's fit at the frozen prior is one
preconditioned CG solve.
