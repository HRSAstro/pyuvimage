# Design notes and things that bite

[← back to the README](../README.md)

## Why the model mesh is coarser than the product grid

Every product is written on one grid at one pixel scale, but the model *mesh*
is deliberately coarser than it (`oversample`, default 2). That is not
cosmetic. If the mesh spans the same grid the residual dirty image is computed
on, the normal equations force

    A^T W r = H s

so the residual map stops measuring the data misfit and becomes the prior's
pull — collapsing towards zero exactly where the prior is weak. A blank
residual then looks like a perfect fit when it is really a fit with nothing
holding it back. Keeping the product grid finer than the mesh leaves residual
power the model cannot absorb, so the map is diagnostic again. There is a
regression test for this.

Note the model image is *not* the mesh values repeated over blocks: the
rectangular mesh mapper interpolates between mesh pixel centres, so the model
is smooth. `model.fits` is built from each linear object's mapping matrix,
which reproduces the fitted visibilities to ~1e-15; block-replicating the
reconstruction instead differs by up to 45% per pixel.

## Reading the residual map

Two separate things get confused here, and the demo showed both.

**A residual quoted in sigma means nothing on its own.** A regularised model
under-fits a bright compact peak by some *fraction* of that peak, and a
fraction of a very bright peak is a lot of sigma. The demo's source peaks at
~1100 sigma, so a 4 sigma residual is an 0.4% error. Every run prints this:

```
peak brightness 0.00632 Jy/beam = 1095 sigma; largest residual 4.0 sigma
  = 0.37% of the peak (dynamic range 274:1)
```

and `summary.png` states it in the residual panel's title. CLEAN behaves the
same way.

**But a residual that does not scale with the source is a different problem.**
Run the same source at 0.05, 0.005 and 0.0005 Jy and look at the peak residual
*within one beam of the centre*:

| source flux | peak brightness | `gibbs` | `adaptive` (default) |
|---|---|---|---|
| 0.05 Jy | 1095 sigma | 10.0 sigma | **0.8 sigma** |
| 0.005 Jy | 108 sigma | 9.3 sigma | **1.1 sigma** |
| 0.0005 Jy | 9 sigma | 4.6 sigma | **1.3 sigma** |

A pure dynamic-range effect would fall by 10x with the source. The `gibbs`
central residual does not: it is nearly flat at ~9-10 sigma across a factor of
10 in brightness, so it is not a dynamic-range floor at all — it is the prior
suppressing the centre. `adaptive` removes it. This is the measurement behind
making `adaptive` the default.

Under `adaptive` the demo's residual is 4.0 sigma (0.37% of the peak) and the
central beam contributes 0.8 sigma of it, so what is left really is
dynamic-range-limited.

If you do see a compact residual that refuses to scale down, the two things
worth trying are `--reg adaptive` (if you moved off it) and `--point-sources`,
which takes sub-beam flux out of the mesh entirely.

## When chi^2 = N cannot be reached

The default criterion picks the strongest smoothing that still fits to the
noise level, `chi^2 = N`. That assumes `chi^2 = N` is reachable. On PJ0116 at
245 GHz it is not: with positivity on, the constrained fit floors at
`chi^2/N = 1.024` no matter how weak the prior is, while the *unconstrained*
solve used by the hyperparameter search gets to 1.000.

Chasing a target that cannot be met is not a near miss. Every bisection trial
reads "still too high", so the search walks the coefficient all the way down
to its lower bound, switches the prior off, and delivers the noisiest model
available. That is what produced this, and it is not subtle in the image:

| | coefficient | chi^2/N | structure ratio | flux | residual |
|---|---|---|---|---|---|
| chasing chi^2 = N | 7.2e4 | 1.036 | **0.73** | 55.6 mJy | 3.9 sigma |
| aiming at the floor | 3.6e7 | 1.079 | **0.98** | 53.4 mJy | 3.8 sigma |
| `--criterion structure` | 3.6e7 | 1.083 | **1.00** | 53.5 mJy | 3.9 sigma |

Three decades of coefficient, and `chi^2/N` moves by 0.004. It is nearly flat
in exactly the region where the answer changes, which is why it could not
choose between them; the residual *map* separates them cleanly.

Two things follow, both implemented:

**The floor is measured on the solver that will deliver the fit.** The
reachability probe used to run unconstrained, which hid the constrained
floor entirely. When the floor turns out to be above the target but within
`CHI2_UNREACHABLE_FACTOR` (1.3x) of it, the target is raised to
`floor x (1 + tolerance)` — the strongest prior that still fits essentially as
well as this model and solver can. A floor *far* above the target is a
different failure (the model genuinely cannot reproduce the data) and still
falls back to maximum evidence.

**That tolerance has to be statistical, and it was not.** It was a flat 5%
until 27 Aug, which is where the second real failure of this mechanism came
from. The standard error of `chi^2/N` is `sqrt(2/N)`, so a fixed percentage
means completely different things at different dataset sizes:

| | N | 5% is | `2·sqrt(2/N)` is |
|---|---|---|---|
| PJ0116 245 GHz | 10,316 | 3.6 sigma | 2.8% |
| Ruby 200 GHz | 296,954 | **19 sigma** | 0.52% |
| 9io9 135 GHz | 328,524 | **20 sigma** | 0.49% |

On Ruby the consequence was severe. Its `chi^2` is flat over *twelve* decades
of coefficient:

```
coefficient=1e-06   chi2/N=1.018      <- the floor
coefficient=1e+06   chi2/N=1.018
coefficient=1e+09   chi2/N=1.027
coefficient=1e+12   chi2/N=1.124
```

so "5% above the floor" is `chi^2/N = 1.069`, which the bisection reaches at a
coefficient of ~1e11 — about a thousand times stronger than the fit needs. The
delivered model was smoothed until the ring was gone, with `chi^2/N` still
reading a perfectly respectable 1.069 and the whole source sitting in the
residual map at 60 sigma.

Measured on Ruby, `--fov 3 --reg adaptive`, 26x26 mesh:

| | coefficient | chi^2/N | structure ratio | max residual |
|---|---|---|---|---|
| flat 5% tolerance | ~1e11 | 1.069 | — | **60 sigma** |
| `2·sqrt(2/N)` | 9.68e6 | 1.023 | 1.43 | 6.3 sigma |
| `--criterion structure` | 1.32e6 | 1.022 | **1.00** | 4.3 sigma |

**But note the last two rows.** Fixing the tolerance removes the catastrophe;
it does not make `chi^2` a good selector on this data. Across the adaptive
pass the structure ratio runs 0.72 -> 1.50 while `chi^2/N` moves 1.021 ->
1.023 — **0.8 sigma of `chi^2` covering the entire useful range of the
coefficient**. No choice of tolerance can select well inside a window that
narrow, which is why the run now *suggests* `--criterion structure` whenever
the delivered fit's structure ratio exceeds `STRUCTURE_RATIO_SUGGEST` (1.25)
under `discrepancy`, well below the 1.5 warning.

The tolerance is now `CHI2_FLOOR_SIGMAS` (2) standard errors of `chi^2/N`,
capped at 10% so a very small dataset is not handed unlimited slack. The
corroboration is that on both large datasets this lands within 0.1% of where
`--criterion structure` independently puts the coefficient — Ruby 1.0233
against 1.0225, 9io9 1.0321 against 1.0298 — and `structure` knows nothing
about `chi^2` at all. `CHI2_REBISECT_TOLERANCE`, the gate deciding whether the
constrained fit needs re-bisecting, follows the same scale (it is only ever
allowed to get tighter than its 3% ceiling, since a loose gate there means
skipping the re-bisection altogether).

**`--criterion structure` selects on the residual map instead.** It bisects
the coefficient until the residual map's rms equals what white noise of the
same total power would give (see "Reading the residual map"). Because
positivity changes the residual map, that search runs on the constrained
solver throughout, which makes it ~30% slower than the default. On PJ0116 the
two criteria agree to within the bisection resolution — which is the reason
`discrepancy` stays the default and `structure` is the second opinion.

**Do not use `--criterion structure` on a weakly constrained fit.** The
structure ratio is only calibrated when the residual map really would be white
at `chi^2 = N`, and on a small mock it is not: the demo dataset (400 data
points, 144 mesh pixels) sits at ratio **0.49** with `chi^2/N = 0.999`, for the
reason in "A caveat on under-constrained fits" below. Driving that ratio to 1
then over-smooths to `chi^2/N = 1.59`, which the run flags as a model that does
not reproduce the data. Use it where the data outnumber the model comfortably
and `chi^2` has gone flat — which is the real-data case it was built for.

## Which way up is the sky

For two days pyuvimage's images were mirrored in declination, and 295 tests
passed. Worth writing down, because the reason they passed is structural.

**The bug was two bugs that cancelled in the one place anyone looked.**

1. `v` had the opposite sign to the one the imaging grid wants. The grid is
   `(y, x)` with `y = dDec`, `x = -dRA`, and images are formed as
   `sum V exp[+2 pi i (u x + v y)]`. Whether that reproduces the sky depends
   on the sign convention of the measurement set's UVW column, and the two
   candidates differ by a mirror in Dec.
2. The FITS writer flipped the array twice — once in `stack()` and once on
   the way to `fits.writeto` — and two flips cancel.

So the written FITS was *unflipped*, which was correct only because the
imaging was mirrored. The file looked right; every position the run
**reported** — the wide-field survey that `--image-centre auto` uses, every
Dec quoted in a log line — was wrong.

**Why the tests did not catch it.** Every astrometry test was a round trip:
build a mock with `mock.simulate`, image it, check the source comes back where
it was put. A round trip cannot see a mirror, because the generator and the
imager share whatever convention is in force. The same blindness covered the
double flip: a test asserting `to_fits_orientation` flips, plus a test
asserting the writer's second flip flips, both passed.

**How it was settled.** Not by argument — by imaging the same visibilities
four ways and asking which matched CASA. On Ruby CO(7-6), whose source really
is at (dRA +2", dDec -2"):

| | transform | peak |
|---|---|---|
| A | `exp[+2 pi i (+u dRA + v dDec)]` | dRA -1.59, dDec +2.71 |
| B | `exp[+2 pi i (+u dRA - v dDec)]` | dRA -1.59, dDec -2.71 |
| C | `exp[+2 pi i (-u dRA + v dDec)]` | dRA +1.59, dDec +2.71 — what pyuvimage did |
| D | `exp[+2 pi i (-u dRA - v dDec)]` | dRA +1.59, dDec -2.71 — CASA |

Until December 2026 pyuvimage applied D by negating v in its `uv_wavelengths`
accessor (`V_SIGN = -1`), so that autoarray saw sky-frame baselines. From
autoarray 2026.12.12.1 autoarray applies D itself (PyAutoArray #735,
`uv_wavelengths_sky_frame_from`), so the accessor now returns the measurement
set's (u, v) unchanged — a second negation would mirror every image — and
pyuvimage's own phase kernels (point and Gaussian components, the disc model,
the wide-field survey, the pynufft transformer, the recentring ramps) convert
with `uvdata.sky_frame_uv` where the phase is formed. `mock.uv_of` returns
the accessor's (u, v), so mocks are built in the frame the imager reads.

**The test that would have caught it**, and now does:
`tests/test_sky_orientation.py` writes the visibilities of a point source out
by hand from a forward model stated explicitly in the file, and asks where
pyuvimage puts it — in the survey, in the written FITS through its own WCS,
and after recentring. No `mock.simulate`, so no shared convention to hide in.

**The lesson worth keeping.** A round trip tests self-consistency, which is
not the same as correctness, and every symmetry the round trip shares with the
code under test is invisible to it. Anything with a handedness — an axis
direction, a sign convention, a transpose — needs at least one test anchored
outside the system.

## One setting for all three real datasets

The question this was built to answer: is there a single choice that works
everywhere, so there is nothing to turn? Measured on all three real datasets,
`--reg adaptive --criterion structure`, structure ratio driven to 1.0:

| dataset | N | mesh | peak | coefficient | chi^2/N | ratio | max residual | % of peak | DR |
|---|---|---|---|---|---|---|---|---|---|
| PJ0116 245 GHz | 10,316 | 50x50 | 76 sigma | 3.55e7 | 1.083 | 1.00 | **3.9 sigma** | 5.07% | 20:1 |
| Ruby 200 GHz | 296,954 | 26x26 | 285 sigma | 1.32e6 | 1.022 | 1.00 | **4.3 sigma** | 1.52% | 66:1 |
| 9io9 135 GHz | 328,524 | 26x26 | 118 sigma | 4.72e7 | 1.017 | 1.00 | **5.0 sigma** | 4.23% | 24:1 |

30x in visibility count, 4x in peak brightness, coefficients differing by a
factor of 40 — and the residuals land in a band of 3.9-5.0 sigma. **The ratio
is the invariant, not the sigma.** Ruby's 4.3 sigma is 1.5% of its peak and
PJ0116's 3.9 sigma is 5.1% of a peak four times fainter; on a brighter source
"under 5 sigma" would be trivial and on a fainter one unreachable, with no
bearing on whether the fit is right.

**`adaptive` beats `matern` on every one of them**, at the same ratio: 6.2 ->
3.9 sigma on PJ0116, 6.2 -> 4.3 on Ruby, 9.1 -> 5.0 on 9io9. A consistent
35-45% reduction, three for three. It is already the default.

**The criterion is now chosen for you.** `--criterion auto` (the default)
takes `structure` above `CRITERION_AUTO_DATA_PER_PARAMETER` (10) data points
per mesh pixel and `discrepancy` below, and logs which and why. The threshold
is where the two regimes separate:

| | n_data / n_mesh | `auto` takes | discrepancy | structure |
|---|---|---|---|---|
| demo mock | 2.8:1 | discrepancy | chi^2/N = 0.999 at ratio 0.49 | over-smooths to chi^2/N = 1.59 |
| PJ0116 | 4.1:1 | discrepancy | **3.9 sigma**, ratio 0.88 | **3.9 sigma**, ratio 1.00 |
| Ruby | 439:1 | structure | 6.3 sigma, ratio 1.43 | **4.3 sigma**, ratio 1.00 |
| 9io9 | 486:1 | structure | 11.3 sigma, ratio 2.21 | **5.0 sigma**, ratio 1.00 |

It selects `structure` exactly where `discrepancy` fails and leaves the small
and marginal cases on the faster criterion, where it costs nothing.

The two large-N `discrepancy` rows are *after* the sqrt(2/N) tolerance fix —
before it they were 47.5 and 76.1 sigma. Fixing the tolerance moved 9io9's
coefficient by three orders of magnitude (3.07e13 -> 7.93e9) and its residual
from 76 to 11.3 sigma, and it is *still* twice what `structure` achieves. That
is the case for choosing the criterion rather than tuning the tolerance: at
these sizes chi^2 is not a strong enough discriminant to be fixed.

## Large datasets: what actually runs out

PJ0116 has 5,158 visibility samples. Two later ALMA datasets have 164,262 and
148,477 — about 30× — and they hit two separate walls.

**And a third, specific to `--reg adaptive`: it used to peak at twice the
estimate.** `fit_dataset` held the first pass's `SingleFit` for the whole of
the second pass. That object carries an `ag.FitInterferometer`, and so the
transformed mapping matrix — `n_vis × n_mesh` complex, several GB on a real
dataset — while the only thing needed from it is the brightness array already
copied out of it. Two mapping matrices alive at once. This OOM-killed 9io9
twice at the exact moment the second pass began, on a fit whose
single-inversion estimate of 5.3 GB fitted comfortably in 7.5 GB — and no
estimate of one inversion could have predicted it. The reference is now
dropped (and `gc.collect()` called) before the second pass allocates, which
makes the reported estimate correct rather than needing an adaptive fudge
factor. Pinned by
`test_the_first_adaptive_pass_is_released_before_the_second_allocates`, which
takes a weakref to the first-pass fit and asserts it is dead by the time the
"second pass" line is logged.

**The transform.** The direct DFT allocates an `n_pixels × n_vis` float64
temporary, so its cost is the *product*. 164k visibilities over a 116×116
image is 16.5 GB and numpy raises `MemoryError` before computing anything. A
NUFFT does the same transform in 20 ms. There are two backends:

- `nufftax`, JAX-native, what `TransformerNUFFT` uses. Fast and
  differentiable, but it needs a working JAX, which is exactly what
  `_jax_guard.py` exists to survive the absence of.
- `pynufft`, pure NumPy/SciPy. `pip install pynufft` and nothing else.
  `--transformer pynufft` selects it and `auto` reaches for it when JAX is
  missing. The transformer is **vendored** into `fitting.py` (from
  autoarray's MIT-licensed `TransformerNUFFTPyNUFFT`, with the half-pixel fix
  below): PyAutoArray PR #475 deleted that class outright in 2026.8.23.1, and
  an earlier pyuvimage subclassed it at import time — so one
  `pip install -U autoarray` broke the package before it could import.
  Vendoring the ~60 lines keeps the no-JAX NUFFT path alive on every
  autoarray version; it is built lazily, so importing pyuvimage never
  requires pynufft either.

**A half-pixel bug in the pynufft path.** `autoarray.TransformerNUFFTPyNUFFT`
builds `self.shift` — the phase ramp that aligns its grid convention with the
DFT's — in `__init__` and never applies it, so the two transformers in the
same library place the image grid half a pixel apart in both axes. Measured on
the demo mock, the disagreement grows linearly with baseline length exactly as
a phase error must: 9% of the visibility rms at the shortest baselines, 38% at
the longest, and multiplying by `shift` once recovers the DFT to 1e-5.

A fit built entirely on the uncorrected transformer still converges — the
mapping matrix and the model visibilities share the offset — it just puts the
sky half a pixel from where every DFT-computed product puts it. The amplitudes
are untouched, so nothing amplitude-based catches it.
`pynufft_transformer_class()` applies the shift;
`tests/test_pynufft_transformer.py` pins it in both directions, including a
guard that fails if upstream fixes it (which would make the wrapper
double-shift). **Whether `nufftax` shares the convention is still unanswered
here** — no container available could run JAX — so the same file carries
`test_the_jax_nufft_agrees_with_the_dft`, which skips without JAX and settles
it on any machine that has it.

**Memory, which the NUFFT does not fix.** The inversion builds an
`n_vis × n_mesh` matrix whatever the transformer, and this autoarray has no
w-tilde path. Measured on Ruby (148k visibilities), it works out at about
`n_vis × n_mesh × 44 bytes`:

| mesh at 8" | per evaluation | peak RSS |
|---|---|---|
| 16 (0.50"/px) | 12 s | 1.9 GB |
| 24 (0.33"/px) | 25 s | 3.8 GB |
| 32 (0.25"/px) | ~44 s | ~6.7 GB |
| 70 (0.11"/px, Nyquist) | ~210 s | ~32 GB |

There is a second term the estimate used to ignore, and it is the one that
bites when the mesh outgrows the data. The mapping matrix *itself* — mesh
pixels onto the image grid, before any transform — is `n_image × n_mesh`
float64, so ~`32 × n_mesh²` bytes at `oversample 2`. On any real dataset that
is nothing (0.2 GB at a 50×50 mesh, against Ruby's 4.8 GB), but it does not
scale with `n_vis` at all, so on a fine mesh over few visibilities it *is* the
cost: 200 visibilities forced onto a 222×222 mesh by `--pixel-scale nyquist`
on a sparse long tail estimated at 0.8 GB and asked NumPy for 78. Linux
refuses that outright; macOS overcommits and the kernel kills the process,
which is the failure `check_memory` exists to pre-empt. Both terms are now in
`estimate_peak_memory_gb`, and in the mesh it recommends — the cost is
quadratic in the mesh once the second term is counted, so solving only the
linear one advised a mesh that still did not fit.

**And a third, which is the data itself.** On the sparse path the *inversion*
is independent of the visibility count — F comes from the kernel, D from one
adjoint — but the load path held every visibility resident for the whole run:
`UVData`, its `flattened()` copy, autoarray's `Interferometer` and the
per-likelihood model and residual vectors, ~136 bytes each. On a 202-million
sample MFS cube that was 27 GB on a model of 324 pixels, and the memory report
said the fit was "independent of the visibilities" as the kernel killed it.

`streaming.py` removes the dependence rather than counting it. Every quantity
the sparse fit consumes is a sum over visibilities — the kernel
`Σ w cos(dx·ku + dy·kv)`, the dirty image (adjoint of d/σ²), the dirty beam
(adjoint of w), Σw, dᵀN⁻¹d, Σ log 2πσ² — so it reads the file once in channel
blocks (zipfile-streamed for a deflated `.npz`, memory-mapped for a FITS
directory), folds each block in, and discards it. The fit then runs on a stub
`Interferometer` carrying the operator and eight placeholder visibilities;
everything that would otherwise read the data or noise arrays goes through
`fitting.streamed_terms_of` / `n_data_of` and reads the terms. The residual
map needs no model visibilities either: the dirty image of the model's
visibilities *is* `W̃ ⋆ (M s)` — that is the w-tilde identity — so it is
`dirty(data) − W̃⋆model`, exact to ~1e-15 against imaging the visibilities.
The terms are cached beside the output, keyed on the file's identity (path,
size, mtime) and the geometry — a hash of the arrays would be the pass the
cache exists to skip — so a re-fit reads no visibilities at all.

Measured: peak RSS of the accumulation is flat at 0.18 GB from 0.5M to 2M
samples (the delta over baseline is 36 MB, one chunk and its transformer),
where holding the data would have grown 4×. The cost moves to time — one
pass through every sample, ~60 µs each with a DFT per chunk on the 2-core
container. Cube mode is the same pass read one channel at a time, folded into
one set of terms per channel (the MFS terms are their sum — every term is a
sum over visibilities); recentring is the phase ramp applied chunk by chunk,
with `auto` imaging the whole stream once to find the source. Not streamed:
point components (dense-only anyway). The default (`streaming="auto"`)
wherever the dataset is a file and the inversion is sparse, in memory
otherwise with the reason logged; `--no-streaming` and `--reload` are the two
overrides.

So the field of view is the expensive parameter, quadratically. Which is why
`--image-centre` matters: both of these sources sit 3–4″ off the phase centre,
so reaching them from the centre forced an 8″ field. Recentred, Ruby's ring
needs 3″ — the same source at full Nyquist resolution for 4.4 GB instead of
32 GB. The recentring is an exact phase ramp, `V' = V exp(2πi(u·x₀ + v·y₀))`,
the same operation as CASA's `phaseshift` minus the w-term, which is
negligible over a few arcsec. `CRVAL` moves with the grid, so the astrometry
is unchanged — that is the one way this could do real damage silently, and
`tests/test_image_centre.py` covers it.

## Where the time goes once the data are out of the way

With the visibilities streamed and the kernel cached, a fit is a sequence
of solves of one n_mesh × n_mesh system, and on a real field the
non-negative ones dominate everything else. The unconstrained solve is a
Cholesky, 0.3 s on a 50×50 mesh. The non-negative solve is an active-set
iteration (autoarray's fnnls) whose cost is the number of times the active
set changes on the way from its starting guess to the answer; autoarray
starts it from the sign of the unconstrained solution, and on a field that
is mostly empty sky half of those signs are wrong. Measured on a 50×50
mesh: 20–40 s per solve here, ~100 s on the laptop that ran J0116 — and a
positive-only fit with the uncertainty map made about fifteen of them per
adaptive pass (the reachability probe, the three solver checks, the
re-bisection gate, the delivered fit, and every step of the systematic
window walk). That was the ten-minute silence after "the constrained fit
cannot go below…" on J0116.

The optimum is unique — F + H is positive definite — and its support moves
slowly with the prior's strength, so a solve seeded from the support of a
previous non-negative solution at a nearby strength converges in a few
iterations: 0.2–4 s for half-decade steps, agreeing with the cold solve to
~1e-11 relative. It also carries across *priors* at the same weak strength:
the second adaptive pass's reachability probe seeded from the first pass's
takes 0.2 s instead of 35. `LinearSystem` pools every non-negative solution
it produces, keyed by log10 trace(H) — a scalar that scales with the
coefficient and is comparable across priors — and any solve asked for with
`warm_start=True` seeds from the nearest one *within a decade*. Not further:
a seed from the wrong regime leads the active set through more changes than
the unconstrained signs do (18 decades away, 60 s where the cold solve took
7; on J0116 a 3-decade cap let two far seeds in and a three-solve check took
18 minutes). A seed whose support is singular at the new strength fails
inside fnnls in milliseconds and falls back to the cold path. The searches,
probes and the window walk opt in; `Trial` itself and the delivered fit do
not, because a `Trial` is meant to reproduce the framework fit to the bit and
the seed changes the last digits.

The other lever is not to solve the same system twice. The constrained
solution at the chosen coefficient *is* the delivered fit, so `fit_dataset`
now solves the delivered fit first and reads the solver check and the
re-bisection gate off it; and the "does the solver respond to the prior at
all" comparison uses the two constrained solutions already in hand — the
search's reachability probe at the weakest prior and the chosen fit — when
they sit three or more decades apart and the *unconstrained* models at the
same two strengths differ (so the prior demonstrably acts between them). Only
a coefficient chosen within three decades of the weakest prior, or a pair the
prior does not separate, costs one more constrained solve, six decades up.
Per adaptive pass that leaves two cold non-negative solves: the reachability
probe (seeded on the second pass from the first's) and the delivered fit,
which is the framework's own and cannot be seeded from outside.

## Known issue: the mask edge

On the mocks the largest residual is usually at the circular mask boundary
(~5 sigma), not at the source: edge mesh pixels are poorly constrained and
absorb flux. Judge a fit from the interior, and treat edge features with
suspicion. `Settings(use_edge_zeroed_pixels=True)` upstream is the likely fix
and is not yet wired in.

## A caveat on under-constrained fits

If the model has more pixels than data points, the fit is under-constrained:
faint structure is set by the prior rather than the data, and the residual map
can sit below the noise even at `chi^2/N = 1` (a few visibilities carry the
whole `chi^2` budget while the rest are overfitted). pyuvimage warns when this
happens. It is not a concern for real datasets, where visibilities greatly
outnumber pixels, but it does mean sparse or heavily-averaged data should be
read with care — check `residual.fits` and `prior_scan.json`.

In that regime the two criteria also pull apart, and which is preferable is
data-dependent: `discrepancy` refuses to fit below the noise (so sidelobes are
not absorbed) but can over-smooth a bright compact core to get there, while
`evidence` preserves the core but, with far more pixels than data, may drive
chi^2 towards zero. If a fit looks over-smoothed at the peak, try
`--criterion evidence`; if it looks like it contains beam sidelobes, stay on
`discrepancy`. With visibilities outnumbering pixels the two agree.
