# Full parameter reference

[← back to the README](../README.md)

Every run writes `input_parameters.json` (what it was given, re-runnable
with `--config`), `fit_parameters.json` (what that resolved to), and
`prior_scan.json` with every hyperparameter trial. Defaults in **bold**.

Any flag on this page can be set in a JSON file instead — see
[Parameters from a file](#parameters-from-a-file) at the end.

**Source prior** (the prior on the pixelized source; PyAutoLabs' shipped
default for a pixelized source is the Matern kernel, so it is ours too)

| Parameter | Default | Meaning |
|---|---|---|
| `--reg` | **adaptive** | `adaptive`: two-stage, the prior's *amplitude* follows a first-pass model as `b^power` — the default, best extended model and no central artefact. `gibbs`: non-stationary, the prior's *correlation length* shortens where the source is bright — sharpest on a single compact feature, but leaves a central residual on extended sources. `matern`/`exponential`: stationary Gaussian-process prior, `H = coefficient x C^-1` with `C` a Matern/exponential covariance between mesh pixels. `gaussian`: matern modulated by a Gaussian envelope on the prior width — **recommended when visibilities are sparse**. `constant`: nearest-neighbour gradient (rank-deficient — its evidence is ill-behaved). |
| `--adapt-power` | **2** | Exponent in the `adaptive`/`gibbs` brightness weighting. |
| `--envelope-fwhm` | **auto** | For `--reg gaussian`: FWHM [arcsec] of the envelope. `auto` sizes it from the extent of significant emission in the dirty image (at least 3 beams, at most `fov/2`); `optimise` fits it as a free hyperparameter alongside the coefficient. |
| `--envelope-centre` | **auto** | `auto` places the envelope at the **dirty-image peak** — not the phase centre, since the source need not sit there — or `centre`, or `"x,y"` in arcsec from the phase centre (image axes, +x right, +y up — the same convention as `--image-centre` and `--point`). |
| `--envelope-floor` | **0.01** | Prior width far from the envelope relative to its peak. Smaller suppresses distant structure more strongly. |
| `--lambda` | **auto** | Prior strength (the regularisation coefficient). Optimised; searched over `LogUniform(1e-6, 1e6)`, matching PyAutoLabs' shipped prior. |
| `--scale` | **auto** = beam | Correlation length **in arcsec**. `auto` sets it to the synthesised beam size `sqrt(bmaj x bmin)` — structure finer than the beam is not constrained by the data. `optimise` fits it instead. |
| `--nu` | **1.5** | Matern smoothness (0.5 = exponential, higher = smoother). Fixed by default; PyAutoLabs fit it with `Uniform(0.5, 5.5)`. |
| `--criterion` | **auto** | How the coefficient is chosen. `auto` picks between `discrepancy` and `structure` on data per model pixel — `structure` above 10 data points per mesh pixel, `discrepancy` below — and logs which it took and why. The rest force one. `discrepancy`: the strongest smoothing that still fits to the noise level, `chi^2 = chi2_target x N`. `structure`: the smoothing that makes the residual *map* look like noise (structure ratio 1) — more discriminating when `chi^2` is nearly flat in the coefficient, which happens on real data. Only meaningful on a well-constrained fit; on small mocks the ratio reads ~0.5 at `chi^2 = N` and this criterion over-smooths (see design-notes.md). `evidence`: maximise the Bayesian evidence (PyAutoLabs' choice; prefer it when visibilities outnumber pixels). |
| `--chi2-target` | **1.0** | Target `chi^2/N` for the discrepancy criterion. If the model cannot reach it, the search aims just above the achievable floor instead — by `2·sqrt(2/N)`, the standard error of `chi^2/N`, not a fixed percentage. See design-notes.md. |

**Geometry** (all derived from `--fov`, the one required input)

| Parameter | Default | Meaning |
|---|---|---|
| `--fov` | *required* | Full field of view in arcsec. Must cover all emission. |
| `--pixel-scale` | **auto** | Model-mesh scale. `auto` = `0.5/b_95`, Nyquist of the baseline 95% of unflagged samples fall within — what the bulk of the data actually supports. `nyquist` = `0.5/b_max`, Nyquist of the *longest* baseline: finer, several times slower, and more mesh than a sparse long-baseline tail can constrain. `fine` = half that again. Or a value in arcsec. Products are written on a grid `oversample` times finer, so they are always finer than the mesh. |
| `--noise-chunk` (on `pyuvimage import` and `convert`) | **600** | How finely `--noise difference` resolves the noise in time, in seconds. Blocks with too few integrations fall back to one sigma per baseline automatically; `0` forces that everywhere. See [noise.md](noise.md). |
| `--mesh` | derived | Mesh pixels per side; overrides `--pixel-scale`. Above 100 × 100 the streamed path switches to the matrix-free solve ([matrix-free.md](matrix-free.md)): positivity as on the dense path; no point components or uncertainty maps there yet. |
| `--mesh-type` | `rectangular` | `hilbert`: a Delaunay mesh whose points follow the S/N of a quick first pass (`--hilbert-weighting`), so a compact source in a wide field needs far fewer pixels; always on the w-tilde path. [adaptive-mesh.md](adaptive-mesh.md) |
| `--mesh-points` | ¼ of the nominal mesh | `--mesh-type hilbert`: how many points. |
| `--hilbert-weighting` | `snr` | `--mesh-type hilbert`: how the points are shared out. `snr`: by the first pass's S/N (autoarray's `HilbertSNR`: 25% even, 70% by a soft S/N that ignores noise below S/N 2 and saturates on bright emission, 5% to the peak, ≤ 8 points per pixel). `peak`: the earlier density ∝ max((brightness/peak)^power, floor). [adaptive-mesh.md](adaptive-mesh.md) |
| `--hilbert-power`, `--hilbert-floor` | 1, 0.02 | `--hilbert-weighting peak` only: point density ∝ max((brightness/peak)^power, floor). Power < 1 spreads points from the peaks into fainter emission. |
| `--mask` | none | An emission mask — CASA region (`.crtf`), DS9 region (`.reg`) or FITS mask (e.g. from `pyuvimage mask`). The model is held at zero outside it, so the large-scale sidelobes of bright extended emission cannot be absorbed as flux across the field. Implies positivity; not yet with point components. [adaptive-mesh.md](adaptive-mesh.md) |
| `--cube-mesh` | `auto` | Cube mode: `channel` gives each channel its own Hilbert mesh (points follow that channel's emission); `shared` uses the MFS fit's mesh for all. `auto` = `channel` for `--mesh-type hilbert`, `shared` otherwise. [adaptive-mesh.md](adaptive-mesh.md) |
| `--image-centre` | **0,0** | Where to centre the reconstruction, as an offset in arcsec from the phase centre. `0,0` is the phase centre and is the default; `centre` is a synonym kept for older scripts. `auto` = the brightest peak in a wide-field dirty image. Or `x,y` in arcsec from the phase centre in **image axes** — +x right and +y up, as you read it off `summary.png`. RA increases leftward, so `x = -dRA`; products are written in dRA/dDec. Same convention as `--point`. A negative x needs the `=` form: `--image-centre="-2.3,0.3"`. Cost goes as `--fov` squared, so recentring on a source a few arcsec off the phase centre is far cheaper than growing the field to reach it — 8″ → 3″ on one real dataset was 32 GB → 4.4 GB *at finer resolution*. The visibilities are rotated by an exact phase ramp and `CRVAL` follows, so the astrometry is unchanged. |
| `--transformer` | **auto** | `auto` picks the direct DFT while it is affordable, then a NUFFT. On the **dense** path it prefers `pynufft` wherever the JAX one's mapping-matrix gather buffer would not fit, which is most real datasets (see below). On the **sparse** path that buffer never exists — no mapping matrix is transformed — so the JAX NUFFT is used, which is also the pairing upstream tests. On 9io9 the difference is 1488 GB of imagined cost against 1.0 GB of real cost. `dft`, `nufft`, `pynufft` force one. The DFT allocates `n_pixels × n_vis`, so on 164k visibilities over a 116×116 image it needs 16.5 GB and a NUFFT needs 20 ms — `pip install pynufft` is the fix and needs no JAX. |
| (oversample) | **2** | Image grid / model mesh ratio. Products are written on a grid twice as fine as the model mesh. It must be >1: see "the grid trap" in `design-notes.md`. |
| `mask_shape` | **square** | Reconstruction region. A circular mask leaves the mesh's corner pixels covering no image pixels, so no data constrains them and the prior alone sets their value — worth ~29% of the source flux in spurious corner blobs on one test. |

**Point sources** (all opt-in; nothing is added unless asked for)

| Parameter | Default | Meaning |
|---|---|---|
| `--point-sources` | off | Fit analytic delta components, auto-detecting their positions. |
| `--point x,y` | — (none) | Fit a point at this offset in arcsec from the phase centre (`--point=0,0` is the phase centre itself), in **image axes** (+x right, +y up — same as `--image-centre`; `x = -dRA`). The position is refined. Repeatable; implies `--point-sources` and disables auto-detection. A negative x needs the `=` form: `--point="-1.2,0.4"`. Fitted positions are *reported* in dRA/dDec, matching the FITS WCS. |
| `--point-significance` | **5** | Keep auto-detected points above this significance. |
| `--max-points` | **5** | Most auto-detected components to keep. |
| `--no-point-retune` | off (retune **on**) | Keep the mesh-only regularisation instead of re-tuning it with the points present -- to `chi^2 = N` under `--criterion discrepancy`, to a structure ratio of 1 (for the combined mesh + point residual) under `structure`, which `auto` picks on large data. Not applied when `--lambda` fixes the coefficient. |

In `--mode cube` the MFS pass decides *where* the points are and every channel then fits its own amplitude at those fixed positions, so a point's spectrum comes out per plane (`point_sources.json` lists it under `channels`; the FITS header's `PTFLUX` is the mean over planes). Positions are not re-refined per channel.

**Uncertainty**

| Parameter | Default | Meaning |
|---|---|---|
| `--uncertainty` | `none` | What the uncertainty products contain. `none`: no `uncertainty.fits` or `snr.fits` (fastest). `statistical`: the posterior width at the fitted prior strength. `bayesian`: the posterior marginalised over the prior strength, weighted by the evidence (also `model_bayesian.fits`, the posterior mean those errors belong to). See [uncertainty.md](uncertainty.md) for how far each can be trusted. Replaces `--no-uncertainty`; old config files with `"no-uncertainty": false` run as `statistical` (the statistical + prior-systematic map they made was removed in Oct 2026). |
| `--posterior-samples` | `0` | Write N draws from the posterior to `posterior_samples.npz`, from the covariance `--uncertainty` names (`statistical` if `none`). Each draw is the model plus a correlated offset; compute anything from each and the scatter is its error, correlations included. `scripts/moment_maps.py` turns them into moment-map errors. Not for fits with point components or the matrix-free solve. See [uncertainty.md](uncertainty.md#posterior-samples). |

**Solver / data**

| Parameter | Default | Meaning |
|---|---|---|
| `--no-positive` | off (positivity **on**) | The inversion solves `(F + H)s = D`; positivity uses a non-negative solver. The hyperparameter search always uses the fast unconstrained solve, then the coefficient is re-bisected with the constrained solver so the delivered model really does fit to the noise. |
| `--enforce-positive` | off | Keep positivity even when the solver looks unreliable. **Note:** positivity applies to the mesh-only solve. With `--point-sources`, the bordered system is eliminated by an unconstrained Cholesky solve, so the delivered mesh may contain small negative values whatever this is set to (measured on the demo: 0 negative mesh pixels without points, 78 carrying 0.59% of the flux with them). The point amplitudes are unaffected. pyuvimage warns when this applies. By default pyuvimage probes the non-negative solver and **silently falls back to the unconstrained solve** if it is ignoring the prior or fitting far worse — see below. Use this when a strictly non-negative model matters more than the best image. |
| `--inversion` | **auto** | How the curvature matrix `F` is built. `auto` takes `sparse` at or above 5000 visibilities and `dense` below, and falls back to `dense` whenever sparse cannot give the same answer — JAX missing, a transformer whose adjoint is not scale-consistent, or σ_re and σ_im differing by more than 5% — logging which and why. Naming `sparse` explicitly raises instead of falling back. `dense` forms the `n_vis x n_mesh` mapping matrix — the allocation that limits every large dataset. `sparse` uses the w-tilde formalism: one streaming pass over the visibilities builds a small translation-invariant kernel, and `F` is then assembled from it by FFT, so its cost stops depending on the number of visibilities. Works in MFS and cube mode, and with `--point-sources` (their cross-terms come from one adjoint transform per point column, never the dense matrix — see below). Needs JAX. Experimental: it has not yet been compared against `dense` under conditions that would establish they agree. See below. |
| `--kernel-cache` | beside the output | `--inversion sparse` only: where w-tilde kernels are kept. The kernel depends on the uv coverage, the noise and the geometry and nothing else, so re-fitting the same field with different regularisation reuses it. |
| `--streaming` / `--no-streaming` | **auto** | Read the visibilities once, in chunks, and hold nothing per visibility. The w-tilde kernel, the dirty images and the χ² constants are accumulated in one pass — cached beside the output or in `--kernel-cache` — and the fit runs on them alone, so memory does not depend on the visibility count: a 200-million-sample MFS cube fits in about a gigabyte. The cost is time (one pass over every sample; a cached re-fit reads none). `auto` streams whenever the run can be streamed — a dataset on disk, the sparse inversion (at or above the same 5000-visibility threshold `--inversion auto` uses, or named), no `--point-sources` in cube mode (MFS points stream: the pass also accumulates the kernel and dirty image on grids 8× finer than the image, which roughly doubles its time; needs nufftax) — and otherwise runs in memory, logging why (`streaming auto -> in memory: …`). Cube mode streams one channel at a time into one set of terms per channel (cached per channel; the shared prior is fitted on their sum, or under `--cube-prior channel` on a 1-in-n_chan Bernoulli thinning accumulated in the same pass); `--image-centre` applies the same phase ramp per chunk, and `auto` images the whole stream once to find the source (cached). `--streaming` names it, so an unsupported combination refuses rather than falling back; `--no-streaming` is the in-memory path regardless. |
| `--no-pynufft-shift` | off | Reproduce the uncorrected upstream pynufft transformer (no half-pixel phase ramp). Self-consistent, but the sky lands half a pixel from the WCS in both axes; pynufft backend only. For comparison — see [large-datasets.md](large-datasets.md). |
| `--reload` | off | Read the visibilities again even when the streamed terms (or the w-tilde kernel) for this file and geometry are cached, and replace the cache. The cache is keyed on the file's path, size and modification time, so this is for a file rewritten in place with both unchanged, or for ruling the cache out. |
| `--chunk-k` | 4096 | streaming only: visibilities per chunk. Larger is faster and costs more per chunk (the per-chunk DFT is `n_image × N` complex). |
| `--mode` | **mfs** | `mfs` fits all channels jointly to one image; `cube` fits each channel with a shared prior — see `--cube-prior`. |
| `--cube-prior` | **mfs** | Cube mode only: what the shared prior is fitted on. `mfs` uses every channel's visibilities at once — on the streamed path that is the sum of the per-channel terms and costs nothing extra. `channel` uses a random 1-in-`n_chan` subset — the same amount of data each channel fit will have — which was the default while the in-memory MFS pass was the single step that made a cube run out of memory (Ruby CO(7-6): 2.9 GB per channel against 20.1 GB for that one pass); streaming removed that cost. Both share **one** strength across the channels. `per-channel` lets each channel choose its own strength by the run's criterion, with the MFS fit's correlation length held — for line cubes, where no one strength suits every channel (a search per channel, so several times slower). See below. |
| `--workers` | **1** | Cube mode only: how many channels to fit at once, each in its own process (spawned, so safe on macOS and with JAX/numba). `0` or `auto` = one per core. Capped by the number of channels and by memory: each worker needs one channel fit's peak (the per-channel figure `check_memory` reports) plus ~0.6 GB for its own interpreter and imports, and the count is reduced until that fits in what is available. BLAS threads are divided between the workers (cores ÷ workers each) so they do not oversubscribe the machine. Works on the in-memory and streamed paths; the shared-prior pass before the channels is unchanged. |
| `--spw` (on `pyuvimage import`) | **0** | Spectral window(s): one DATA_DESC_ID, a comma-separated list or range (`0,2`, `0-3`), or `all`. Several are imaged together by MFS. |
| `--noise` (on `pyuvimage import` and `convert`) | **difference** | How the per-visibility noise is set. MS weights are relative, not absolute, so the scale is always recomputed from the data. `difference`: from the visibilities alone. `hybrid`: adds the weight column's time profile. `scaled`: whole shape from the weights. `sigma`: trust `SIGMA` as absolute, and warn. On `convert`, `keep` (the default there) leaves the stored map alone. Full discussion in [noise.md](noise.md). |
| `--dish-diameter`, `--no-pb` | from MS | Gaussian primary beam, FWHM = `1.13 lambda/D`, centred on the phase centre (the pointing) even when `--image-centre` has moved the grid. |
| `--pb-in-model` | off | Put the primary beam in the forward model: the data are modelled as P × (true sky), with autoarray's Gaussian PB applied per image pixel (`Interferometer(primary_beam=...)`: F = MᵀPW̃PM, D = MᵀPd̃), so the source prior acts on the true sky instead of the apparent (PB-dimmed) sky. The mesh values are the true sky; `model` stays apparent and `model_pbcor` true. Sparse inversion only (chosen automatically under `--inversion auto`). Effect at the PB edge: less noise amplified by the PB correction, faint edge emission pulled lower. On a mock with clumps at PB 0.3–0.5 the evidence preferred it by 50–75 in log Z under `matern` and by ~4 under `adaptive` (`scripts/mock_pb_in_model.py`, with the earlier prior-based form). |


## When positivity is turned off for you

`positive_only` defaults on, but pyuvimage will disable it mid-fit if the
non-negative solver misbehaves. This happens more often than you would expect
— it fired on both Ruby and 9io9 — so it is worth knowing the three checks and
how to see which solver actually ran.

**Where it happens.** All three are in `fitting.fit_dataset`, and all three
only apply when the coefficient is being optimised (`--lambda auto`). A fixed
coefficient skips them entirely.

| # | when | the test | why |
|---|---|---|---|
| 1 | before the hyperparameter search | constrained vs unconstrained `chi^2` at coefficient 1: disable if `chi2_pos > max(2 x chi2_free, chi2_free + 2 n_vis)` | the solver is simply failing on this data |
| 2 | same place, if #1 passes | `chi^2` at coefficient `1e-3` vs `1e9`, twelve decades apart: disable if they agree to within 1% | the solver is *ignoring the prior*. No real prior gives the same `chi^2` at both ends. On one mock every coefficient from `1e-6` to `5.9` returned `chi^2/N = 1.159` to four figures |
| 3 | after the constrained re-bisection | the bisection's own trials: disable if `chi^2` spreads by <1% across more than 3 decades of coefficient | the same symptom as #2, caught on the real trials rather than a probe |

Check #2 is the one that fires on real data. It is why a Ruby fit that reports
`--reg matern --criterion structure` is in fact running **unconstrained**.

**How to tell what ran.** The fit logs *"the non-negative solver is unreliable
on this data: …"* at WARNING, and `fit_parameters.json` records the solver that
actually delivered the model under `solver.positive_only` — not what you asked
for. (Until 26 Aug it recorded the request, which was a lie on exactly these
fits.)

**How to override.** `--enforce-positive` keeps positivity through all three
checks and downgrades them to a warning. The model is then guaranteed
non-negative, but the prior may have little effect on it — which is the
trade-off the automatic fallback exists to avoid.


## Why `auto` never picks the JAX NUFFT

The JAX NUFFT is the faster transform and the worse *transformer* for this
job, because of one line in how the mapping matrix is transformed.

`TransformerNUFFT.transform_mapping_matrix` scatters every mesh pixel into its
own image and passes the whole stack through a single batched `nufft2d2`.
Inside nufftax, the type-2 interpolation materialises its gather buffer in
full (`core/spread.py`):

```python
fw_gathered = fw_flat[:, indices_flat].reshape(-1, M, nspread, nspread)
c = jnp.sum(fw_gathered * weights_2d[None, :, :, :], axis=(-2, -1))
```

That array is `n_mesh × n_vis × nspread²` complex128, and nufftax is not
jitted, so nothing fuses it away — the weighted product is a second array the
same size. `nspread` is the kernel width for the requested precision, and
autoarray asks for `eps=1e-12`, the widest nufftax will build: **14**, so 196
taps per visibility per mesh pixel.

| | mapping matrix | nufftax gather buffer |
|---|---|---|
| Ruby, 20×20 mesh, 148,477 vis | 0.5 GB | **186 GB** |
| 9io9, 50×50 mesh, 328,524 vis | 7 GB | **2,600 GB** |

autoarray knows about this buffer — its `chunk_size` argument exists to cap it,
and its own docstring says chunking is *required* above a few million
visibilities — but `transform_mapping_matrix` is the one path that never
consults `chunk_size`.

pynufft has no equivalent: its mapping-matrix transform is a loop over mesh
pixels that never holds more than one column. So `--transformer auto` compares
the JAX buffer against available memory and takes pynufft when it will not
fit, saying so in the log.

**In practice that is always.** The two thresholds do not overlap, and not by a
little:

| | condition |
|---|---|
| the DFT gives up when | `n_vis × n_image_pixels > 1e8`, i.e. `n_vis × n_mesh > 2.5e7` at `oversample 2` |
| the JAX gather fits when | `n_vis × n_mesh ≤ 1.9e5` on a 4.7 GB machine |

A factor of 133 apart. Raising the memory does not help much either, since the
gap is fixed: **a window opens only on a machine with ~627 GB of RAM**, and
even then only for meshes of 8–16 pixels a side. A brute-force sweep over
`(mesh, n_vis)` at 4.7, 16 and 64 GB finds no combination where `auto` picks
it.

So the JAX NUFFT is reachable only through an explicit `--transformer nufft`,
where the mapping-matrix transform is split into blocks small enough to
survive — correct, and considerably slower than pynufft, since it multiplies
the NUFFT calls on *every* trial of the hyperparameter search. The memory
check stays because it is the right general mechanism: if upstream ever makes
`transform_mapping_matrix` honour `chunk_size`, the JAX path becomes reachable
again with no change here.

**None of this makes JAX pointless.** It is required by autoarray's w-tilde
(`InversionInterferometerSparse`) path, which sidesteps the mapping matrix
altogether and is where the real gain is — see the CASA comparison in the
project notes. JAX's value to us is the inversion, not the transform.

None of this affects the DFT path, `--transformer pynufft`, or JAX's use
anywhere else in the fit.


## What the cube's shared prior is fitted on

Cube mode fits each channel separately and gives them all the same prior, so
the planes are mutually consistent. The question is what that prior should be
fitted on — and until 27 Aug the answer was "one MFS fit over every channel's
visibilities", which is both the most expensive step in the run and the wrong
size.

**Wrong size** because the prior is *applied* to single channels. A
coefficient chosen so that all `n_chan` channels together fit to the noise is
not the coefficient a single channel wants. Measured on Ruby 200 GHz
continuum, fitting the full set against a random 1/8 of it:

| criterion | full | 1/8, raw | 1/8, x8 | ratio to full |
|---|---|---|---|---|
| `structure` | 1.883e8 | 5.008e8 | 4.007e9 | **21.3** |
| `discrepancy` | 2.920e8 | 3.991e7 | 3.193e8 | **1.09** |

The `discrepancy` row is the algebra working. `(F + lambda C^-1)s = D` has `F`
and `D` both sums over visibilities, so thinning by `f` and scaling `lambda`
by `f` reproduces the identical model — and `chi^2/N` is invariant under that,
so the criterion agrees. 9% is the scatter from the thinned uv coverage.

The `structure` row is why the coefficient must **not** be scaled back. A
whiter residual map is not a scale-invariant target: a fit with an eighth of
the data genuinely wants a much stronger prior, and the criterion says so — 21
times stronger than the scaling law would predict. Since `--criterion auto`
takes `structure` on any well-constrained fit, scaling back would be wrong
where it matters most.

So `--cube-prior channel` fits the prior on a random 1-in-`n_chan` subset
drawn across all channels — a dataset the size of the ones the prior will be
applied to — and uses the coefficient as fitted. The subset is drawn from
every channel rather than taken as one channel so that the sky it sees is
the band average, which matters for a line cube where a single channel may
be nearly empty.

`--cube-prior mfs` (the default since streaming) fits it on every
visibility. It was the memory argument that made `channel` the default: the
in-memory MFS pass held every channel's mapping matrix at once. On the
streamed path the MFS terms are the sum of the per-channel terms already in
hand, so that pass costs nothing, and a prior fitted on all the data is the
better-constrained one.

`--cube-prior per-channel` keeps the MFS pass (on the 1-in-`n_chan` subset)
for the correlation length, the adaptive prior's first pass and any shared
mesh, and then searches each channel's strength on that channel's own data.
A shared strength assumes one sky in every channel. A line cube breaks that:
the MFS fit cannot reach χ²/N = 1 (one image cannot follow emission that
moves between channels), its strength falls back to the evidence, and that
strength is several times too stiff for any one channel — NGC 4274 CO(2-1)
kept 7–10σ residuals on the line at the shared strength
(docs/adaptive-mesh.md). Each channel's strength is logged and recorded as
`source_prior.channel_coefficients` in `fit_parameters.json`. It cannot be
combined with a fixed `--lambda`.

**Costs**, on Ruby CO(7-6) at `--fov 3` (613,512 samples, 8 channels, 27x27
mesh): 2.9 GB for the prior pass and each channel fit, against 20.1 GB for the
MFS pass. `pyuvimage fit` reports both figures before allocating anything.


## The sparse (w-tilde) inversion

`--inversion sparse` changes how `F = M^T N^-1 M` is computed, and nothing
else — the image, the criterion, the regularisation and the products all
follow the same code afterwards. In principle the two paths give the same
answer; **that has not yet been demonstrated**, so treat the sparse path as
experimental (see "What has and has not been verified" below). What changes
is what it costs:

| | dense | sparse |
|---|---|---|
| largest allocation | `n_vis x n_mesh` mapping matrix | `n_image x chunk_k` streaming buffer |
| Ruby CO(7-6) that allocation | 21.6 GB | 0.10 MB kernel |
| the *inversion* scales with the number of visibilities | yes | **no** |
| *holding the dataset* scales with the number of visibilities | yes, ~136 B each | yes, ~136 B each |

The first of those rows is the whole point, and it is the lesson taken from
CASA's `tclean`: stream the data onto a fixed-size grid rather than holding a
matrix whose size is the data. A dataset ten times larger costs ten times the
*time* in the kernel build and not one byte more memory **in the inversion**.

The second row is the part this document used to leave out. The visibilities
still have to be somewhere: the `UVData`, its flattened copy, autoarray's
dataset and the per-likelihood model and residual vectors come to about
136 bytes per visibility, and the transformer may add its own — pynufft's
plan is 1440 B/visibility, and the JAX NUFFT's single-image gather buffer is
`n_vis × nspread² × 32 B` unless the visibility axis is chunked, which
`resolve_transformer` now does on the sparse path (autoarray's `chunk_size`).
On 5000 visibilities all of this is under a megabyte. On a 200-million
visibility MFS cube it is 27 GB before the fit starts, on a model of 324
pixels, and the memory report will say so: "it is the data, not the model".
The lever there is not `--mesh` or `--fov` but fewer visibilities — average
channels or time before export. `chunk_k` — how many
visibilities are accumulated at once — trades the two against each other and
is chosen automatically to keep the build inside a quarter of available
memory, so there is no knob to find.

The kernel is the one expensive invariant of a run, and it depends only on the
uv coverage, the noise and the geometry — never on the data values or the
source prior. So it is cached on disk (`pyuvimage-<key>.wtilde.npy`, beside
the output unless `--kernel-cache` says otherwise) and a re-fit of the same
field with different regularisation skips straight past it. This is CASA's
`cfcache` idea, doing the same job.

The noise is in the cache key, not just the uv coordinates, and that matters
in practice: `--image-centre` recentres the field by an exact phase ramp,
which leaves every uv coordinate untouched while pooling the real and
imaginary sigmas. A key built on uv alone would hand the recentred fit a
stale kernel, and it would look perfectly healthy.

**Where the ceiling moves to.** The sparse path takes the data out of the
memory bill and leaves the model in it: `F` is `n_mesh^2`, so the limit on a
sparse fit is `--mesh`, not the size of the measurement set. Below about a
64x64 mesh the curvature matrix is not even the largest allocation — the
padded FFT batch is. Above it, `--mesh` is the only lever that matters.

### What has and has not been verified

**Verified (31 Aug 2026).** On `mock.make_sparse_test_dataset()` — 8000
visibilities, 20×20 mesh, matern, coefficient 1e2 — the two paths agree to

```
max|dense − sparse| / peak = 3e-08
```

Reproduce it with `python scripts/compare_inversions.py --mock`. The
coefficient is chosen by the script to move the model ~57% from the
unregularised solve, so this is emphatically not two nulled models agreeing —
which is how an earlier claim of "identical to eight significant figures,
~85× faster" came about. That claim was withdrawn; this one replaces it.

**Still open: the pynufft path.** The mock is small enough that `auto` picks
`TransformerDFT`, whose adjoint needs no scaling. Every dataset large enough
to matter picks `TransformerPyNUFFT` instead, where the operator's dirty image
comes back a factor `4·N_y·N_x` low and `repair_sparse_dirty_image` corrects
it. That correction is exercised on Ruby and yields a healthy fit (`chi^2/N` =
1.022, structure ratio 1.00, residual 4.3σ), but has not been compared against
dense head-to-head. `scripts/compare_inversions.py <dataset> --fov ...` does
exactly that on real data.

**A scale trap, now guarded.** `apply_sparse_operator` builds the data vector
through `transformer.image_from(..., use_adjoint_scaling=True)`, while `W̃` is
accumulated straight from `1/σ²`. pynufft's adjoint carries its own internal
IFFT normalisation, so without that argument it comes back a factor
`4·N_y·N_x` low — and `D` and `F` end up on different scales. The symptom is
nasty precisely because it isn't an error: the reconstruction keeps the right
morphology at a tiny fraction of the right amplitude, the residual map retains
almost all of the source, and `χ²` stops depending on the coefficient at all,
so the hyperparameter search has nothing to bisect and runs to its ceiling.
pyuvimage now checks the transformer against `TransformerDFT` on a small
synthetic problem before every sparse fit and refuses to continue if they
disagree.

**It assumes σ_re = σ_im.** The `W̃` kernel is accumulated from the real
part's sigma alone, while the data vector weights the real and imaginary parts
separately — so where the two differ, `F` and `D` are built on different
weightings and the sparse and dense paths will not agree to better than about
that difference. `--image-centre` pools the sigmas in quadrature, so a
recentred fit satisfies the assumption exactly (and gets the better noise
estimate into the bargain); pyuvimage warns before a sparse fit when they
differ by more than 2%.

**Two things it will not do.**

* **It needs JAX.** The kernel build is pure NumPy, but the operator itself
  (`Khat`, and the FFT convolution that applies it) is `jax.numpy`. There is
  no fallback; `--inversion dense` needs nothing.
* ~~It refuses `--point-sources`.~~ **Point components work.** They used to
  be refused on cost: the bordered system's cross-terms between the mesh and
  the point columns were read off `operated_mapping_matrix`, the dense
  `n_vis × n_mesh` build the w-tilde path exists to avoid (21.6 GB on Ruby
  CO(7-6)). They never needed the matrix. Since `A = F M` — the real-space
  mapping matrix followed by the transform — the cross-terms are

      Aᵀ W P = Mᵀ Re(Fᴴ (w_re Re P + i w_im Im P))

  which is the *dirty image of the point column*, projected onto the mesh:
  one adjoint transform per point column, no matrix. Model visibilities are
  the mirror of it, `A s = F(M s)`. Both are exact — pinned against the dense
  matrix at 5e-16 in `tests/test_pointsource_sparse.py` — and correct for
  unequal σ_re and σ_im as well, unlike the kernel itself.

  The detector is the one place that needed more than this: it scores a trial
  position at every pixel of the image grid, and one transform per trial is
  the wrong price (1.3 s × 2304 positions = 50 minutes, measured at 10⁵
  visibilities). But a trial position on a *pixel centre* is a delta on the
  grid, so its whole lattice of cross-terms is `(W̃ M)ᵀ` — the kernel applied
  to the mesh's few hundred mapping columns rather than to the lattice's few
  thousand, in one batched call. Measured 2400× faster, agreeing with the
  exact route to 1.6e-14. It inherits the kernel's σ_re = σ_im assumption,
  which the sparse inversion already makes; and it is only the *detector* —
  accepted positions are refined and solved through the exact route, so no
  delivered number rests on it.

  Streaming no longer holds them back either (MFS): every term a point
  column needs is a value of the w-tilde kernel K(lag) or of the data's dirty
  image, and the streamed pass accumulates both on grids 8× finer than the
  image, from which they are read by spline to 2e-9 (see
  [point-sources.md](point-sources.md)). Cube mode with points runs in memory.
* ~~It is MFS only.~~ **Cube mode works.** Each channel's uv coordinates are
  the same baselines in metres scaled by its own frequency, so each channel
  needs its own kernel — but a channel's build streams only that channel's
  visibilities, so `n_chan` builds over `n_vis/n_chan` each come to one pass
  over the dataset: the same total work as the single MFS kernel. Memory is
  per-channel and identical to a single-channel fit, because it depends on the
  image and the mesh rather than on how many visibilities a channel holds. The
  kernel cache keys on uv and noise, so the channels separate on their own.


## Parameters from a file

Every `pyuvimage fit` flag above can come from a JSON file instead of the
command line:

```bash
pyuvimage fit --config params.json
```

[`fit-config-template.json`](fit-config-template.json) is a template carrying
every key at its default — copy it and delete the lines you do not want to
set. A minimal file is just:

```json
{
  "dataset": "mydata.npz",
  "fov": 3.0,
  "reg": "gibbs",
  "image-centre": [-2.3, 0.3],
  "point": [[0.70, 0.80]]
}
```

The rules, in full:

- **A key is the flag without its dashes.** `"fov"`, `"pixel-scale"`,
  `"no-pb"`. Underscores work too (`"pixel_scale"`), as does the
  destination a flag sets where the two differ — `"lambda"` and
  `"coefficient"` are the same parameter, as are `"scale"` and `"reg_scale"`.
  Setting one parameter twice under two names refuses rather than picking one.
- **A value is what the flag would take.** A string or a number for the ones
  that take a value, `true`/`false` for the switches. `"fov": 3` and
  `"fov": "3"` are the same thing.
- **The dataset can come from the file.** `"dataset"` is the positional
  argument, so `pyuvimage fit --config params.json` with nothing else is a
  complete command.
- **The command line wins.** `pyuvimage fit --config params.json --fov 12`
  runs the file's configuration at a different field of view, which is the
  point: keep one file per field and vary one thing at a time.
- **Positions are pairs.** `"image-centre": [-2.3, 0.3]` or
  `"image-centre": "-2.3,0.3"`, both in image axes (+x right, +y up). No
  shell-quoting trick is needed for a negative value here, unlike
  `--image-centre="-2.3,0.3"` on the command line. `"point"` takes a list of
  them — `[[0.7, 0.8], [-1.2, 0.4]]` — or a single `[x, y]`.
- **`null` means "not set".** The parameter keeps its default, exactly as if
  the key were absent.
- **`"streaming"` is the one tri-state**: `true`, `false` or `"auto"`, read
  literally. (`"no-streaming": true` also works, and means `false`.)
- **A key beginning with `_` is a comment** and is ignored, which is how the
  template annotates itself. JSON has no comment syntax of its own.
- **An unknown key refuses**, listing what is accepted — a typo in a
  parameter name never silently does nothing.

The run logs which parameters came from the file.

**Every run writes its inputs back out.** `input_parameters.json` in the
output directory holds every `fit` option the run was given -- from flags, a
file, or both, after the flags have won -- in exactly this form, with the
dataset made absolute. So

```bash
pyuvimage fit --config pyuvimage_out/input_parameters.json --lambda 1e5
```

repeats a run with one thing changed. It is written when the run *starts*, so
a run that crashes or is killed still records what it was asked to do. A
direct `pyuvimage.run(...)` call writes the same file holding that call's
keyword arguments instead (Python names, so a record rather than a
`--config` input). `fit_parameters.json` is the other half: what the run
*resolved* those inputs to (the mesh it chose, the criterion `auto` picked,
the coefficient it found) -- its keys are the internal names, not the flags.
