"""HilbertSNR (autoarray >= 2026.11.27) against the earlier brightness/peak
Hilbert weighting, on 9io9, REBELS-25 and NGC 4274 (Dec 2026).

    python scripts/hilbert_snr_real.py --data=9io9            # run, save json
    python scripts/hilbert_snr_real.py --data=9io9 --plot     # summary + figure

--data: 9io9 (135 GHz, peak S/N ~120), rebels25 ([CII] MFS, peak S/N 15),
ngc4274 (phase errors, Hannah's mask), ngc4274_nomask. Arms: rect (the
rectangle, for reference), peak (--hilbert-weighting peak: (b/peak)^1, floor
0.02) and snr (HilbertSNR, now the default). The 9io9 json also holds a
"snr+prior" arm (the adaptive prior following the soft S/N), since removed:
it made no difference.

Results (claude/autoarray-2026-12-hilbertsnr.md): the same fit quality and
fluxes everywhere except 9io9 at 1500 points (structure 1.08 against 1.00:
the soft S/N saturates, so the bright core gets fewer points); fewer points on
noise at low S/N (REBELS-25: 15-19% against 24-27%); neither keeps points off
NGC 4274's phase-error artefacts without a mask. NGC 4274 needs the kernel
cached on the Mac (the 384^2 build was killed in a 7 GB container).
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

UP = "/mnt/user-data/uploads/Work"
#: name: (dataset, run options, arms)
SETS = {
    "9io9": ("testing_data/J0209_135GHz/9io9_135GHz_cont.npz", dict(fov=8.0, kernel_cache="/home/claude/kernels_9io9"),
             [("rect", None), ("peak", 841), ("snr", 841), ("peak", 1500), ("snr", 1500)]),
    # low S/N: [CII] at z = 7.3, MFS over the whole band
    "rebels25": (f"{UP}/REBELS_25/Rebels25.concat.CII.npz", dict(fov=3.5, kernel_cache="/home/claude/kernels_rebels25"),
                 [("rect", None), ("peak", None), ("snr", None), ("peak", "half"),
                  ("snr", "half")]),
    # phase errors: Hannah's emission mask, 3000 points as in hilbert-power-test
    "ngc4274": (f"{UP}/NGC4274/NGC4274.split.npz",
                dict(fov=35.0, emission_mask=f"{UP}/NGC4274/mask.fits",
                     kernel_cache="/home/claude/kernels_ngc4274"),
                [("peak", 3000), ("snr", 3000)]),
    # the same without the mask: where the points go when nothing confines them
    "ngc4274_nomask": (f"{UP}/NGC4274/NGC4274.split.npz",
                       dict(fov=35.0, kernel_cache="/home/claude/kernels_ngc4274"),
                       [("peak", 3000), ("snr", 3000)]),
}
NAME = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--data=")), "9io9")
DATA, OPTS, ARMS = SETS[NAME]
OUT = Path(f"figures/hilbert_snr_{NAME}.json")


def run_arm(name, n):
    from pyuvimage import adaptive_mesh, api, fitting

    if name == "snr+prior":
        raise ValueError("the soft-S/N adaptive prior was removed after this test "
                         "(no difference on 9io9); its results stay in the json")
    kw = dict(write=False, uncertainty="none", **OPTS)
    if name != "rect":
        kw.update(mesh_type="hilbert", mesh_points=n, hilbert_weighting=name)
    t0 = time.perf_counter()
    res = api.run(DATA, **kw)
    dt = time.perf_counter() - t0
    p = res.products[0]
    q = res.parameters["fit_quality"]
    mesh = res.geometry.mesh
    resid = np.asarray(p.residual_sigma)
    chi2n = q["chi_squared"] / q["n_data"]
    out = dict(arm=name, n=n, time=dt, chi2n=chi2n,
               structure=float(np.sqrt(np.nanmean(resid ** 2)) / np.sqrt(chi2n)),
               max_residual=float(np.nanmax(np.abs(resid))),
               source_prior={k: v for k, v in res.parameters["source_prior"].items()
                             if isinstance(v, (int, float, str))},
               source_flux={k: v for k, v in res.parameters["source_flux"].items()
                            if isinstance(v, (int, float, str))},
               model=np.asarray(p.model_image).tolist(), residual=resid.tolist(),
               reconvolved=np.asarray(p.reconvolved).tolist(),
               pixel_scale=res.geometry.pixel_scale,
               mesh_shape=list(res.geometry.mesh_shape))
    if mesh is not None:
        out["points"] = np.asarray(mesh.points).tolist()
    return out


def main():
    logging.basicConfig(level=logging.WARNING)
    rows = json.loads(OUT.read_text()) if OUT.exists() else []
    done = {(r["arm"], r["n"]) for r in rows}
    for name, n in ARMS:
        if (name, n) in done:
            continue
        if n == "half":     # half the nominal rectangle (from the rect run)
            m = next(r["mesh_shape"] for r in rows if r["arm"] == "rect")
            n = m[0] * m[1] // 2
            if (name, n) in done:
                continue
        r = run_arm(name, n)
        print(name, n, f"{r['time']:.0f}s chi2/N {r['chi2n']:.4f} structure {r['structure']:.3f} "
              f"max {r['max_residual']:.1f} sigma", r["source_prior"], r["source_flux"], flush=True)
        rows.append(r)
        OUT.write_text(json.dumps(rows))


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        main()


def summary(rows):
    from scipy.spatial import cKDTree

    ref = next((r for r in rows if r["arm"] == "rect"), rows[0])
    rc = np.array(ref["reconvolved"])
    ps, ny, peak = ref["pixel_scale"], rc.shape[0], rc.max()
    print(f"{NAME}: reference {ref['arm']} {ref['n']}")
    print("arm        points  time | chi2/N  struct  max   | flux mJy  coefficient | "
          "points at >50% / 10-50 / 2-10 / <2% of peak | NN core | rms vs ref")
    for r in rows:
        f = r["source_flux"]["flux_jy"] * 1e3
        line = (f"{r['arm']:10s} {str(r['n']):6s} {r['time']:5.0f}s | {r['chi2n']:.4f} "
                f"{r['structure']:.3f} {r['max_residual']:4.1f}σ | {f:8.3f}  "
                f"{r['source_prior']['coefficient']:.2e}  |")
        if "points" in r:
            p = np.array(r["points"])
            row = np.rint((ny - 1) / 2 - p[:, 0] / ps).astype(int)
            col = np.rint(p[:, 1] / ps + (ny - 1) / 2).astype(int)
            ok = (row >= 0) & (row < ny) & (col >= 0) & (col < ny)
            v = np.zeros(len(p))
            v[ok] = rc[row[ok], col[ok]] / peak
            d = cKDTree(p).query(p, k=2)[0][:, 1]
            core = np.median(d[v > 0.5]) if (v > 0.5).any() else np.nan
            line += (f" {(v > .5).mean():.2f} {((v > .1) & (v <= .5)).mean():.2f} "
                     f"{((v > .02) & (v <= .1)).mean():.2f} {(v <= .02).mean():.2f} | "
                     f'{core:.3f}" | {np.sqrt(np.mean((np.array(r["reconvolved"]) - rc) ** 2)) / peak:.4f}')
        print(line)


def plot(zoom=None):
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).parent))
    import figure_style as fs

    fs.use_paper_style()
    rows = json.loads(OUT.read_text())
    summary(rows)
    cols = [r for r in rows if "points" in r]
    ref = next((r for r in rows if r["arm"] == "rect"), cols[0])
    rc = np.array(ref["reconvolved"])
    ps = ref["pixel_scale"]
    half = rc.shape[0] * ps / 2
    ext = [half, -half, -half, half]
    z = zoom or half
    k = len(cols)
    w = fs.TWO_COLUMN * max(k, 2) / 4
    fig, axs = plt.subplots(3, k, figsize=(w + 0.6, 3 * w / k * 1.12), squeeze=False,
                            gridspec_kw=dict(hspace=0.45))
    for j, r in enumerate(cols):
        p = np.array(r["points"])
        lab = "ours: (b/peak)$^1$, floor 0.02" if r["arm"] == "peak" else "HilbertSNR"
        if r["arm"] == "snr+prior":
            lab = "HilbertSNR + soft-S/N prior"
        ax = axs[0, j]
        ax.imshow(rc / rc.max(), origin="upper", extent=ext, cmap="Greys", vmin=0, vmax=1)
        ax.plot(-p[:, 1], p[:, 0], ".", ms=0.6, color="#c0392b")   # x = -dRA
        ax.set_title(f"{lab}\n{len(p)} points", fontsize=6.5)
        m = np.array(r["reconvolved"])
        axs[1, j].imshow(m / rc.max(), origin="upper", extent=ext, cmap="inferno", vmin=-0.05, vmax=1)
        axs[1, j].set_title("restored image", fontsize=6)
        im = axs[2, j].imshow(np.array(r["residual"]), origin="upper", extent=ext, cmap="RdBu_r",
                              vmin=-4, vmax=4)
        axs[2, j].set_title(f"residual\nstructure {r['structure']:.3f}, max {r['max_residual']:.1f}σ",
                            fontsize=6)
        for a in axs[:, j]:
            a.set_xlim(z, -z)
            a.set_ylim(-z, z)
            a.tick_params(labelsize=5.5)
    fig.colorbar(im, ax=axs[2].tolist(), shrink=0.8, label="σ")
    for q in fs.save(fig, f"hilbert_snr_{NAME}"):
        print("wrote", q)


if "--plot" in sys.argv:
    plot()
