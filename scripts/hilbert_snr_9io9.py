"""HilbertSNR (autoarray 2026.12) against our Hilbert default on 9io9 at 135 GHz.

    python scripts/hilbert_snr_9io9.py          # run, save json
    python scripts/hilbert_snr_9io9.py --plot   # figure from the json

Arms, each at 841 (default, 1/4 of the nominal 58^2) and 1500 points:
  peak       our default: (adapt / peak)^1, floor 0.02
  snr        HilbertSNR weighting of the first pass's S/N map (background
             25%, soft S/N 70%, peak 5%, <= 8 points per image pixel)
  snr+prior  as snr, and the adaptive prior follows the soft S/N
             (`soft_snr_map_from`) instead of the first-pass model
plus the 58^2 rectangle as the reference. Same options otherwise: --fov 8,
adaptive prior, auto criterion, positivity.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

DATA = "testing_data/J0209_135GHz/9io9_135GHz_cont.npz"
OUT = Path("figures/hilbert_snr_9io9.json")
ARMS = [("rect", None), ("peak", 841), ("snr", 841), ("snr+prior", 841),
        ("peak", 1500), ("snr", 1500), ("snr+prior", 1500)]


def run_arm(name, n):
    from pyuvimage import adaptive_mesh, api, fitting

    adaptive_mesh.HILBERT_WEIGHTING = "peak" if name in ("peak", "rect") else "snr"
    fitting.ADAPT_BRIGHTNESS = "soft_snr" if name == "snr+prior" else "model"
    kw = dict(fov=8.0, write=False, uncertainty="none")
    if name != "rect":
        kw.update(mesh_type="hilbert", mesh_points=n)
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
               pixel_scale=res.geometry.pixel_scale)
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
        r = run_arm(name, n)
        print(name, n, f"{r['time']:.0f}s chi2/N {r['chi2n']:.4f} structure {r['structure']:.3f} "
              f"max {r['max_residual']:.1f} sigma", r["source_prior"], r["source_flux"], flush=True)
        rows.append(r)
        OUT.write_text(json.dumps(rows))


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        main()


def plot():
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).parent))
    import figure_style as fs

    fs.use_paper_style()
    rows = {(r["arm"], r["n"]): r for r in json.loads(OUT.read_text())}
    ref = rows[("rect", None)]
    rc = np.array(ref["reconvolved"])
    ps = ref["pixel_scale"]
    half = rc.shape[0] * ps / 2
    ext = [half, -half, -half, half]
    cols = [("peak", 841), ("snr", 841), ("peak", 1500), ("snr", 1500)]
    fig, axs = plt.subplots(2, 4, figsize=(fs.TWO_COLUMN, 0.52 * fs.TWO_COLUMN))
    for j, key in enumerate(cols):
        r = rows[key]
        p = np.array(r["points"])
        ax = axs[0, j]
        ax.imshow(rc / rc.max(), origin="upper", extent=ext, cmap="Greys", vmin=0, vmax=1)
        ax.plot(-p[:, 1], p[:, 0], ".", ms=0.8, color="#c0392b")  # x = -dRA
        lab = "ours: (b/peak)$^1$, floor 0.02" if key[0] == "peak" else "HilbertSNR"
        ax.set_title(f"{lab}\n{key[1]} points", fontsize=6.5)
        ax = axs[1, j]
        im = ax.imshow(np.array(r["residual"]), origin="upper", extent=ext, cmap="RdBu_r",
                       vmin=-4, vmax=4)
        ax.set_title(f"residual\nχ²/N {r['chi2n']:.4f}, max {r['max_residual']:.1f}σ",
                     fontsize=6)
        for a in axs[:, j]:
            a.set_xlim(3.6, -3.6)
            a.set_ylim(-3.6, 3.6)
            a.tick_params(labelsize=5.5)
    for a in axs[:, 0]:
        a.set_ylabel("Δδ [arcsec]", fontsize=6)
    for a in axs[1]:
        a.set_xlabel("Δα [arcsec]", fontsize=6)
    fig.colorbar(im, ax=axs[1].tolist(), shrink=0.8, label="σ")
    for q in fs.save(fig, "hilbert_snr_9io9"):
        print("wrote", q)


if "--plot" in sys.argv:
    plot()
