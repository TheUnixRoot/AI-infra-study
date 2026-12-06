"""Plot router expert concentration (40 layers) and routing mass retained by top-48 of 256 experts.
Input : artifacts/router_selection_48.json   Output: artifacts/qwen4_router_sparsity.png (repo root)"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
d = json.loads((ROOT / "artifacts" / "router_selection_48.json").read_text())
L = [d["layers"][str(i)] for i in range(40)]
E, K = d["experts_original"], d["target_experts"]
heat = np.zeros((40, E))
for i, r in enumerate(L):
    heat[i, r["kept_experts"]] = r["mass_per_kept_expert"]
ret = np.array([r["retained_mass_top48"] for r in L]) * 100
hit = np.array([r["retained_top8_hit_frac"] for r in L]) * 100
mx = np.array([max(r["mass_per_kept_expert"]) for r in L]) * 100
mn = np.array([min(r["mass_per_kept_expert"]) for r in L]) * 100
uniform = K / E * 100

fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1.5, 1.1, 1.1]})
im = ax[0].imshow(heat * 100, aspect="auto", cmap="viridis", interpolation="nearest")
ax[0].set(title="Kept experts per layer (colour = % routing mass of that expert)", xlabel="expert id (0..255)",
          ylabel="layer")
fig.colorbar(im, ax=ax[0], label="% routing mass")
ax[1].bar(range(40), ret, color="tab:blue", label="routing mass kept by top-48")
ax[1].axhline(uniform, color="tab:red", ls="--", label=f"uniform baseline 48/256 = {uniform:.2f}%")
ax[1].axhline(ret.mean(), color="k", ls=":", label=f"mean = {ret.mean():.1f}%")
ax[1].set(title="% routing mass retained by top-48 (of 256)", xlabel="layer", ylabel="%", ylim=(0, 40))
ax[1].legend(fontsize=8, loc="upper left")
ax[2].fill_between(range(40), mn, mx, alpha=0.3, color="tab:orange", label="per-expert mass range (kept)")
ax[2].plot(mx, color="tab:orange", label="max expert mass")
ax[2].axhline(100 / E, color="tab:red", ls="--", label=f"uniform 1/256 = {100 / E:.2f}%")
ax[2].set(title="Per-expert concentration", xlabel="layer", ylabel="% of layer routing mass")
ax[2].legend(fontsize=8)
fig.suptitle(f"Qwen4-35B-A3B router sparsity, {d['calib_tokens']:,} calibration tokens "
             f"(near-uniform routing: top-48 keeps only {ret.min():.1f}-{ret.max():.1f}%)")
fig.tight_layout()
out = ROOT / "artifacts" / "qwen4_router_sparsity.png"
fig.savefig(out, dpi=130)
print(f"wrote {out.relative_to(ROOT)} mean_ret={ret.mean():.2f} min={ret.min():.2f} max={ret.max():.2f} "
      f"hit8_mean={hit.mean():.2f} maxexp_mean={mx.mean():.3f} minexp_mean={mn.mean():.3f}")
