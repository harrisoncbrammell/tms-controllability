"""Report figures."""
import gzip
import os
import struct
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import load

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TMS_DATA", ROOT / "data"))
RUN = Path(sys.argv[1])
OUT = RUN / "figures"
OUT.mkdir(exist_ok=True)
TARGETS = {162: "162 (L parietal, TMS target)", 366: "366 (R parietal, comparison)"}
HC, SZ, GREY, INK, RED = "#1f5fbf", "#d4380d", "#9aa3ad", "#101418", "#b8001f"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "savefig.dpi": 160, "savefig.bbox": "tight"})

ac, cols = load(RUN)
pre = ac[ac.timepoint == "pre"].set_index("subject")[cols]
post = ac[ac.timepoint == "post"].set_index("subject")[cols].loc[pre.index]
group = pd.read_csv(DATA / "demographics.csv", dtype={"subject": str}).set_index("subject").group[pre.index]
color = group.map({"HC": HC, "SZ": SZ})


def read_nifti(path):
    raw = gzip.open(path).read()
    offset = int(struct.unpack("<f", raw[108:112])[0])
    dim = struct.unpack("<8h", raw[40:56])
    dtype = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 512: np.uint16}[struct.unpack("<h", raw[70:72])[0]]
    n = dim[1] * dim[2] * dim[3]
    return np.frombuffer(raw[offset:offset + n * np.dtype(dtype).itemsize], dtype).astype(int).reshape(dim[3], dim[2], dim[1])


atlas = read_nifti(ROOT / "atlas" / "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz")
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
for ax, (k, name), col in zip(axes, TARGETS.items(), (RED, GREY)):
    x = int(np.round(np.nonzero(atlas == k)[2].mean()))
    sl = atlas[:, :, x][::-1]
    ax.imshow(sl > 0, cmap="Greys", vmin=0, vmax=3.5)
    ax.imshow(np.ma.masked_where(sl != k, sl), cmap=matplotlib.colors.ListedColormap([col]))
    ax.set_title(f"parcel {name}", fontsize=10)
    ax.text(2, 4, f"MNI x = {90 - 2 * x}", fontsize=8, color="#555", va="top")
    ax.text(2, 88, "anterior →", fontsize=8, color="#555")
    ax.axis("off")
fig.suptitle("Target parcel 162 and comparison parcel 366", fontweight="bold")
fig.savefig(OUT / "fig1_target.png")

fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.2), sharey=True)
for ax, (k, name) in zip(axes, TARGETS.items()):
    c = f"parcel_{k:03d}"
    for s in pre.index:
        ax.plot([0, 1], [pre.loc[s, c], post.loc[s, c]], color=color[s], lw=1, alpha=.55, marker="o", ms=3)
    for g, gc, dx in (("HC", HC, -.06), ("SZ", SZ, .06)):
        idx = group.index[group == g]
        ax.plot([dx, 1 + dx], [pre.loc[idx, c].mean(), post.loc[idx, c].mean()], color=gc, lw=3.5,
                marker="o", ms=7, label=f"{g} mean (n = {len(idx)})")
    up = int((post[c] > pre[c]).sum())
    ax.set_xticks([0, 1], ["pre", "post"])
    ax.set_xlim(-.3, 1.3)
    ax.set_title(f"parcel {name}\n{up} up, {len(pre) - up} down", fontsize=10)
axes[0].set_ylabel("average controllability")
axes[0].legend(frameon=False, fontsize=9)
fig.savefig(OUT / "fig2_prepost.png")

pn = pd.read_csv(RUN / "paired_network.csv", index_col="unit")
ln = pd.read_csv(RUN / "lme_network.csv", index_col="unit")
order = pn.sort_values("mean_change").index
y = np.arange(len(order))
panels = [(pn.change_ci_low, pn.mean_change, pn.change_ci_high, pn.p, "pre → post change (all 29)"),
          (ln["group_ci_low"], ln["group_coef"], ln["group_ci_high"], ln["group_p"], "SZ − HC (both sessions)"),
          (ln["time:group_ci_low"], ln["time:group_coef"], ln["time:group_ci_high"], ln["time:group_p"],
           "change in SZ − change in HC")]
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
for ax, (lo, mid, hi, p, title) in zip(axes, panels):
    cc = [RED if p[n] < .05 else INK for n in order]
    ax.hlines(y, lo[order], hi[order], color=cc, lw=2)
    ax.scatter(mid[order], y, color=cc, s=30, zorder=3)
    for yi, n in zip(y, order):
        ax.text(hi[n], yi, f"  p={p[n]:.2f}", va="center", fontsize=8, color=cc[yi])
    ax.axvline(0, color=GREY, lw=1)
    ax.set_title(title, fontsize=11)
axes[0].set_yticks(y, order)
axes[1].set_xlabel("estimate (95% CI), average controllability units")
fig.suptitle("7 Schaefer networks (red = p < .05 uncorrected; models adjust for FD, age, sex)", fontweight="bold", y=1.03)
fig.savefig(OUT / "fig3_networks.png")

r_all = pd.read_csv(RUN / "paired_parcel.csv", index_col="unit").retest_r
fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
for ax, k in zip(axes[:2], TARGETS):
    c = f"parcel_{k:03d}"
    ax.scatter(pre[c], post[c], c=color, s=26)
    lo, hi = min(pre[c].min(), post[c].min()) - .03, max(pre[c].max(), post[c].max()) + .03
    ax.plot([lo, hi], [lo, hi], color=GREY, ls="--", lw=1)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="pre", ylabel="post", title=f"parcel {k}: r = {r_all[c]:.2f}")
axes[2].hist(r_all, bins=30, color=GREY)
for k, cc in zip(TARGETS, (RED, INK)):
    axes[2].axvline(r_all[f"parcel_{k:03d}"], color=cc, lw=2, label=f"parcel {k}")
axes[2].axvline(r_all.median(), color=GREY, ls="--", lw=1)
axes[2].set(xlabel="pre vs post correlation across people", ylabel="parcels",
            title=f"all {len(cols)} parcels: median r = {r_all.median():.2f}")
axes[2].legend(frameon=False, fontsize=9)
fig.suptitle("Session-to-session stability (blue = HC, orange = SZ)", fontweight="bold", y=1.02)
fig.savefig(OUT / "fig4_stability.png")
