#!/usr/bin/env python3
"""Reproduce Figure 3 CRISPRi heatmap, light-aware kdFBA heatmap, and comparison Sankey."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "hybrid_crispri"
OUT = ROOT / "figures" / "reproduced"
OUT.mkdir(parents=True, exist_ok=True)
CLASS_ORDER = ["LIE", "LLE", "HLE", "LINE", "AMB"]
CLASS_COLORS = {"LIE":"#dad7ef", "LLE":"#c2e8b9", "HLE":"#9cc3ea", "LINE":"#d9e496", "AMB":"#b8bec8"}


def _draw_heatmap(ax, mat, title, xlabels, vmin=None, vmax=None, cmap="RdYlBu_r"):
    im = ax.imshow(mat, aspect="auto", interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xticks(np.linspace(0, mat.shape[1]-1, min(mat.shape[1], 6)).astype(int))
    ax.set_xticklabels([xlabels[i] for i in ax.get_xticks().astype(int)], rotation=45, ha="right", fontsize=7)
    ax.set_yticks([])
    return im


def _sankey(ax, flows):
    left_labels = CLASS_ORDER[:-1]
    right_labels = CLASS_ORDER[:-1]
    totals_l = flows.groupby("kdFBA_prediction").size().reindex(left_labels).fillna(0).astype(float)
    totals_r = flows.groupby("hybrid_crispri_class").size().reindex(right_labels).fillna(0).astype(float)
    total = float(len(flows))
    x0, x1 = 0.18, 0.82
    gap = 0.015
    height = 0.82
    def positions(totals):
        y=0.09; out={}
        for lab,val in totals.items():
            h=height*val/total if total else 0
            out[lab]=[y,h,0.0]
            y += h + gap
        return out
    lp, rp = positions(totals_l), positions(totals_r)
    for lab,(y,h,_) in lp.items():
        ax.add_patch(plt.Rectangle((x0-0.045,y),0.05,h,color=CLASS_COLORS[lab],ec="white"))
        ax.text(x0-0.055,y+h/2,f"{lab}\n{int(totals_l[lab])}",ha="right",va="center",fontsize=8)
    for lab,(y,h,_) in rp.items():
        ax.add_patch(plt.Rectangle((x1,y),0.05,h,color=CLASS_COLORS[lab],ec="white"))
        ax.text(x1+0.06,y+h/2,f"{lab}\n{int(totals_r[lab])}",ha="left",va="center",fontsize=8)
    counts=flows.groupby(["kdFBA_prediction","hybrid_crispri_class"]).size()
    for (l,r),n in counts.items():
        if l not in lp or r not in rp: continue
        h=height*n/total
        yl=lp[l][0]+lp[l][2]; yr=rp[r][0]+rp[r][2]
        lp[l][2]+=h; rp[r][2]+=h
        verts=[(x0+0.005,yl),(0.45,yl),(0.55,yr),(x1,yr),(x1,yr+h),(0.55,yr+h),(0.45,yl+h),(x0+0.005,yl+h),(x0+0.005,yl)]
        codes=[MplPath.MOVETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,MplPath.LINETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,MplPath.CLOSEPOLY]
        color = CLASS_COLORS[l] if l==r else "#C7CBD1"
        ax.add_patch(PathPatch(MplPath(verts,codes),facecolor=color,edgecolor="none",alpha=0.42 if l==r else 0.22))
    ax.text(x0-0.02,0.96,"light-aware kdFBA",ha="center",fontsize=9,fontweight="bold")
    ax.text(x1+0.02,0.96,"Hybrid CRISPRi",ha="center",fontsize=9,fontweight="bold")
    ax.set_title("Prediction-to-validation flow", loc="left", fontweight="bold")
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")


def main() -> None:
    crispri = pd.read_csv(DATA / "fig3b_crispri_validation_hybrid_with_amb_row_order.csv")
    crispri_mat = crispri[["plot_low_fitness", "plot_high_fitness"]].to_numpy(float)
    kdfba = pd.read_csv(DATA / "fig3b_light_aware_kdfba_heatmap.csv")
    flux_cols = [c for c in kdfba.columns if "mmol/gDW/h" in c]
    kdfba_mat = 1.0 - kdfba[flux_cols].astype(float).to_numpy()
    flows = pd.read_csv(DATA / "fig3b_prediction_vs_validation_hybrid.csv")

    fig = plt.figure(figsize=(11.5, 6.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.7, 1.4, 1.2], wspace=0.35)
    im0 = _draw_heatmap(fig.add_subplot(gs[0,0]), crispri_mat, "Hybrid CRISPRi fitness", ["LL", "HL"], vmin=-8, vmax=4.5, cmap="RdYlBu")
    im1 = _draw_heatmap(fig.add_subplot(gs[0,1]), kdfba_mat, "light-aware kdFBA essentiality", flux_cols, vmin=0, vmax=1, cmap="RdYlBu_r")
    _sankey(fig.add_subplot(gs[0,2]), flows)
    fig.colorbar(im0, ax=fig.axes[0], shrink=0.55, label="CRISPRi fitness")
    fig.colorbar(im1, ax=fig.axes[1], shrink=0.55, label="1 - relative growth")
    fig.tight_layout()
    fig.savefig(OUT / "figure3_crispri_kdfba_sankey.png", dpi=300)
    fig.savefig(OUT / "figure3_crispri_kdfba_sankey.pdf")
    plt.close(fig)
    print((OUT / "figure3_crispri_kdfba_sankey.png").relative_to(ROOT))


if __name__ == "__main__":
    main()
