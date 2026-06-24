#!/usr/bin/env python3
"""Reproduce Figure 6 light/dark dFBA changes from packaged CSVs."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "figure6_diel_dfba"
OUT = ROOT / "figures" / "reproduced"
OUT.mkdir(parents=True, exist_ok=True)
CLASS_ORDER=["LIE","HLE","LLE","LINE"]
COLORS={"LIE":"#C62828","HLE":"#EF8A0C","LLE":"#1565C0","LINE":"#4D7C2F"}


def add_shading(ax, tmax):
    t=0
    while t<tmax:
        ax.axvspan(t, min(t+12,tmax), color="#FFF2C6", alpha=0.55, lw=0)
        ax.axvspan(t+12, min(t+24,tmax), color="#DCE5EF", alpha=0.58, lw=0)
        t+=24


def main() -> None:
    endpoints=pd.read_csv(DATA/"high_low_dfba_endpoint_ratios.csv")
    gains=pd.read_csv(DATA/"high_low_dfba_day_night_gains.csv")
    curves=pd.read_csv(DATA/"four_class_dfba_timecourse.csv")
    factors=pd.read_csv(DATA/"four_class_dfba_gene_factors.csv")
    fig,axes=plt.subplots(2,2,figsize=(10.8,7.8),gridspec_kw={"height_ratios":[1,1.25]})
    ax=axes[0,0]
    x=np.arange(len(CLASS_ORDER)); w=0.34
    for cond,off,col in [("High-light diel",-w/2,"#F3B43F"),("Low-light diel",w/2,"#4E79A7")]:
        vals=[endpoints[(endpoints.condition==cond)&(endpoints.curve_label==c)]["endpoint_ko_wt_ratio"].iloc[0] for c in CLASS_ORDER]
        ax.bar(x+off, vals, w, label=cond, color=col, edgecolor="#555555", linewidth=0.5)
    ax.set_xticks(x, CLASS_ORDER); ax.set_ylim(0,1.08); ax.set_ylabel("KO / WT endpoint biomass"); ax.set_title("A  Condition-specific growth impact",loc="left",fontweight="bold"); ax.legend(frameon=False,fontsize=8)
    ax=axes[0,1]
    rows=[]; labels=[]
    for cond in ["High-light diel","Low-light diel"]:
        for c in CLASS_ORDER:
            r=gains[(gains.condition==cond)&(gains.curve_label==c)].iloc[0]
            rows.append([r["Day"],r["Night"]]); labels.append(f"{c} | {'HL' if cond.startswith('High') else 'LL'}")
    rows=np.array(rows); y=np.arange(len(rows))
    ax.barh(y,rows[:,0],color="#F3B43F",label="Day")
    ax.barh(y,rows[:,1],left=rows[:,0],color="#4E79A7",label="Night")
    ax.set_yticks(y,labels,fontsize=7); ax.invert_yaxis(); ax.set_title("B  Day/night gain",loc="left",fontweight="bold"); ax.legend(frameon=False,fontsize=8)
    ax=axes[1,0]
    add_shading(ax, curves.time.max())
    for label,sub in curves.groupby("curve_label"):
        if label=="WT": ax.plot(sub.time, sub.biomass, color="#555555", lw=2, ls="--", label="WT")
        elif label in COLORS: ax.plot(sub.time, sub.biomass, color=COLORS[label], lw=2.2, label=label)
    ax.set_xlabel("Time (h)"); ax.set_ylabel("Biomass"); ax.set_title("C  Diel dFBA trajectories",loc="left",fontweight="bold"); ax.legend(frameon=False,fontsize=8)
    ax=axes[1,1]
    ax.axis("off")
    txt=["Representative genes"]+[f"{r['class']}: {r['gene_label']} ({r['gene_id']})" for _,r in factors.iterrows()]
    ax.text(0,1,"\n".join(txt),va="top",fontsize=9)
    for ax in axes.flat:
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT/"figure6_light_dark_dfba.png",dpi=300)
    fig.savefig(OUT/"figure6_light_dark_dfba.pdf")
    plt.close(fig)
    print((OUT/"figure6_light_dark_dfba.png").relative_to(ROOT))


if __name__ == "__main__":
    main()
