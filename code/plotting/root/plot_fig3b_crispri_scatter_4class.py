"""
Figure 3B scatter: 4-panel scatter plot showing HL vs LL CRISPRi fitness
for each of the 4 predicted essentiality categories.

Each panel: X = LL fitness, Y = HL fitness, diagonal = no light dependence.
Points above diagonal = more essential at low light.
Points below diagonal = more essential at high light.
"""
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
SRC_DIR = os.path.join(BASE, "figures", "source_data")
OUT_DIR = os.path.join(BASE, "figures", "biology_analysis")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

COLORS = {
    "Constitutively essential": "#c0392b",
    "High-light essential": "#e67e22",
    "Condition-neutral": "#2980b9",
    "Low-light essential": "#27ae60",
}

CAT_ORDER = ["Constitutively essential", "High-light essential",
             "Condition-neutral", "Low-light essential"]


def main():
    df = pd.read_csv(os.path.join(SRC_DIR, "fig3b_essentiality_heatmap.csv"), index_col=0)
    df["fitness_hl"] = df["fitness_HC, HL"].astype(float)
    df["fitness_ll"] = df["fitness_HC, LL"].astype(float)

    fig, axes = plt.subplots(2, 2, figsize=(10, 10), sharex=True, sharey=True)

    for ax, cat in zip(axes.flat, CAT_ORDER):
        sub = df[df["dynamic_category"] == cat]
        color = COLORS[cat]

        ax.scatter(sub["fitness_ll"], sub["fitness_hl"],
                   s=30, color=color, alpha=0.6, edgecolors="white", linewidths=0.4)

        # Diagonal
        ax.plot([-8, 6], [-8, 6], color="#9CA3AF", linestyle="--", linewidth=1.0, zorder=1)

        # Reference lines
        ax.axhline(0, color="#E5E7EB", linewidth=0.6)
        ax.axvline(0, color="#E5E7EB", linewidth=0.6)
        ax.axhline(-1.5, color="#E5E7EB", linewidth=0.5, linestyle=":")
        ax.axvline(-1.5, color="#E5E7EB", linewidth=0.5, linestyle=":")

        # Stats
        n = len(sub)
        mean_diff = sub["hl_ll_diff"].mean()
        ax.set_title(f"{cat}\n(n={n}, mean HL-LL = {mean_diff:+.2f})",
                     fontsize=10, color=color, fontweight="bold")

        ax.set_xlim(-8, 6)
        ax.set_ylim(-8, 6)
        ax.set_aspect("equal")
        sns.despine(ax=ax)

    fig.text(0.5, 0.02, "CRISPRi fitness at Low Light (HC/LL)", ha="center", fontsize=12)
    fig.text(0.02, 0.5, "CRISPRi fitness at High Light (HC/HL)", va="center",
             rotation=90, fontsize=12)

    fig.suptitle("Light-dependent essentiality: HL vs LL fitness by category\n"
                 "(points above diagonal = more essential at LL; below = more essential at HL)",
                 fontsize=12, y=0.98)

    fig.tight_layout(rect=[0.04, 0.04, 1, 0.94])

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig3b_crispri_scatter_4class.{ext}"))
    plt.close(fig)
    print("Saved fig3b_crispri_scatter_4class.pdf / .png")


if __name__ == "__main__":
    main()
