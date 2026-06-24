import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
SRC_DIR = os.path.join(BASE, "figures", "source_data")
OUT_DIR = os.path.join(BASE, "figures", "biology_analysis")
os.makedirs(SRC_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})


def save_fig(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"))
    plt.close(fig)


def main():
    crispri = pd.read_csv(os.path.join(SRC_DIR, "synechocystis_crispri_light_fitness_distribution.csv"))
    heatmap = pd.read_csv(os.path.join(SRC_DIR, "fig3b_essentiality_heatmap.csv"), index_col=0)

    crispri["light"] = crispri["light"].astype(str)
    order = ["100", "300", "0/300"]
    palette = {"100": "#56B4E9", "300": "#D55E00", "0/300": "#009E73"}

    # Model-derived category counts from fig3b source table
    cat_order = ["core_essential", "core_nonessential", "high_light_sensitive", "low_light_sensitive"]
    cat_label_map = {
        "core_essential": "Core essential",
        "core_nonessential": "Core non-essential",
        "high_light_sensitive": "High-light sensitive",
        "low_light_sensitive": "Low-light sensitive",
    }
    cat_color_map = {
        "core_essential": "#c0392b",
        "core_nonessential": "#2980b9",
        "high_light_sensitive": "#e67e22",
        "low_light_sensitive": "#27ae60",
    }
    cat_counts = heatmap["dynamic_category"].value_counts().reindex(cat_order, fill_value=0).reset_index()
    cat_counts.columns = ["dynamic_category", "n_genes"]
    cat_counts["label"] = cat_counts["dynamic_category"].map(cat_label_map)

    # CRISPRi summary by light condition
    light_summary = crispri.groupby("light", as_index=False).agg(
        n=("fitness", "size"),
        fitness_mean=("fitness", "mean"),
        fitness_median=("fitness", "median"),
    )
    light_summary["light"] = pd.Categorical(light_summary["light"], categories=order, ordered=True)
    light_summary = light_summary.sort_values("light")

    export = crispri.copy()
    export.to_csv(os.path.join(SRC_DIR, "bio9_crispri_model_framework_comparison.csv"), index=False)
    cat_counts.to_csv(os.path.join(SRC_DIR, "bio9_model_dynamic_category_counts.csv"), index=False)
    light_summary.to_csv(os.path.join(SRC_DIR, "bio9_crispri_light_summary.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.4), gridspec_kw={"width_ratios": [1.35, 0.95]})
    ax1, ax2 = axes

    # Left panel: real CRISPRi fitness distributions
    sns.violinplot(
        data=crispri,
        x="light",
        y="fitness",
        order=order,
        palette=palette,
        inner=None,
        cut=0,
        linewidth=0.8,
        ax=ax1,
    )
    sns.boxplot(
        data=crispri,
        x="light",
        y="fitness",
        order=order,
        width=0.22,
        showcaps=True,
        showfliers=False,
        boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 0.9, "zorder": 3},
        whiskerprops={"color": "black", "linewidth": 0.9},
        capprops={"color": "black", "linewidth": 0.9},
        medianprops={"color": "black", "linewidth": 1.0},
        ax=ax1,
    )
    for idx, row in enumerate(light_summary.itertuples(index=False)):
        ax1.text(idx, 4.95, f"n={int(row.n)}", ha="center", va="top", fontsize=8)
        ax1.text(idx, row.fitness_median + 0.18, f"med={row.fitness_median:.2f}", ha="center", va="bottom", fontsize=8)
    ax1.axhline(0, color="#666666", linestyle="--", linewidth=1)
    ax1.set_xlabel("CRISPRi light condition")
    ax1.set_ylabel("CRISPRi fitness")
    ax1.set_title("Real CRISPRi fitness shifts across light conditions", loc="left")
    ax1.set_ylim(-7.6, 5.2)
    ax1.grid(axis="y", linestyle="--", alpha=0.18)
    sns.despine(ax=ax1)

    # Right panel: model-derived framework counts
    ax2.barh(cat_counts["label"], cat_counts["n_genes"], color=[cat_color_map[c] for c in cat_counts["dynamic_category"]], edgecolor="white")
    for y, row in enumerate(cat_counts.itertuples(index=False)):
        ax2.text(row.n_genes + 1.0, y, str(int(row.n_genes)), va="center", fontsize=8)
    ax2.set_xlabel("Number of genes")
    ax2.set_ylabel("Model-derived response class")
    ax2.set_title("Model-derived light-response framework", loc="left")
    ax2.grid(axis="x", linestyle="--", alpha=0.18)
    sns.despine(ax=ax2)

    fig.suptitle("Connecting real CRISPRi light-condition shifts with the model response framework", y=1.02, fontsize=13)
    fig.text(0.5, -0.02, "Left: experimental pooled CRISPRi fitness distributions at 100, 300, and 0/300. Right: counts of the four dynamic response classes used in the ecFBA + sigmoid light-response framework.", ha="center", va="top", fontsize=9)

    save_fig(fig, "bio9_crispri_vs_model_light_framework")
    print("Saved bio9_crispri_vs_model_light_framework")


if __name__ == "__main__":
    main()
