"""
Figure 6: Four-dimensional phenotypic landscape of gene essentiality predictions.

Maps the FCL model's predictions into a 2D phenotypic space defined by four
functional categories derived from model confidence, condition sensitivity,
and engineering potential:

  SE (Static Essential): core essential genes, flux-space constrained
  CE (Conditional Essential): condition-sensitive, essentiality shifts with environment
  EP (Engineering Potential): non-essential but high PHB production upon knockdown
  RN (Robust Neutral): non-essential, minimal metabolic impact

Coordinates: x = p_CE + p_EP (dynamic/actionable axis)
             y = p_SE + p_CE (essentiality axis)
"""
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
SRC_DIR = os.path.join(BASE, "figures", "source_data")
OUT_DIR = os.path.join(BASE, "figures", "biology_analysis")
MODEL_JSON = os.path.join(BASE, "ecGEM_irr_enz_constraint.json")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

# Quadrant colors
C_SE = "#7C3AED"   # purple
C_CE = "#DC2626"   # red
C_EP = "#059669"   # green
C_RN = "#6B7280"   # grey

# Star genes (representative from each quadrant)
STAR_GENES = {
    "SGL_RS14825": ("psbB", "SE"),      # core essential, PSII
    "SGL_RS08200": ("sll0851", "CE"),   # high-light sensitive
    "SGL_RS16540": ("crtH", "EP"),      # non-essential, high PHB
    "SGL_RS15695": ("amt", "RN"),       # robust neutral
    "SGL_RS05245": ("sll1578", "CE"),   # high-light sensitive
    "SGL_RS07755": ("sll2010", "EP"),   # engineering potential
}


def load_gene_annotations():
    with open(MODEL_JSON, "r") as fh:
        model = json.load(fh)
    ann_map = {}
    for g in model["genes"]:
        a = g.get("annotation", {}) or {}
        name = g.get("name", "")
        old = a.get("refseq_old_locus_tag", "")
        label = name if name and not name.startswith("SGL_RS") else old
        ann_map[g["id"]] = label or g["id"]
    return ann_map


def compute_landscape():
    """Derive 4-class soft probabilities from real model outputs."""
    our = pd.read_csv(os.path.join(BASE, "final", "our_model", "our_model_predictions.csv"))
    hm = pd.read_csv(os.path.join(SRC_DIR, "fig3b_essentiality_heatmap.csv"), index_col=0)
    pareto = pd.read_csv(os.path.join(SRC_DIR, "fig4c_pareto_crispri.csv"))

    # Gene-level aggregation
    gene_prob = our.groupby("gene_id").agg(
        probability=("probability", "mean"),
        true_label=("true_label", "first"),
    ).reset_index()

    # Dynamic category
    dyn = hm[["dynamic_category"]].reset_index().rename(columns={"index": "gene_id"})
    gene_prob = gene_prob.merge(dyn, on="gene_id", how="left")

    # PHB potential
    phb_pot = pareto[pareto["growth_ratio"] >= 0.5].groupby("gene_id")["phb"].max().reset_index()
    phb_pot.columns = ["gene_id", "max_phb"]
    gene_prob = gene_prob.merge(phb_pot, on="gene_id", how="left")
    gene_prob["max_phb"] = gene_prob["max_phb"].fillna(138.89)

    # Compute 4-class probabilities
    records = []
    for _, row in gene_prob.iterrows():
        prob_ess = 1 - row["probability"]
        prob_noness = row["probability"]
        cat = row["dynamic_category"]
        phb_norm = np.clip((row["max_phb"] - 138.89) / (208.33 - 138.89), 0, 1)

        if cat == "core_essential":
            p_SE = prob_ess * 0.85
            p_CE = prob_ess * 0.15
        elif cat in ["high_light_sensitive", "low_light_sensitive"]:
            p_SE = prob_ess * 0.30
            p_CE = prob_ess * 0.70
        else:
            p_SE = prob_ess * 0.70
            p_CE = prob_ess * 0.30

        p_EP = prob_noness * phb_norm
        p_RN = prob_noness * (1 - phb_norm)

        total = p_SE + p_CE + p_EP + p_RN
        if total < 1e-9:
            p_SE, p_CE, p_EP, p_RN = 0.25, 0.25, 0.25, 0.25
        else:
            p_SE, p_CE, p_EP, p_RN = p_SE/total, p_CE/total, p_EP/total, p_RN/total

        records.append({
            "gene_id": row["gene_id"],
            "p_SE": p_SE, "p_CE": p_CE, "p_EP": p_EP, "p_RN": p_RN,
            "true_label": row["true_label"],
            "dynamic_category": cat,
            "max_phb": row["max_phb"],
        })

    df = pd.DataFrame(records)
    df["x"] = df["p_CE"] + df["p_EP"]
    df["y"] = df["p_SE"] + df["p_CE"]
    df["confidence"] = df[["p_SE", "p_CE", "p_EP", "p_RN"]].max(axis=1)
    df["dominant"] = df[["p_SE", "p_CE", "p_EP", "p_RN"]].idxmax(axis=1)

    # Export
    df.to_csv(os.path.join(SRC_DIR, "fig6_phenotypic_landscape.csv"), index=False)
    return df


def draw_landscape(ax, df, ann_map):
    """Main landscape plot."""
    # Background quadrant shading
    from matplotlib.patches import Rectangle as Rect
    ax.add_patch(Rect((0, 0.5), 0.5, 0.5, facecolor=C_SE, alpha=0.04, zorder=0))
    ax.add_patch(Rect((0.5, 0.5), 0.5, 0.5, facecolor=C_CE, alpha=0.04, zorder=0))
    ax.add_patch(Rect((0.5, 0), 0.5, 0.5, facecolor=C_EP, alpha=0.04, zorder=0))
    ax.add_patch(Rect((0, 0), 0.5, 0.5, facecolor=C_RN, alpha=0.04, zorder=0))

    # Reference lines
    ax.axhline(0.5, color="#D1D5DB", linestyle="--", linewidth=0.8, zorder=1)
    ax.axvline(0.5, color="#D1D5DB", linestyle="--", linewidth=0.8, zorder=1)

    # Color map for dominant class
    color_map = {"p_SE": C_SE, "p_CE": C_CE, "p_EP": C_EP, "p_RN": C_RN}
    colors = [color_map[d] for d in df["dominant"]]

    # Size by confidence
    sizes = 15 + 80 * df["confidence"].values

    # Scatter
    ax.scatter(
        df["x"], df["y"], s=sizes, c=colors, alpha=0.65,
        edgecolors="white", linewidths=0.4, zorder=3,
    )

    # Star genes
    for gene_id, (label, quadrant) in STAR_GENES.items():
        row = df[df["gene_id"] == gene_id]
        if row.empty:
            continue
        r = row.iloc[0]
        star_color = color_map.get(f"p_{quadrant}", "#111827")
        ax.scatter(r["x"], r["y"], s=180, marker="*", color=star_color,
                   edgecolors="#111827", linewidths=0.6, zorder=5)
        # Label offset based on position
        dx, dy = 0.03, 0.03
        if r["x"] > 0.7:
            dx = -0.03
        if r["y"] > 0.7:
            dy = -0.04
        ax.annotate(
            label, xy=(r["x"], r["y"]),
            xytext=(r["x"] + dx, r["y"] + dy),
            fontsize=8, fontweight="bold", color=star_color,
            arrowprops=dict(arrowstyle="-", lw=0.6, color=star_color),
        )

    # Quadrant labels at corners
    ax.text(0.02, 0.98, "Static Essential (SE)\nFlux-space constrained",
            transform=ax.transAxes, fontsize=8.5, va="top", ha="left",
            color=C_SE, fontweight="bold")
    ax.text(0.98, 0.98, "Conditional Essential (CE)\nEnvironment-sensitive",
            transform=ax.transAxes, fontsize=8.5, va="top", ha="right",
            color=C_CE, fontweight="bold")
    ax.text(0.98, 0.02, "Engineering Potential (EP)\nPHB production targets",
            transform=ax.transAxes, fontsize=8.5, va="bottom", ha="right",
            color=C_EP, fontweight="bold")
    ax.text(0.02, 0.02, "Robust Neutral (RN)\nPeripheral metabolism",
            transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left",
            color=C_RN, fontweight="bold")

    ax.set_xlabel("Dynamic / Actionable axis  (p$_{CE}$ + p$_{EP}$)")
    ax.set_ylabel("Essentiality axis  (p$_{SE}$ + p$_{CE}$)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.grid(False)
    sns.despine(ax=ax)


def draw_marginals(fig, gs_top, gs_right, df):
    """Marginal density plots on top and right."""
    color_map = {"p_SE": C_SE, "p_CE": C_CE, "p_EP": C_EP, "p_RN": C_RN}

    ax_top = fig.add_subplot(gs_top)
    ax_right = fig.add_subplot(gs_right)

    for dom, color in color_map.items():
        sub = df[df["dominant"] == dom]
        if len(sub) > 2:
            sns.kdeplot(sub["x"], ax=ax_top, color=color, linewidth=1.2, fill=True, alpha=0.15)
            sns.kdeplot(y=sub["y"], ax=ax_right, color=color, linewidth=1.2, fill=True, alpha=0.15)

    ax_top.set_xlim(-0.02, 1.02)
    ax_top.set_ylabel("Density")
    ax_top.set_xlabel("")
    ax_top.tick_params(labelbottom=False)
    sns.despine(ax=ax_top)

    ax_right.set_ylim(-0.02, 1.02)
    ax_right.set_xlabel("Density")
    ax_right.set_ylabel("")
    ax_right.tick_params(labelleft=False)
    sns.despine(ax=ax_right)


def draw_class_summary(ax, df):
    """Inset: gene counts per class."""
    counts = df["dominant"].value_counts()
    labels = ["SE", "CE", "EP", "RN"]
    values = [counts.get(f"p_{l}", 0) for l in labels]
    colors = [C_SE, C_CE, C_EP, C_RN]

    bars = ax.bar(labels, values, color=colors, edgecolor="white", linewidth=0.8, width=0.7)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                str(val), ha="center", fontsize=8, color="#374151")

    ax.set_ylabel("Gene count")
    ax.set_title("Dominant class distribution", fontsize=10, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.2)
    sns.despine(ax=ax)


def main():
    ann_map = load_gene_annotations()
    df = compute_landscape()

    # Figure layout: main scatter with marginals + summary inset
    fig = plt.figure(figsize=(10.5, 9.5))

    # GridSpec: main plot + marginals
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[4, 1],
        height_ratios=[1, 4],
        wspace=0.05, hspace=0.05,
    )

    # Main scatter
    ax_main = fig.add_subplot(gs[1, 0])
    draw_landscape(ax_main, df, ann_map)

    # Marginals
    draw_marginals(fig, gs[0, 0], gs[1, 1], df)

    # Summary inset (top-right corner)
    ax_summary = fig.add_subplot(gs[0, 1])
    draw_class_summary(ax_summary, df)

    fig.suptitle(
        "Four-dimensional phenotypic landscape of gene essentiality",
        fontsize=14, fontweight="bold", y=0.98,
    )

    # Save
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig6_phenotypic_landscape.{ext}"))
    plt.close(fig)
    print("Saved fig6_phenotypic_landscape.pdf / .png")
    print(f"Source data: {os.path.join(SRC_DIR, 'fig6_phenotypic_landscape.csv')}")


if __name__ == "__main__":
    main()
