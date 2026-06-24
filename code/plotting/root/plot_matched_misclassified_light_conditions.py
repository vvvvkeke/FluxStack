import os
import warnings
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
MATCH_PATH = os.path.join(BASE, "final", "explained", "misclassified_genes_light_paper_matches_only.csv")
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

COND_ORDER = [
    "fitness_HC, HL",
    "fitness_HC, IL",
    "fitness_HC, LL",
]

COND_LABELS = {
    "fitness_HC, HL": "HC/HL\n(~300 μmol/m²/s)",
    "fitness_HC, IL": "HC/IL\n(~100 μmol/m²/s)",
    "fitness_HC, LL": "HC/LL\n(~30 μmol/m²/s)",
}


def save_fig(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"))
    plt.close(fig)


def main():
    df = pd.read_csv(MATCH_PATH)
    long = df.melt(
        id_vars=["gene_id", "old_locus_tag", "gene_name", "likely_module", "reviewer_note"],
        value_vars=COND_ORDER,
        var_name="condition",
        value_name="fitness",
    )
    long["condition_label"] = long["condition"].map(COND_LABELS)
    long.to_csv(os.path.join(SRC_DIR, "bio10_matched_misclassified_light_conditions_long.csv"), index=False)

    heat = df.set_index("gene_id")[COND_ORDER].copy()
    heat.columns = [COND_LABELS[c] for c in COND_ORDER]

    # Use clean gene labels as row index
    gene_display = {
        "SGL_RS05240": "cpcC2 (sll1579)\nphycobilisome",
        "SGL_RS05250": "cpcB (sll1577)\nphycobilisome",
        "SGL_RS03975": "btpA (sll0634)\nphotosystem",
    }
    heat.index = [gene_display.get(g, g) for g in heat.index]
    heat.to_csv(os.path.join(SRC_DIR, "bio10_matched_misclassified_light_conditions_matrix.csv"))

    fig, ax = plt.subplots(figsize=(6, 3.2))
    sns.heatmap(
        -heat,  # negate so positive = essential (red)
        cmap="RdYlBu_r",
        center=1.5,
        vmin=-2, vmax=5,
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Gene essentiality (−fitness)\nHigh = essential"},
        ax=ax,
        annot=heat.round(1),  # show original fitness values
        fmt=".1f",
        annot_kws={"fontsize": 9},
    )
    ax.set_xlabel("Light condition (pure gradient, high CO₂)")
    ax.set_ylabel("")
    ax.set_title("Misclassified genes: condition-dependent essentiality\n(CRISPRi fitness, Miao et al. 2023)")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

    save_fig(fig, "bio10_matched_misclassified_light_conditions")
    print("Saved bio10_matched_misclassified_light_conditions")


if __name__ == "__main__":
    main()
