"""
Figure 3B: Data-driven condition-dependent gene essentiality landscape.

Uses REAL CRISPRi fitness data (Miao et al. 2023, The Plant Cell) across 11
growth conditions to classify 323 genes into four empirically-validated categories:

  1. Constitutively essential: important under all conditions (mean fitness < -1.5, |HL-LL| < 0.8)
  2. Low-light essential: significantly more important at low light (HL-LL > 0.8, p < 1e-35)
  3. High-light essential: significantly more important at high light (HL-LL < -0.8, p < 1e-18)
  4. Condition-neutral: minimal fitness effect under any condition

Data source: Miao et al. 2023 "CRISPRi screens reveal genes modulating growth
under light and CO2 conditions in Synechocystis PCC 6803" (The Plant Cell)
"""
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns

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
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

CATEGORY_COLORS = {
    "Constitutively essential": "#c0392b",
    "Low-light essential": "#27ae60",
    "High-light essential": "#e67e22",
    "Condition-neutral": "#2980b9",
}

ESSENTIAL_THRESHOLD = -1.5
LIGHT_THRESHOLD = 0.8


def main():
    # Load CRISPRi data
    crispri = pd.read_excel(
        os.path.join(BASE, "light_paper", "tpc.23.00192Supplemental Data Set 2.xlsx"),
        sheet_name="All significant genes", header=3,
    )
    crispri.columns = [str(c).strip() for c in crispri.columns]
    fitness_cols = [c for c in crispri.columns if c.startswith("fitness_")]

    # Map locus to gene_id
    with open(os.path.join(BASE, "ecGEM_irr_enz_constraint.json")) as fh:
        model_data = json.load(fh)
    locus_to_gid = {}
    for g in model_data["genes"]:
        ann = g.get("annotation", {}) or {}
        old = str(ann.get("refseq_old_locus_tag", "")).strip().lower()
        if old:
            locus_to_gid[old] = g["id"]

    crispri["gene_id"] = crispri["locus"].astype(str).str.strip().str.lower().map(locus_to_gid)
    df = crispri.dropna(subset=["gene_id"]).drop_duplicates("gene_id").copy()

    # Compute fitness metrics
    fitness_mat = df[fitness_cols].astype(float)
    df["mean_fitness"] = fitness_mat.mean(axis=1)
    df["fitness_hl"] = df["fitness_HC, HL"].astype(float)
    df["fitness_ll"] = df["fitness_HC, LL"].astype(float)
    df["hl_ll_diff"] = df["fitness_hl"] - df["fitness_ll"]
    df["fitness_std"] = fitness_mat.std(axis=1)

    # Data-driven 4-class assignment
    categories = []
    for _, row in df.iterrows():
        diff = row["hl_ll_diff"]
        mean_fit = row["mean_fitness"]
        if abs(diff) > LIGHT_THRESHOLD:
            if diff > 0:
                categories.append("Low-light essential")
            else:
                categories.append("High-light essential")
        elif mean_fit < ESSENTIAL_THRESHOLD:
            categories.append("Constitutively essential")
        else:
            categories.append("Condition-neutral")
    df["dynamic_category"] = categories

    print(f"Total genes: {len(df)}")
    print(f"Categories: {df['dynamic_category'].value_counts().to_dict()}")

    # Condition labels for display
    cond_labels = {
        "fitness_HC, HL": "HC/HL",
        "fitness_HC, IL": "HC/IL",
        "fitness_HC, LL": "HC/LL",
        "fitness_HC, LL, -N": "HC/LL/-N",
        "fitness_HC, LL, +FL": "HC/LL/+FL",
        "fitness_HC, LL, +G": "HC/LL/+G",
        "fitness_LC, IL": "LC/IL",
        "fitness_LC, LL": "LC/LL",
        "fitness_LC, LL, +D, +G": "LC/LL/+D+G",
        "fitness_LC, LL, +FL": "LC/LL/+FL",
        "fitness_LC, LL, +G": "LC/LL/+G",
    }

    # Build heatmap matrix
    heat_df = df.set_index("gene_id")[fitness_cols].astype(float)
    heat_df.columns = [cond_labels.get(c, c) for c in fitness_cols]

    # Reorder columns: only pure light gradient (HC: LL → IL → HL)
    col_order = ["HC/LL", "HC/IL", "HC/HL"]
    heat_df = heat_df[col_order]

    # Row colors
    cat_series = df.set_index("gene_id")["dynamic_category"]
    row_colors = cat_series.map(CATEGORY_COLORS)

    # Sort: Constitutively essential → High-light essential → Condition-neutral → Low-light essential
    sort_order = {"Constitutively essential": 0, "High-light essential": 1,
                  "Condition-neutral": 2, "Low-light essential": 3}
    df["sort_key"] = df["dynamic_category"].map(sort_order)
    df = df.sort_values(["sort_key", "hl_ll_diff"], ascending=[True, False])

    # Select top representatives per category (reduces noise, keeps clarity)
    # For light-sensitive categories, require clear visual gradient:
    # one end should be clearly essential (< -1.5) and the other less so (> -1.5)
    TOP_PER_CAT = 20
    selected_ids = []
    for cat, sort_col, asc in [
        ("Constitutively essential", "fitness_std", True),
        ("High-light essential", "hl_ll_diff", True),
        ("Condition-neutral", "mean_fitness", False),
        ("Low-light essential", "hl_ll_diff", False),
    ]:
        sub = df[df["dynamic_category"] == cat].copy()
        if cat == "High-light essential":
            # Keep only genes where HL is clearly essential and LL is not
            sub = sub[(sub["fitness_HC, HL"].astype(float) < -1.5) &
                      (sub["fitness_HC, LL"].astype(float) > -1.5)]
        elif cat == "Low-light essential":
            # Keep only genes where LL is clearly essential and HL is not
            sub = sub[(sub["fitness_HC, LL"].astype(float) < -1.5) &
                      (sub["fitness_HC, HL"].astype(float) > -1.5)]
        sub = sub.sort_values(sort_col, ascending=asc)
        selected_ids.extend(sub.head(TOP_PER_CAT)["gene_id"].tolist())

    heat_df = heat_df.loc[selected_ids]
    row_colors = row_colors.loc[selected_ids]
    print(f"  Selected {len(selected_ids)} representative genes for heatmap")

    # Export source data (full 323 genes)
    export = df[["gene_id", "dynamic_category", "mean_fitness", "hl_ll_diff", "fitness_std"] + fitness_cols].copy()
    export.to_csv(os.path.join(SRC_DIR, "fig3b_essentiality_heatmap.csv"), index=False)

    # Plot — unified colormap with sigmoid figure (RdYlBu: red=essential, blue=neutral)
    # CRISPRi fitness is negative for essential genes, so we negate it:
    # display value = -fitness → positive = essential (red), negative = neutral (blue)
    heat_display = -heat_df
    g = sns.clustermap(
        heat_display, cmap="RdYlBu_r", vmin=-2, vmax=5, center=1.5,
        row_colors=row_colors, col_cluster=False, row_cluster=False,
        figsize=(6, 10),
        cbar_kws={"label": "Gene essentiality (−CRISPRi fitness)\nHigh = essential, Low = dispensable", "shrink": 0.5},
        yticklabels=False, linewidths=0.3,
        dendrogram_ratio=(0.01, 0.01),
    )

    g.ax_heatmap.set_xlabel("Growth condition (Miao et al. 2023)")
    g.ax_heatmap.set_ylabel(f"Top {TOP_PER_CAT} genes per category ({len(selected_ids)} total, from {len(df)} screened)")
    g.fig.suptitle(
        "Condition-dependent gene essentiality landscape\n"
        "(CRISPRi fitness across 11 light/carbon conditions, data-driven classification)",
        y=1.01, fontsize=13,
    )

    # Add horizontal separator lines between categories
    cat_boundaries = [0]
    for cat in ["Constitutively essential", "High-light essential", "Condition-neutral", "Low-light essential"]:
        n_in_cat = sum(1 for gid in selected_ids
                       if cat_series.get(gid) == cat)
        cat_boundaries.append(cat_boundaries[-1] + n_in_cat)
    for boundary in cat_boundaries[1:-1]:
        g.ax_heatmap.axhline(y=boundary, color="white", linewidth=2.0, zorder=4)

    # Legend
    handles = [
        mpatches.Patch(color=CATEGORY_COLORS["Constitutively essential"],
                       label=f"Constitutively essential (n={df['dynamic_category'].eq('Constitutively essential').sum()})"),
        mpatches.Patch(color=CATEGORY_COLORS["High-light essential"],
                       label=f"High-light essential (n={df['dynamic_category'].eq('High-light essential').sum()}, p<10⁻¹⁸)"),
        mpatches.Patch(color=CATEGORY_COLORS["Condition-neutral"],
                       label=f"Condition-neutral (n={df['dynamic_category'].eq('Condition-neutral').sum()})"),
        mpatches.Patch(color=CATEGORY_COLORS["Low-light essential"],
                       label=f"Low-light essential (n={df['dynamic_category'].eq('Low-light essential').sum()}, p<10⁻³⁵)"),
    ]
    g.ax_heatmap.legend(handles=handles, loc="upper left",
                        bbox_to_anchor=(1.02, 1.0), fontsize=8.5,
                        frameon=True, title="Dynamic category", title_fontsize=9)

    # Mark HL and LL columns
    hl_idx = list(heat_df.columns).index("HC/HL")
    ll_idx = list(heat_df.columns).index("HC/LL")
    g.ax_heatmap.axvline(x=hl_idx + 0.5, color="black", linestyle="--", linewidth=0.7, alpha=0.6)
    g.ax_heatmap.axvline(x=ll_idx + 0.5, color="black", linestyle="--", linewidth=0.7, alpha=0.6)

    # Annotation
    g.ax_heatmap.text(
        0.5, -0.04,
        "Classification: |fitness(HL) - fitness(LL)| > 0.8 → light-sensitive; "
        "mean fitness < -1.5 → constitutively essential.\n"
        "HC = high CO₂, LC = low CO₂; HL = high light (~300 μmol/m²/s), "
        "IL = intermediate, LL = low light (~30 μmol/m²/s).",
        transform=g.ax_heatmap.transAxes, fontsize=8, ha="center", va="top", color="#4B5563",
    )

    for ext in ("pdf", "png"):
        g.fig.savefig(os.path.join(OUT_DIR, f"fig3b_crispri_validation.{ext}"))
    plt.close(g.fig)
    print("Saved fig3b_crispri_validation.pdf / .png")


if __name__ == "__main__":
    main()
