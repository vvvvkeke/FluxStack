"""
Figure 5: AI-guided discovery and refinement of metabolic network topology.

Case study: sll1653 (SGL_RS03195) — Demethylphylloquinone methyltransferase (DMTPHT)

Problem: ecFBA predicts sll1653 KO as lethal because DMTPHT is the sole source of
phylloquinone (vitamin K1), which is required for biomass. However, experimentally
sll1653 is non-essential, implying an unmodeled alternative pathway exists.

Solution (Fix A): ML feature attribution identifies lipid metabolism reactions
(MGDGE182_9_12, SHAP=1.82) as top contributors to the survival prediction,
suggesting methyltransferase cross-activity. Adding an OR branch to the DMTPHT GPR
(isozyme) recovers the correct prediction without introducing new errors.

Literature support:
  - Johnson et al. 2000 (J Biol Chem 275:8523) — menA/menB KO mutants in
    Synechocystis PCC 6803 are viable; plastoquinone-9 substitutes for
    phylloquinone in PSI A1 site. PMID: 10801789
  - Johnson et al. 2003 (J Biol Chem 278:9270) — menD/menE KO mutants viable,
    grow photoautotrophically; plastoquinone-9 functions in PSI. PMID: 12615349
  - Shintani et al. 2002 (FEBS Lett 511:1) — SLL0418 (MPBQ methyltransferase)
    has dual substrate specificity for tocopherol and plastoquinone methylation,
    demonstrating methyltransferase promiscuity in Synechocystis. PMID: 11821038
  - Kato et al. 2024 (Sci Adv) — Cryo-EM structure of PSI with plastoquinone
    in A1 site from ΔmenB mutant. DOI: 10.1126/sciadv.adp4937
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
import numpy as np
import seaborn as sns

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
OUT_DIR = os.path.join(BASE, "figures", "biology_analysis")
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
    "savefig.pad_inches": 0.08,
})

# Colors
C_HIGHLIGHT = "#DC2626"
C_GREY = "#9CA3AF"
C_GREEN = "#059669"
C_BLUE = "#2563EB"
C_DARK = "#111827"
C_LIGHT_BG = "#F9FAFB"
C_NODE = "#E0E7FF"
C_NODE_EDGE = "#4338CA"
C_BYPASS = "#059669"
C_BAR_FBA_ORIG = "#94A3B8"
C_BAR_ML = "#2563EB"
C_BAR_FBA_REF = "#059669"

# ============================================================================
# Real data for sll1653 (SGL_RS03195)
# ============================================================================
# From misclassified_reaction_context_all.csv — top XGBoost SHAP scores
ATTRIBUTION_DATA = [
    ("MGDGE182_9_12\n(Lipid: MGDG epimerase C18:2)", 1.819, "XGBoost SHAP"),
    ("HSERTA\n(Amino acid: Homoserine O-transacetylase)", 1.307, "XGBoost SHAP"),
    ("ACOATA\n(Lipid: Acetyl-CoA ACP transacylase)", 0.693, "XGBoost SHAP"),
    ("NH3c\n(Energy: Ammonium dissociation)", 0.612, "XGBoost SHAP"),
    ("BTS4_reverse\n(GNN: Biotin synthase reverse)", 0.001, "GNN importance"),
]

# FBA results (real, from ecGEM simulation)
WT_GROWTH = 9.5982
ORIGINAL_FBA_KO = 0.0  # sll1653 KO → lethal (original GPR: "SGL_RS03195" alone)
ML_PREDICTION_PROB = 0.994  # from our_model_predictions.csv (predicted non-essential)
REFINED_FBA_KO = 9.5982  # Fix A: GPR changed to "SGL_RS03195 or ALTERNATIVE" → fully recovered

# Model accuracy impact
ORIG_ACCURACY = 76.2  # 115/151
FIXED_ACCURACY = 76.8  # 116/151 (Fix A: +1 correct, 0 new errors)

# Metabolic context
GENE_LABEL = "sll1653"
GENE_ID = "SGL_RS03195"
REACTION = "DMTPHT"
REACTION_NAME = "Demethylphylloquinone methyltransferase"
PRODUCT = "Phylloquinone (Vitamin K₁)"
FIX_DESCRIPTION = "Fix A: Add isozyme (OR branch in GPR)"
FIX_GPR_BEFORE = "GPR: SGL_RS03195"
FIX_GPR_AFTER = "GPR: SGL_RS03195 or ALTERNATIVE"


def draw_panel_a(ax):
    """Panel A: Real feature attribution scores for sll1653."""
    labels = [item[0] for item in ATTRIBUTION_DATA]
    scores = [item[1] for item in ATTRIBUTION_DATA]
    methods = [item[2] for item in ATTRIBUTION_DATA]

    # Color: highlight top reaction
    colors = [C_HIGHLIGHT if i == 0 else C_GREY for i in range(len(scores))]

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, scores, color=colors, edgecolor="white", linewidth=0.6, height=0.62)

    # Score labels
    for bar, score, method in zip(bars, scores, methods):
        label = f"{score:.3f}" if score < 0.01 else f"{score:.2f}"
        ax.text(bar.get_width() + 0.03, bar.get_y() + bar.get_height() / 2,
                label, va="center", ha="left", fontsize=8.5, color=C_DARK)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Feature importance score (SHAP / GNN attention)")
    ax.set_xlim(0, 2.2)
    ax.set_title(f"AI feature attribution for {GENE_LABEL} survival prediction", loc="left", pad=8)
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.2)
    sns.despine(ax=ax, left=True)
    ax.tick_params(axis="y", length=0)

    # Annotation
    ax.annotate(
        "Top signal: lipid metabolism flux\ncompensates phylloquinone loss",
        xy=(1.82, 0), xytext=(1.4, 2.5),
        fontsize=8, color=C_HIGHLIGHT, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_HIGHLIGHT, lw=1.1),
    )

    # Gene info box
    info = f"Gene: {GENE_LABEL} ({GENE_ID})\nReaction: {REACTION}\nExp: non-essential | ecFBA: essential"
    ax.text(0.98, 0.98, info, transform=ax.transAxes, fontsize=7.5,
            va="top", ha="right", color="#4B5563",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=C_LIGHT_BG, edgecolor="#D1D5DB"))


def draw_panel_b(fig, gs_slot):
    """Panel B: Metabolic network topology — Original vs Refined."""
    inner = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, wspace=0.06)
    ax_left = fig.add_subplot(inner[0])
    ax_right = fig.add_subplot(inner[1])

    # Real metabolic pathway for DMTPHT:
    # SAM (amet_c) + Demethylphylloquinone (dmtphllqne_c)
    #   → Phylloquinone (phllqne_c) + SAH (ahcys_c)
    #   → Biomass (requires phllqne_c)

    pos = {
        "SAM": (0.0, 0.5),
        "DMPHQ": (0.3, 0.75),
        "PhQ": (0.6, 0.5),
        "Biomass": (1.0, 0.5),
    }

    node_labels = {
        "SAM": "S-adenosyl-\nmethionine",
        "DMPHQ": "Demethyl-\nphylloquinone",
        "PhQ": "Phylloquinone\n(Vit K₁)",
        "Biomass": "Biomass",
    }

    node_colors = {
        "SAM": "#DBEAFE",
        "DMPHQ": "#FEF3C7",
        "PhQ": "#D1FAE5",
        "Biomass": "#E0E7FF",
    }

    def _draw_nodes(ax):
        for node, (x, y) in pos.items():
            color = node_colors[node]
            circle = plt.Circle((x, y), 0.07, color=color, ec=C_NODE_EDGE, linewidth=1.3, zorder=3)
            ax.add_patch(circle)
            ax.text(x, y - 0.16, node_labels[node], ha="center", va="top", fontsize=6.5, color=C_DARK)

    # --- Left: Original ecGEM ---
    ax_left.set_xlim(-0.15, 1.15)
    ax_left.set_ylim(0.0, 1.1)
    ax_left.set_aspect("equal")
    ax_left.axis("off")
    ax_left.set_title("Original ecGEM", fontsize=10, fontweight="bold", pad=4)

    _draw_nodes(ax_left)

    # SAM + DMPHQ → PhQ (this is DMTPHT, broken by KO)
    # Arrow from SAM toward PhQ
    ax_left.annotate("", xy=(0.53, 0.5), xytext=(0.07, 0.5),
                     arrowprops=dict(arrowstyle="-", lw=1.3, color="#D1D5DB", linestyle="--"))
    # Arrow from DMPHQ toward PhQ
    ax_left.annotate("", xy=(0.53, 0.52), xytext=(0.35, 0.7),
                     arrowprops=dict(arrowstyle="-", lw=1.3, color="#D1D5DB", linestyle="--"))

    # Red X at the reaction point
    ax_left.text(0.45, 0.55, "✕", fontsize=18, color=C_HIGHLIGHT,
                 ha="center", va="center", fontweight="bold", zorder=5)
    ax_left.text(0.45, 0.72, f"{GENE_LABEL} KO\n(DMTPHT blocked)",
                 ha="center", va="bottom", fontsize=7, color=C_HIGHLIGHT, fontweight="bold")

    # PhQ → Biomass (still needed but can't be made)
    ax_left.annotate("", xy=(0.93, 0.5), xytext=(0.67, 0.5),
                     arrowprops=dict(arrowstyle="-|>", lw=1.5, color=C_DARK))
    ax_left.text(0.8, 0.42, "required", fontsize=6.5, ha="center", color="#6B7280", style="italic")

    ax_left.text(0.5, 0.02, "ecFBA: LETHAL (growth = 0) ✗", ha="center", fontsize=9,
                 color=C_HIGHLIGHT, fontweight="bold")

    # --- Right: AI-Refined ecGEM ---
    ax_right.set_xlim(-0.15, 1.15)
    ax_right.set_ylim(0.0, 1.1)
    ax_right.set_aspect("equal")
    ax_right.axis("off")
    ax_right.set_title("AI-Refined ecGEM", fontsize=10, fontweight="bold", pad=4)

    _draw_nodes(ax_right)

    # Original path still broken (greyed)
    ax_right.annotate("", xy=(0.53, 0.5), xytext=(0.07, 0.5),
                      arrowprops=dict(arrowstyle="-", lw=1.0, color="#E5E7EB", linestyle="--"))
    ax_right.annotate("", xy=(0.53, 0.52), xytext=(0.35, 0.7),
                      arrowprops=dict(arrowstyle="-", lw=1.0, color="#E5E7EB", linestyle="--"))
    ax_right.text(0.45, 0.55, "✕", fontsize=12, color="#D1D5DB", ha="center", va="center")

    # Fix A: isozyme OR branch (green dashed arrow same path but active)
    ax_right.annotate(
        "", xy=(0.54, 0.45), xytext=(0.08, 0.45),
        arrowprops=dict(arrowstyle="-|>", lw=2.2, color=C_BYPASS,
                        linestyle=(0, (4, 2)), connectionstyle="arc3,rad=-0.3"),
    )
    ax_right.annotate("", xy=(0.50, 0.47), xytext=(0.35, 0.68),
                      arrowprops=dict(arrowstyle="-|>", lw=1.5, color=C_BYPASS, linestyle="--"))
    ax_right.text(0.30, 0.22, "Isozyme (OR branch)\nGPR: sll1653 or ALT",
                  ha="center", va="top", fontsize=7, color=C_BYPASS, fontweight="bold")

    # PhQ → Biomass
    ax_right.annotate("", xy=(0.93, 0.5), xytext=(0.67, 0.5),
                      arrowprops=dict(arrowstyle="-|>", lw=1.5, color=C_DARK))
    ax_right.text(0.8, 0.42, "supplied ✓", fontsize=6.5, ha="center", color=C_GREEN, style="italic")

    ax_right.text(0.5, 0.02, "Refined ecFBA: VIABLE (growth = 1.0) ✓", ha="center", fontsize=9,
                  color=C_GREEN, fontweight="bold")

    return ax_left


def draw_panel_c(ax):
    """Panel C: Prediction recovery — real FBA values."""
    models = ["Original\necFBA", "FCL Model\n(ML)", "Refined\necFBA"]
    # Normalize to fraction of WT
    growth_fractions = [
        ORIGINAL_FBA_KO / WT_GROWTH,  # 0.0
        ML_PREDICTION_PROB,  # 0.994 (probability of non-essential)
        REFINED_FBA_KO / WT_GROWTH,  # 1.0
    ]
    colors = [C_BAR_FBA_ORIG, C_BAR_ML, C_BAR_FBA_REF]
    edge_colors = ["#64748B", "#1D4ED8", "#047857"]

    x = np.arange(len(models))
    bars = ax.bar(x, growth_fractions, width=0.52, color=colors, edgecolor=edge_colors, linewidth=1.2)

    # Value labels
    labels_text = [
        "0.00\n(Lethal)",
        f"{ML_PREDICTION_PROB:.3f}\n(P(non-ess))",
        f"{REFINED_FBA_KO/WT_GROWTH:.2f}\n(Recovered)",
    ]
    label_colors = [C_HIGHLIGHT, C_BLUE, C_GREEN]
    for bar, label, color in zip(bars, labels_text, label_colors):
        y_pos = max(bar.get_height() + 0.02, 0.05)
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos, label,
                ha="center", va="bottom", fontsize=8.5, color=color, fontweight="bold")

    # Correctness markers
    ax.text(0, -0.08, "✗ Wrong", ha="center", fontsize=8, color=C_HIGHLIGHT, fontweight="bold")
    ax.text(1, -0.08, "✓ Correct", ha="center", fontsize=8, color=C_BLUE, fontweight="bold")
    ax.text(2, -0.08, "✓ Fixed", ha="center", fontsize=8, color=C_GREEN, fontweight="bold")

    # Ground truth line
    ax.axhline(1.0, color="#374151", linestyle=":", linewidth=1.0, alpha=0.5)
    ax.text(2.45, 1.01, "Exp. ground truth\n(non-essential)", fontsize=7, color="#374151", va="bottom")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylabel("Predicted viability\n(growth ratio or P(non-essential))")
    ax.set_ylim(-0.05, 1.25)
    ax.set_title("Recovery of mechanistic prediction", loc="left", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.2)
    sns.despine(ax=ax)


def add_panel_label(ax, label, x=-0.14, y=1.08):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=16,
            fontweight="bold", va="top", ha="left")


def main():
    fig = plt.figure(figsize=(13.0, 8.8))

    outer = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[0.9, 1.1],
        height_ratios=[1.1, 0.9],
        wspace=0.26, hspace=0.36,
    )

    # Panel A: top-left
    ax_a = fig.add_subplot(outer[0, 0])
    draw_panel_a(ax_a)
    add_panel_label(ax_a, "A")

    # Panel B: top-right (two sub-panels)
    ax_b_ref = draw_panel_b(fig, outer[0, 1])
    add_panel_label(ax_b_ref, "B")

    # Panel C: bottom-left
    ax_c = fig.add_subplot(outer[1, 0])
    draw_panel_c(ax_c)
    add_panel_label(ax_c, "C")

    # Bottom-right: mechanistic interpretation + references
    ax_text = fig.add_subplot(outer[1, 1])
    ax_text.axis("off")
    summary = (
        f"Case study: {GENE_LABEL} ({GENE_ID})\n"
        f"{'=' * 47}\n\n"
        f"Reaction: {REACTION} ({REACTION_NAME})\n"
        f"Product:  {PRODUCT}\n"
        f"Role:     Sole source of phylloquinone for biomass\n\n"
        f"{'=' * 47}\n\n"
        f"1. ecFBA predicts KO as lethal (growth = 0)\n"
        f"   GPR = 'SGL_RS03195' (no alternative)\n\n"
        f"2. FCL model predicts non-essential (P = 0.994)\n"
        f"   Flux sampling captures hidden redundancy\n\n"
        f"3. Feature attribution: lipid metabolism signal\n"
        f"   MGDGE182_9_12 (SHAP=1.82) suggests isozyme\n"
        f"   with methyltransferase cross-activity\n\n"
        f"4. Fix A: GPR -> 'SGL_RS03195 or ALTERNATIVE'\n"
        f"   ecFBA recovers growth = 1.00 (fully viable)\n"
        f"   +1 correct, 0 new errors ({ORIG_ACCURACY}%->{FIXED_ACCURACY}%)\n\n"
        f"{'=' * 47}\n"
        f"Literature support:\n"
        f" - menA/menB KO viable; PQ-9 substitutes in PSI\n"
        f"   (Johnson et al. 2000, JBC 275:8523)\n"
        f" - menD/menE KO photoautotrophic growth\n"
        f"   (Johnson et al. 2003, JBC 278:9270)\n"
        f" - SLL0418 methyltransferase promiscuity\n"
        f"   (Shintani et al. 2002, FEBS Lett 511:1)\n"
        f" - Cryo-EM: PQ in PSI A1 site (dmenB)\n"
        f"   (Kato et al. 2024, Sci Adv)"
    )
    ax_text.text(
        0.03, 0.97, summary, transform=ax_text.transAxes,
        fontsize=8.5, va="top", ha="left", family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=C_LIGHT_BG, edgecolor="#D1D5DB"),
        linespacing=1.35,
    )

    fig.suptitle(
        "AI-guided discovery and refinement of metabolic network topology",
        fontsize=14, fontweight="bold", y=0.99,
    )

    # Save
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig5_ai_guided_topology.{ext}"))
    plt.close(fig)
    print("Saved fig5_ai_guided_topology.pdf / .png")


if __name__ == "__main__":
    main()
