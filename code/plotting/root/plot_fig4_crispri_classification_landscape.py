"""
Figure 4: all-gene CRISPRi classification landscape.

Panel A shows the two variables used to define the four CRISPRi classes:
mean fitness and the high-light minus low-light fitness shift. Panel B shows the
full HL-LL distribution by class. All 323 CRISPRi genes are shown.
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
SRC_DIR = os.path.join(BASE, "figures", "source_data")
OUT_DIR = os.path.join(BASE, "figures", "biology_analysis")
os.makedirs(SRC_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

DATA_CSV = os.path.join(SRC_DIR, "fig3b_essentiality_heatmap.csv")
SOURCE_CSV = os.path.join(SRC_DIR, "fig4_crispri_classification_landscape_source.csv")
SUMMARY_CSV = os.path.join(SRC_DIR, "fig4_crispri_classification_landscape_summary.csv")
OUT_BASE = os.path.join(OUT_DIR, "fig3b_crispri_validation")

MEAN_FITNESS_THRESHOLD = -1.5
LIGHT_SHIFT_THRESHOLD = 0.8

CAT_ORDER = [
    "Constitutively essential",
    "High-light essential",
    "Low-light essential",
    "Condition-neutral",
]
CAT_SHORT = {
    "Constitutively essential": "LIE",
    "High-light essential": "HLE",
    "Low-light essential": "LLE",
    "Condition-neutral": "LINE",
}
CAT_COLORS = {
    "Constitutively essential": "#c0392b",
    "High-light essential": "#e67e22",
    "Low-light essential": "#27ae60",
    "Condition-neutral": "#2980b9",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.3,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})


def load_data():
    df = pd.read_csv(DATA_CSV)
    required = [
        "gene_id", "dynamic_category", "mean_fitness", "hl_ll_diff",
        "fitness_HC, LL", "fitness_HC, IL", "fitness_HC, HL",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {DATA_CSV}: {missing}")

    df = df.copy()
    for col in required[2:]:
        df[col] = df[col].astype(float)
    df["category_short"] = df["dynamic_category"].map(CAT_SHORT)
    df["plot_x_mean_fitness"] = df["mean_fitness"]
    df["plot_y_hl_minus_ll"] = df["hl_ll_diff"]
    return df


def export_source(df):
    source_cols = [
        "gene_id", "dynamic_category", "category_short",
        "mean_fitness", "hl_ll_diff", "fitness_std",
        "fitness_HC, LL", "fitness_HC, IL", "fitness_HC, HL",
        "plot_x_mean_fitness", "plot_y_hl_minus_ll",
    ]
    df[source_cols].to_csv(SOURCE_CSV, index=False)

    summary = []
    for cat in CAT_ORDER:
        sub = df[df["dynamic_category"] == cat]
        summary.append({
            "dynamic_category": cat,
            "category_short": CAT_SHORT[cat],
            "n_genes": int(len(sub)),
            "mean_fitness_mean": float(sub["mean_fitness"].mean()),
            "mean_fitness_median": float(sub["mean_fitness"].median()),
            "hl_ll_diff_mean": float(sub["hl_ll_diff"].mean()),
            "hl_ll_diff_median": float(sub["hl_ll_diff"].median()),
            "hl_ll_diff_std": float(sub["hl_ll_diff"].std()),
        })
    pd.DataFrame(summary).to_csv(SUMMARY_CSV, index=False)


def panel_label(ax, label):
    ax.text(
        -0.12, 1.04, label, transform=ax.transAxes,
        ha="left", va="bottom", fontsize=10, fontweight="bold", color="#111827",
    )


def main():
    df = load_data()
    export_source(df)

    counts = {cat: int((df["dynamic_category"] == cat).sum()) for cat in CAT_ORDER}
    fig = plt.figure(figsize=(7.2, 3.65))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 0.95], wspace=0.36)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Panel A: classification landscape.
    draw_order = ["Condition-neutral", "Constitutively essential", "Low-light essential", "High-light essential"]
    for cat in draw_order:
        sub = df[df["dynamic_category"] == cat]
        ax.scatter(
            sub["mean_fitness"], sub["hl_ll_diff"],
            s=24, color=CAT_COLORS[cat], alpha=0.78,
            edgecolors="white", linewidths=0.35, label=cat,
            zorder=3,
        )

    ax.axvline(MEAN_FITNESS_THRESHOLD, color="#4B5563", linestyle="--", linewidth=0.9, zorder=1)
    ax.axhline(0, color="#6B7280", linestyle="-", linewidth=0.65, zorder=1)
    ax.axhline(LIGHT_SHIFT_THRESHOLD, color="#4B5563", linestyle="--", linewidth=0.9, zorder=1)
    ax.axhline(-LIGHT_SHIFT_THRESHOLD, color="#4B5563", linestyle="--", linewidth=0.9, zorder=1)

    ax.text(MEAN_FITNESS_THRESHOLD - 0.05, 5.55, "mean = -1.5", ha="right", va="top", fontsize=6.8, color="#4B5563")
    ax.text(1.72, LIGHT_SHIFT_THRESHOLD + 0.06, "+0.8", ha="right", va="bottom", fontsize=6.8, color="#4B5563")
    ax.text(1.72, -LIGHT_SHIFT_THRESHOLD - 0.06, "-0.8", ha="right", va="top", fontsize=6.8, color="#4B5563")
    ax.text(-6.95, 5.45, "LL fitness lower", ha="left", va="top", fontsize=7.2, color=CAT_COLORS["Low-light essential"])
    ax.text(-6.95, -3.95, "HL fitness lower", ha="left", va="bottom", fontsize=7.2, color=CAT_COLORS["High-light essential"])

    ax.set_xlim(-7.25, 2.05)
    ax.set_ylim(-4.35, 6.05)
    ax.set_xlabel("Mean CRISPRi fitness (higher = better)")
    ax.set_ylabel("Fitness shift (HL - LL)")
    ax.set_title("CRISPRi classification landscape", loc="left", pad=5)
    ax.grid(True, color="#E5E7EB", linestyle="--", linewidth=0.45, alpha=0.9, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CAT_COLORS[cat],
               markeredgecolor="white", markeredgewidth=0.4, markersize=6.0,
               label=f"{CAT_SHORT[cat]} (n={counts[cat]})")
        for cat in CAT_ORDER
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, framealpha=0.95,
              borderpad=0.45, handletextpad=0.4)
    panel_label(ax, "A")

    # Panel B: all-gene distribution of the light fitness shift.
    values = [df[df["dynamic_category"] == cat]["hl_ll_diff"].dropna().values for cat in CAT_ORDER]
    positions = np.arange(len(CAT_ORDER))
    parts = ax2.violinplot(values, positions=positions, widths=0.78,
                           showmeans=False, showmedians=True, showextrema=False)
    for body, cat in zip(parts["bodies"], CAT_ORDER):
        body.set_facecolor(CAT_COLORS[cat])
        body.set_edgecolor("none")
        body.set_alpha(0.28)
    parts["cmedians"].set_color("#111827")
    parts["cmedians"].set_linewidth(1.2)

    rng = np.random.default_rng(42)
    for x, cat in zip(positions, CAT_ORDER):
        sub = df[df["dynamic_category"] == cat]["hl_ll_diff"].dropna().values
        jitter = rng.uniform(-0.22, 0.22, len(sub))
        ax2.scatter(
            np.full(len(sub), x) + jitter, sub,
            s=10, color=CAT_COLORS[cat], alpha=0.55,
            edgecolors="white", linewidths=0.25, zorder=3,
        )
        median = np.median(sub)
        ax2.plot([x - 0.29, x + 0.29], [median, median], color="#111827", linewidth=1.0, zorder=4)

    ax2.axhline(0, color="#6B7280", linestyle="-", linewidth=0.7, zorder=1)
    ax2.axhline(LIGHT_SHIFT_THRESHOLD, color="#4B5563", linestyle="--", linewidth=0.85, zorder=1)
    ax2.axhline(-LIGHT_SHIFT_THRESHOLD, color="#4B5563", linestyle="--", linewidth=0.85, zorder=1)
    ax2.set_xlim(-0.65, len(CAT_ORDER) - 0.35)
    ax2.set_ylim(-4.35, 6.05)
    ax2.set_xticks(positions)
    ax2.set_xticklabels([f"{CAT_SHORT[cat]}\nn={counts[cat]}" for cat in CAT_ORDER])
    ax2.set_ylabel("Fitness shift (HL - LL)")
    ax2.set_title("All-gene light-shift distributions", loc="left", pad=5)
    ax2.grid(axis="y", color="#E5E7EB", linestyle="--", linewidth=0.45, alpha=0.9, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    panel_label(ax2, "B")

    fig.text(
        0.5, 0.005,
        "All 323 CRISPRi genes are shown. Negative fitness values indicate stronger defects after repression.",
        ha="center", va="bottom", fontsize=7.2, color="#4B5563",
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.18)

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT_BASE}.{ext}")
    plt.close(fig)

    print(f"Saved {OUT_BASE}.pdf / .png")
    print(f"Saved source table: {SOURCE_CSV}")
    print(f"Saved summary table: {SUMMARY_CSV}")
    print("Class counts:", {CAT_SHORT[k]: v for k, v in counts.items()})


if __name__ == "__main__":
    main()
