"""
Figure 4: all-gene CRISPRi light-response profiles.

The figure makes light an explicit plotting variable. Each gene is represented by
a connected LL -> IL -> HL profile. Panels are the four CRISPRi-defined classes,
with all 323 genes shown and class sizes preserved.
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
SRC_DIR = os.path.join(BASE, "figures", "source_data")
OUT_DIR = os.path.join(BASE, "figures", "biology_analysis")
os.makedirs(SRC_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

DATA_CSV = os.path.join(SRC_DIR, "fig3b_essentiality_heatmap.csv")
SOURCE_LONG_CSV = os.path.join(SRC_DIR, "fig4_crispri_light_response_profiles_long.csv")
SUMMARY_CSV = os.path.join(SRC_DIR, "fig4_crispri_light_response_profiles_summary.csv")
OUT_BASE = os.path.join(OUT_DIR, "fig3b_crispri_validation")

CONDITIONS = [
    ("LL", "fitness_HC, LL"),
    ("IL", "fitness_HC, IL"),
    ("HL", "fitness_HC, HL"),
]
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
CAT_TITLES = {
    "Constitutively essential": "Light-independent essential",
    "High-light essential": "High-light essential",
    "Low-light essential": "Low-light essential",
    "Condition-neutral": "Light-independent non-essential",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})


def load_data():
    df = pd.read_csv(DATA_CSV)
    required = ["gene_id", "dynamic_category", "mean_fitness", "hl_ll_diff", *[c for _, c in CONDITIONS]]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {DATA_CSV}: {missing}")
    df = df.copy()
    for _, col in CONDITIONS:
        df[col] = df[col].astype(float)
    df["category_short"] = df["dynamic_category"].map(CAT_SHORT)
    return df


def make_long_and_summary(df):
    long_rows = []
    for _, row in df.iterrows():
        for order, (condition, col) in enumerate(CONDITIONS):
            long_rows.append({
                "gene_id": row["gene_id"],
                "dynamic_category": row["dynamic_category"],
                "category_short": row["category_short"],
                "condition": condition,
                "condition_order": order,
                "fitness": float(row[col]),
                "mean_fitness": float(row["mean_fitness"]),
                "hl_ll_diff": float(row["hl_ll_diff"]),
            })
    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(SOURCE_LONG_CSV, index=False)

    summary = (
        long_df.groupby(["dynamic_category", "category_short", "condition", "condition_order"], as_index=False)
        .agg(
            n_genes=("gene_id", "nunique"),
            fitness_mean=("fitness", "mean"),
            fitness_median=("fitness", "median"),
            fitness_q25=("fitness", lambda x: x.quantile(0.25)),
            fitness_q75=("fitness", lambda x: x.quantile(0.75)),
        )
        .sort_values(["dynamic_category", "condition_order"])
    )
    summary.to_csv(SUMMARY_CSV, index=False)
    return long_df, summary


def panel_label(ax, label):
    ax.text(-0.13, 1.04, label, transform=ax.transAxes,
            ha="left", va="bottom", fontsize=10, fontweight="bold", color="#111827")


def main():
    df = load_data()
    long_df, summary = make_long_and_summary(df)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.15), sharex=True, sharey=True)
    axes = axes.flatten()
    x = np.arange(len(CONDITIONS))
    panel_letters = ["A", "B", "C", "D"]

    for ax, cat, letter in zip(axes, CAT_ORDER, panel_letters):
        sub = df[df["dynamic_category"] == cat].copy()
        color = CAT_COLORS[cat]
        n = len(sub)

        values = sub[[col for _, col in CONDITIONS]].to_numpy(dtype=float)
        for row_vals in values:
            ax.plot(x, row_vals, color=color, alpha=0.16, linewidth=0.65, zorder=1)
            ax.scatter(x, row_vals, color=color, alpha=0.18, s=7, edgecolors="none", zorder=2)

        med = np.median(values, axis=0)
        q25 = np.quantile(values, 0.25, axis=0)
        q75 = np.quantile(values, 0.75, axis=0)
        ax.fill_between(x, q25, q75, color=color, alpha=0.15, linewidth=0, zorder=3)
        ax.plot(x, med, color=color, linewidth=2.2, marker="o", markersize=4.3,
                markeredgecolor="white", markeredgewidth=0.7, zorder=4)

        ax.axhline(0, color="#6B7280", linestyle=":", linewidth=0.8, zorder=0)
        ax.axhline(-1.5, color="#9CA3AF", linestyle="--", linewidth=0.75, zorder=0)
        ax.set_title(f"{CAT_TITLES[cat]} ({CAT_SHORT[cat]}, n={n})", loc="left", color=color, pad=4)
        ax.set_xticks(x)
        ax.set_xticklabels([label for label, _ in CONDITIONS])
        ax.set_xlim(-0.22, 2.22)
        ax.set_ylim(-7.8, 4.6)
        ax.grid(axis="y", color="#E5E7EB", linestyle="--", linewidth=0.45, alpha=0.9, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        panel_label(ax, letter)

        # Direction cue for condition-dependent classes.
        if cat == "High-light essential":
            ax.annotate("fitness drops at HL", xy=(2, med[2]), xytext=(1.06, med[2] - 1.2),
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 0.9},
                        fontsize=7.2, color=color, ha="left", va="top")
        elif cat == "Low-light essential":
            ax.annotate("fitness improves toward HL", xy=(2, med[2]), xytext=(0.54, med[2] + 0.9),
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 0.9},
                        fontsize=7.2, color=color, ha="left", va="bottom")

    axes[0].set_ylabel("CRISPRi fitness\n(higher = better)")
    axes[2].set_ylabel("CRISPRi fitness\n(higher = better)")
    axes[2].set_xlabel("Light condition")
    axes[3].set_xlabel("Light condition")

    # Add compact explanation outside the panels.
    fig.text(0.54, 0.025,
             "Thin lines: individual genes. Thick line: class median. Shaded band: interquartile range. "
             "Lower fitness indicates stronger growth defect after repression.",
             ha="center", va="bottom", fontsize=7.2, color="#4B5563")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.93, bottom=0.12, wspace=0.22, hspace=0.34)

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT_BASE}.{ext}")
    plt.close(fig)

    counts = {CAT_SHORT[cat]: int((df["dynamic_category"] == cat).sum()) for cat in CAT_ORDER}
    print(f"Saved {OUT_BASE}.pdf / .png")
    print(f"Saved source table: {SOURCE_LONG_CSV}")
    print(f"Saved summary table: {SUMMARY_CSV}")
    print("Class counts:", counts)
    print("Rows in long table:", len(long_df))


if __name__ == "__main__":
    main()
