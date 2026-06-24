"""
Figure 3B statistical validation: boxplot + violin showing CRISPRi fitness
differences between the 4 predicted categories.

Panel A: Paired boxplot (HL vs LL fitness per category)
Panel B: Violin + strip plot of HL-LL difference distribution per category
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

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
    fitness_cols = [c for c in df.columns if c.startswith("fitness_")]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # === Panel A: Paired boxplot (HL vs LL fitness per category) ===
    ax = axes[0]
    plot_data = []
    for cat in CAT_ORDER:
        sub = df[df["dynamic_category"] == cat]
        for _, row in sub.iterrows():
            plot_data.append({"Category": cat, "Condition": "HC/LL\n(Low light)",
                              "Fitness": float(row["fitness_HC, LL"])})
            plot_data.append({"Category": cat, "Condition": "HC/HL\n(High light)",
                              "Fitness": float(row["fitness_HC, HL"])})

    plot_df = pd.DataFrame(plot_data)

    sns.boxplot(
        data=plot_df, x="Category", y="Fitness", hue="Condition",
        palette={"HC/LL\n(Low light)": "#3B82F6", "HC/HL\n(High light)": "#EF4444"},
        width=0.6, linewidth=1.0, fliersize=2, ax=ax,
    )

    for i, cat in enumerate(CAT_ORDER):
        sub = df[df["dynamic_category"] == cat]
        diff = sub["fitness_HC, HL"].astype(float) - sub["fitness_HC, LL"].astype(float)
        t, p = stats.ttest_1samp(diff.dropna(), 0)
        if p < 0.001: sig = "***"
        elif p < 0.01: sig = "**"
        elif p < 0.05: sig = "*"
        else: sig = "n.s."
        y_max = plot_df[plot_df["Category"] == cat]["Fitness"].max() + 0.5
        ax.text(i, min(y_max, 5.5), sig, ha="center", va="bottom", fontsize=11,
                fontweight="bold", color=COLORS[cat])

    ax.set_xlabel("")
    ax.set_ylabel("CRISPRi fitness score")
    ax.set_title("CRISPRi fitness at Low Light vs High Light\nby predicted essentiality category",
                 loc="left", fontsize=11)
    ax.set_xticklabels([c.replace(" ", "\n") for c in CAT_ORDER], fontsize=8.5)
    ax.axhline(0, color="#9CA3AF", linestyle=":", linewidth=0.8)
    ax.legend(title="Condition", fontsize=9, title_fontsize=9, loc="lower left")
    sns.despine(ax=ax)

    # === Panel B: Violin + strip of HL-LL difference ===
    ax2 = axes[1]

    parts = ax2.violinplot(
        [df[df["dynamic_category"] == cat]["hl_ll_diff"].dropna().values for cat in CAT_ORDER],
        positions=range(len(CAT_ORDER)),
        showmeans=True, showmedians=False, showextrema=False,
    )

    for i, (pc, cat) in enumerate(zip(parts["bodies"], CAT_ORDER)):
        pc.set_facecolor(COLORS[cat])
        pc.set_alpha(0.6)
    parts["cmeans"].set_color("#111827")
    parts["cmeans"].set_linewidth(1.5)

    for i, cat in enumerate(CAT_ORDER):
        sub = df[df["dynamic_category"] == cat]["hl_ll_diff"].dropna()
        jitter = np.random.default_rng(42).uniform(-0.15, 0.15, len(sub))
        ax2.scatter(i + jitter, sub, s=8, color=COLORS[cat], alpha=0.4,
                    edgecolors="none", zorder=2)

    for i, cat in enumerate(CAT_ORDER):
        sub = df[df["dynamic_category"] == cat]
        t, p = stats.ttest_1samp(sub["hl_ll_diff"].dropna(), 0)
        if p < 1e-10:
            p_text = f"p<10^-{int(-np.log10(p))}"
        elif p < 0.001:
            p_text = f"p={p:.1e}"
        else:
            p_text = f"p={p:.3f}"
        n = len(sub)
        ax2.text(i, sub["hl_ll_diff"].max() + 0.8, f"n={n}\n{p_text}",
                 ha="center", va="bottom", fontsize=8, color=COLORS[cat])

    ax2.axhline(0, color="#374151", linestyle="--", linewidth=1.0)
    ax2.axhline(0.8, color="#9CA3AF", linestyle=":", linewidth=0.7, alpha=0.6)
    ax2.axhline(-0.8, color="#9CA3AF", linestyle=":", linewidth=0.7, alpha=0.6)
    ax2.text(3.6, 0.85, "threshold", fontsize=7, color="#9CA3AF")
    ax2.text(3.6, -0.75, "threshold", fontsize=7, color="#9CA3AF")

    ax2.set_xticks(range(len(CAT_ORDER)))
    ax2.set_xticklabels([c.replace(" ", "\n") for c in CAT_ORDER], fontsize=8.5)
    ax2.set_ylabel("Fitness difference (HL - LL)")
    ax2.set_title("Light-dependent fitness shift\n(positive = more essential at low light)",
                  loc="left", fontsize=11)
    sns.despine(ax=ax2)

    fig.tight_layout(w_pad=3)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig3b_crispri_statistical_validation.{ext}"))
    plt.close(fig)
    print("Saved fig3b_crispri_statistical_validation.pdf / .png")


if __name__ == "__main__":
    main()
