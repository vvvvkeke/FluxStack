"""
Summarize and plot Yao et al. 2020 CRISPRi fitness distributions.

The main table reports gene-level mean fitness under L100 and L300, plus
delta = L300 - L100, for both all mapped ORFs and the ecGEM-overlap subset.
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp/yao2020_crispri"
ALL_CSV = os.path.join(BASE, "yao2020_gene_light_fitness_mapped.csv")
ECGEM_CSV = os.path.join(BASE, "yao2020_ecgem_gene_light_labels_F0p5.csv")

SUMMARY_CSV = os.path.join(BASE, "yao2020_fitness_distribution_summary.csv")
THRESHOLD_CSV = os.path.join(BASE, "yao2020_ecgem801_fitness_threshold_counts.csv")
LABEL_SUMMARY_CSV = os.path.join(BASE, "yao2020_ecgem801_fitness_by_label_summary.csv")
OUT_BASE = os.path.join(BASE, "yao2020_ecgem801_fitness_distribution")

FITNESS_COLS = [
    ("L100", "fitness_L100_mean"),
    ("L300", "fitness_L300_mean"),
    ("Delta", "delta_L300_minus_L100_mean"),
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})


def describe_series(scope, label, values):
    s = pd.to_numeric(values, errors="coerce").dropna()
    quantiles = s.quantile([0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    out = {
        "scope": scope,
        "variable": label,
        "n": int(s.size),
        "mean": float(s.mean()),
        "std": float(s.std()),
        "min": float(s.min()),
        "q01": float(quantiles.loc[0.01]),
        "q05": float(quantiles.loc[0.05]),
        "q10": float(quantiles.loc[0.10]),
        "q25": float(quantiles.loc[0.25]),
        "median": float(quantiles.loc[0.50]),
        "q75": float(quantiles.loc[0.75]),
        "q90": float(quantiles.loc[0.90]),
        "q95": float(quantiles.loc[0.95]),
        "q99": float(quantiles.loc[0.99]),
        "max": float(s.max()),
    }
    return out


def write_summary_tables(all_df, ecgem_df):
    rows = []
    for scope, df in [("all_Yao_ORFs", all_df), ("ecGEM_overlap_801", ecgem_df)]:
        for label, col in FITNESS_COLS:
            rows.append(describe_series(scope, label, df[col]))
    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_CSV, index=False)

    thresholds = [0, -0.25, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0]
    threshold_rows = []
    for condition, col in [("L100", "fitness_L100_mean"), ("L300", "fitness_L300_mean")]:
        s = pd.to_numeric(ecgem_df[col], errors="coerce")
        n = int(s.notna().sum())
        for threshold in thresholds:
            count = int((s <= threshold).sum())
            threshold_rows.append({
                "condition": condition,
                "threshold": threshold,
                "n_le_threshold": count,
                "pct_le_threshold": 100 * count / n,
            })
    threshold_df = pd.DataFrame(threshold_rows)
    threshold_df.to_csv(THRESHOLD_CSV, index=False)

    label_summary = (
        ecgem_df.groupby("label_F0p5_two_sgRNA")
        .agg(
            n=("fitness_L100_mean", "size"),
            L100_mean=("fitness_L100_mean", "mean"),
            L100_median=("fitness_L100_mean", "median"),
            L100_q25=("fitness_L100_mean", lambda x: x.quantile(0.25)),
            L100_q75=("fitness_L100_mean", lambda x: x.quantile(0.75)),
            L300_mean=("fitness_L300_mean", "mean"),
            L300_median=("fitness_L300_mean", "median"),
            L300_q25=("fitness_L300_mean", lambda x: x.quantile(0.25)),
            L300_q75=("fitness_L300_mean", lambda x: x.quantile(0.75)),
            delta_mean=("delta_L300_minus_L100_mean", "mean"),
            delta_median=("delta_L300_minus_L100_mean", "median"),
        )
        .reindex(["LIE", "HLE", "LLE", "LINE", "AMB"])
        .reset_index()
    )
    label_summary.to_csv(LABEL_SUMMARY_CSV, index=False)
    return summary, threshold_df, label_summary


def plot_ecgem_distribution(ecgem_df):
    l100 = pd.to_numeric(ecgem_df["fitness_L100_mean"], errors="coerce").dropna()
    l300 = pd.to_numeric(ecgem_df["fitness_L300_mean"], errors="coerce").dropna()
    delta = pd.to_numeric(ecgem_df["delta_L300_minus_L100_mean"], errors="coerce").dropna()

    colors = {
        "L100": "#4f8ecb",
        "L300": "#e67e22",
        "Delta": "#6b7280",
    }

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.45))

    bins = np.linspace(-6.5, 3.5, 45)
    axes[0].hist(l100, bins=bins, color=colors["L100"], alpha=0.72, density=False, edgecolor="white", linewidth=0.25)
    axes[0].hist(l300, bins=bins, color=colors["L300"], alpha=0.58, density=False, edgecolor="white", linewidth=0.25)
    axes[0].axvline(-0.5, color="#111827", linestyle="--", linewidth=0.8)
    axes[0].set_title("Gene-level fitness distribution")
    axes[0].set_xlabel("Fitness score F")
    axes[0].set_ylabel("Gene count")
    axes[0].legend(["F = -0.5 cutoff", "L100", "L300"], frameon=False, loc="upper left")

    axes[1].boxplot(
        [l100, l300],
        labels=["L100", "L300"],
        widths=0.52,
        patch_artist=True,
        boxprops={"facecolor": "#e5e7eb", "edgecolor": "#374151", "linewidth": 0.8},
        medianprops={"color": "#111827", "linewidth": 1.2},
        whiskerprops={"color": "#374151", "linewidth": 0.8},
        capprops={"color": "#374151", "linewidth": 0.8},
        flierprops={"marker": "o", "markersize": 1.8, "markerfacecolor": "#9ca3af", "markeredgewidth": 0, "alpha": 0.45},
    )
    axes[1].axhline(-0.5, color="#111827", linestyle="--", linewidth=0.8)
    axes[1].set_title("Shift toward lower fitness at L300")
    axes[1].set_ylabel("Fitness score F")

    delta_bins = np.linspace(-5.5, 3.0, 45)
    axes[2].hist(delta, bins=delta_bins, color=colors["Delta"], alpha=0.78, edgecolor="white", linewidth=0.25)
    axes[2].axvline(0, color="#111827", linestyle="-", linewidth=0.8)
    axes[2].axvline(delta.median(), color="#c0392b", linestyle="--", linewidth=0.9)
    axes[2].set_title(r"$\Delta F = F_{L300} - F_{L100}$")
    axes[2].set_xlabel(r"$\Delta F$")
    axes[2].set_ylabel("Gene count")
    axes[2].text(
        0.98, 0.93,
        f"median = {delta.median():.2f}",
        transform=axes[2].transAxes,
        ha="right", va="top",
        fontsize=7.8, color="#c0392b",
    )

    for ax in axes:
        ax.grid(axis="y", color="#E5E7EB", linestyle="--", linewidth=0.45, alpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.text(
        0.01, 0.02,
        "ecGEM-overlap genes only (n=801). Lower F means stronger depletion after CRISPRi repression.",
        ha="left", va="bottom", fontsize=7.4, color="#4B5563",
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.25, wspace=0.33)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT_BASE}.{ext}")
    plt.close(fig)


def main():
    all_df = pd.read_csv(ALL_CSV)
    ecgem_df = pd.read_csv(ECGEM_CSV)
    summary, threshold_df, label_summary = write_summary_tables(all_df, ecgem_df)
    plot_ecgem_distribution(ecgem_df)

    print(f"Saved {SUMMARY_CSV}")
    print(f"Saved {THRESHOLD_CSV}")
    print(f"Saved {LABEL_SUMMARY_CSV}")
    print(f"Saved {OUT_BASE}.png / .pdf")
    print("\nSummary:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nThreshold counts, ecGEM 801:")
    print(threshold_df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print("\nBy label, ecGEM 801:")
    print(label_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
