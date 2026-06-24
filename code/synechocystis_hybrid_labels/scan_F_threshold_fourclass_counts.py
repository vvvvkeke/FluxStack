"""
Scan mean-fitness thresholds for Yao 2020 ecGEM-overlap four-class labels.

For each threshold T, a gene is essential in a condition when mean fitness F < T.
The two condition states are mapped to LIE/HLE/LLE/LINE.
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp/yao2020_crispri"
INPUT = os.path.join(BASE, "yao2020_ecgem_gene_light_labels_F0p5.csv")
OUT_CSV = os.path.join(BASE, "yao2020_ecgem801_F_threshold_fourclass_scan.csv")
OUT_BASE = os.path.join(BASE, "yao2020_ecgem801_F_threshold_fourclass_scan")

THRESHOLDS = [
    0.0, -0.25, -0.5, -0.75, -1.0, -1.25, -1.5, -1.75,
    -2.0, -2.25, -2.5, -2.75, -3.0, -3.25, -3.5, -3.75, -4.0,
]

CLASS_COLORS = {
    "LIE": "#c0392b",
    "HLE": "#e67e22",
    "LLE": "#27ae60",
    "LINE": "#2980b9",
}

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
})


def main():
    df = pd.read_csv(INPUT)
    df = df[df[["fitness_L100_mean", "fitness_L300_mean"]].notna().all(axis=1)].copy()
    rows = []
    for threshold in THRESHOLDS:
        l100_e = df["fitness_L100_mean"] < threshold
        l300_e = df["fitness_L300_mean"] < threshold
        lie = int((l100_e & l300_e).sum())
        hle = int((~l100_e & l300_e).sum())
        lle = int((l100_e & ~l300_e).sum())
        line = int((~l100_e & ~l300_e).sum())
        rows.append({
            "fitness_threshold": threshold,
            "valid_n": len(df),
            "LIE": lie,
            "HLE": hle,
            "LLE": lle,
            "LINE": line,
            "L100_essential": int(l100_e.sum()),
            "L300_essential": int(l300_e.sum()),
            "LLE_pct": 100 * lle / len(df),
            "HLE_pct": 100 * hle / len(df),
        })
    scan = pd.DataFrame(rows)
    scan.to_csv(OUT_CSV, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.65))
    x = scan["fitness_threshold"]

    for label in ["LIE", "HLE", "LLE", "LINE"]:
        axes[0].plot(
            x, scan[label],
            marker="o", markersize=3.0,
            linewidth=1.4,
            color=CLASS_COLORS[label],
            label=label,
        )
    axes[0].invert_xaxis()
    axes[0].axvline(-2.0, color="#111827", linestyle="--", linewidth=0.8)
    axes[0].set_title("Four-class counts across F thresholds")
    axes[0].set_xlabel("Essential if F < threshold")
    axes[0].set_ylabel("Gene count")
    axes[0].legend(frameon=False, ncol=2, loc="upper right")

    axes[1].plot(x, scan["LLE"], marker="o", markersize=3.2, linewidth=1.6, color=CLASS_COLORS["LLE"])
    axes[1].invert_xaxis()
    axes[1].axvline(-2.0, color="#111827", linestyle="--", linewidth=0.8)
    axes[1].set_title("LLE remains rare")
    axes[1].set_xlabel("Essential if F < threshold")
    axes[1].set_ylabel("LLE count")
    max_row = scan.loc[scan["LLE"].idxmax()]
    axes[1].text(
        0.05, 0.95,
        f"max LLE = {int(max_row['LLE'])}\nat F < {max_row['fitness_threshold']:.2f}",
        transform=axes[1].transAxes,
        ha="left", va="top",
        fontsize=7.8,
        color="#111827",
    )

    for ax in axes:
        ax.grid(axis="y", color="#E5E7EB", linestyle="--", linewidth=0.45, alpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.text(
        0.01, 0.02,
        "ecGEM-overlap genes with both L100 and L300 mean fitness values (n=795).",
        ha="left", va="bottom", fontsize=7.4, color="#4B5563",
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.85, bottom=0.25, wspace=0.35)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT_BASE}.{ext}")
    plt.close(fig)

    print(f"Saved {OUT_CSV}")
    print(f"Saved {OUT_BASE}.png / .pdf")
    print(scan.to_string(index=False, formatters={
        "LLE_pct": "{:.2f}".format,
        "HLE_pct": "{:.2f}".format,
    }))


if __name__ == "__main__":
    main()
