#!/usr/bin/env python3
"""Reproduce Hybrid four-class visualization, metric bars, and confusion matrices."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "figures" / "reproduced"
OUT.mkdir(parents=True, exist_ok=True)
CLASS_ORDER=["LIE","LLE","HLE","LINE","AMB"]


def main() -> None:
    counts = pd.read_csv(DATA / "hybrid_crispri" / "fig3b_crispri_validation_hybrid_with_amb_counts.csv")
    metrics = pd.read_csv(DATA / "hybrid_four_class" / "figures" / "hybrid_kfold_confusion_metrics.csv")
    cm_long = pd.read_csv(DATA / "hybrid_four_class" / "figures" / "hybrid_kfold_confusion_long.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    colors={"LIE":"#dad7ef","LLE":"#c2e8b9","HLE":"#9cc3ea","LINE":"#d9e496","AMB":"#b8bec8"}
    axes[0].bar(counts["pattern"], counts["n"], color=[colors[x] for x in counts["pattern"]], edgecolor="#333333", linewidth=0.5)
    axes[0].set_title("Hybrid CRISPRi labels")
    axes[0].set_ylabel("Gene count")

    x=np.arange(len(metrics))
    axes[1].bar(x-0.22, metrics["accuracy"], 0.22, label="Accuracy", color="#4477AA")
    axes[1].bar(x, metrics["balanced_accuracy"], 0.22, label="Balanced accuracy", color="#66CCEE")
    axes[1].bar(x+0.22, metrics["macro_f1"], 0.22, label="Macro F1", color="#CC6677")
    axes[1].set_xticks(x, metrics["method"], rotation=35, ha="right")
    axes[1].set_ylim(0,1)
    axes[1].set_title("Four-class performance")
    axes[1].legend(frameon=False, fontsize=7)

    flux = cm_long[cm_long["method"].eq("FluxStack")]
    cm = flux.pivot(index="true_class", columns="pred_class", values="count").reindex(index=["LIE","LLE","HLE","LINE"], columns=["LIE","LLE","HLE","LINE"]).fillna(0).astype(int)
    im=axes[2].imshow(cm.to_numpy(), cmap="Blues")
    for i in range(4):
        for j in range(4): axes[2].text(j,i,str(cm.iloc[i,j]),ha="center",va="center",fontsize=9)
    axes[2].set_xticks(range(4), cm.columns)
    axes[2].set_yticks(range(4), cm.index)
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Hybrid CRISPRi")
    axes[2].set_title("FluxStack OOF confusion")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    for ax in axes:
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "figure4_hybrid_four_class_summary.png", dpi=300)
    fig.savefig(OUT / "figure4_hybrid_four_class_summary.pdf")
    plt.close(fig)
    print((OUT / "figure4_hybrid_four_class_summary.png").relative_to(ROOT))


if __name__ == "__main__":
    main()
