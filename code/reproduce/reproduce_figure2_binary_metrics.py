#!/usr/bin/env python3
"""Reproduce Figure 2 classification metric panels and copy explanation panels."""
from __future__ import annotations
from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "figure3_binary" / "panel_tables"
EXPL = ROOT / "data" / "figure3_binary" / "misclassification_explained"
OUT = ROOT / "figures" / "reproduced"
OUT.mkdir(parents=True, exist_ok=True)

ORDER = ["Naive", "FBA", "RF", "SVM", "XGB", "CNN", "LSTM", "MFG-GNN", "Fcorr-GNN", "Stack"]


def main() -> None:
    perf = pd.read_csv(DATA / "panel_a_overall_accuracy_summary.csv")
    perf["display"] = pd.Categorical(perf["display"], ORDER, ordered=True)
    perf = perf.sort_values("display")
    cls = pd.read_csv(DATA / "panel_b_class_accuracy_summary.csv")
    cls["display"] = pd.Categorical(cls["display"], ORDER, ordered=True)
    cls = cls.sort_values(["display", "class"])

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    x = np.arange(len(perf))
    axes[0].bar(x - 0.18, perf["mean_accuracy"], 0.36, yerr=perf["se_accuracy"], label="Accuracy", color="#4477AA", edgecolor="#333333", linewidth=0.5)
    axes[0].bar(x + 0.18, perf["mean_f1"], 0.36, yerr=perf["se_f1"], label="F1", color="#CC6677", edgecolor="#333333", linewidth=0.5)
    axes[0].set_xticks(x, perf["display"], rotation=45, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Binary classification metrics")
    axes[0].legend(frameon=False)

    pivot = cls.pivot(index="display", columns="class", values="mean_accuracy").reindex(ORDER)
    pivot.plot(kind="bar", ax=axes[1], color=["#88CCEE", "#DDCC77"], edgecolor="#333333", linewidth=0.5)
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Class accuracy")
    axes[1].set_title("Essential vs non-essential accuracy")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "figure2_binary_metrics.png", dpi=300)
    fig.savefig(OUT / "figure2_binary_metrics.pdf")
    plt.close(fig)

    for name in [
        "misclassification_biology_annotation_map.png",
        "misclassification_contribution_decomposition.png",
        "misclassification_group_comparison.png",
        "supplement_misclassification_biology_overview.png",
    ]:
        src = EXPL / name
        if src.exists():
            shutil.copy2(src, OUT / f"figure2_{name}")
    print((OUT / "figure2_binary_metrics.png").relative_to(ROOT))


if __name__ == "__main__":
    main()
