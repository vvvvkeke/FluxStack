#!/usr/bin/env python3
"""Hybrid CRISPRi validation heatmap for the main Figure 3B path.

This validation panel keeps the AMB rows for transparency, while the FluxStack
4-class model uses only LIE/LLE/HLE/LINE labels.
"""
from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = Path("/home/huangjiesheng/flux_sampling/Synechocystis sp")
YAO_DIR = BASE / "yao2020_crispri"
OUT_DIR = BASE / "figures" / "biology_analysis"
SOURCE_DIR = BASE / "figures" / "source_data"

LABELS_CSV = YAO_DIR / "hybrid_threshold_m1p5_ecgem_labels.csv"
OUT_BASE = OUT_DIR / "fig3b_crispri_validation"
HYBRID_OUT_BASE = OUT_DIR / "fig3b_crispri_validation_hybrid_with_amb"
SOURCE_LONG_CSV = SOURCE_DIR / "fig3b_crispri_validation_hybrid_with_amb_long.csv"
ROW_ORDER_CSV = SOURCE_DIR / "fig3b_crispri_validation_hybrid_with_amb_row_order.csv"

DEFECT_CUTOFF = -2.5
SURVIVE_CUTOFF = -1.5

CLASS_ORDER = ["LIE", "LLE", "HLE", "LINE", "AMB"]
CLASS_INFO = {
    "LIE": {
        "legend": "LIE: LL and HL severe",
        "color": "#dad7ef",
    },
    "LLE": {
        "legend": "LLE: improves from LL to HL",
        "color": "#c2e8b9",
    },
    "HLE": {
        "legend": "HLE: worsens from LL to HL",
        "color": "#9cc3ea",
    },
    "LINE": {
        "legend": "LINE: LL and HL above range",
        "color": "#d9e496",
    },
    "AMB": {
        "legend": "AMB: both LL and HL borderline",
        "color": "#b8bec8",
    },
}

HEATMAP_CONDITIONS = [
    ("LL", "plot_low_fitness"),
    ("HL", "plot_high_fitness"),
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 6.7,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.linewidth": 0.8,
})


def make_fitness_cmap(vmin: float, vmax: float) -> LinearSegmentedColormap:
    def pos(value: float) -> float:
        return (value - vmin) / (vmax - vmin)

    defect_pos = pos(DEFECT_CUTOFF)
    survive_pos = pos(SURVIVE_CUTOFF)
    eps = min(0.004, max((survive_pos - defect_pos) / 20, 0.001))
    mid_pos = (defect_pos + survive_pos) / 2
    return LinearSegmentedColormap.from_list(
        "crispri_fitness",
        [
            (0.0, "#b91c1c"),
            (max(defect_pos - eps, 0.0), "#e86f73"),
            (min(defect_pos + eps, 1.0), "#f2e2dc"),
            (mid_pos, "#f7f5f2"),
            (max(survive_pos - eps, 0.0), "#eaf3f1"),
            (min(survive_pos + eps, 1.0), "#4fbfb7"),
            (1.0, "#087f7a"),
        ],
        N=256,
    )


def sort_class_block(sub: pd.DataFrame, label: str) -> pd.DataFrame:
    sub = sub.copy()
    if label == "LIE":
        return sub.sort_values(
            ["threshold_pattern_raw_LL_to_HL", "plot_low_fitness", "plot_high_fitness", "gene_id"],
            ascending=[True, True, True, True],
        )
    if label == "LLE":
        pattern_rank = {"D-S": 0, "D-B": 1, "B-S": 2}
        sub["_pattern_rank"] = sub["threshold_pattern_raw_LL_to_HL"].map(pattern_rank).fillna(99)
        return sub.sort_values(
            ["_pattern_rank", "plot_delta_high_minus_low", "plot_low_fitness", "gene_id"],
            ascending=[True, False, True, True],
        )
    if label == "HLE":
        pattern_rank = {"S-D": 0, "S-B": 1, "B-D": 2}
        sub["_pattern_rank"] = sub["threshold_pattern_raw_LL_to_HL"].map(pattern_rank).fillna(99)
        return sub.sort_values(
            ["_pattern_rank", "plot_delta_high_minus_low", "plot_high_fitness", "gene_id"],
            ascending=[True, True, True, True],
        )
    return sub.sort_values(["plot_absmax_fitness", "plot_mean_fitness", "gene_id"], ascending=[True, False, True])


def load_ordered() -> tuple[pd.DataFrame, list[dict[str, int | str]]]:
    df = pd.read_csv(LABELS_CSV)
    df = df[df["threshold_m1p5_label"].isin(CLASS_ORDER)].copy()
    for col in ["plot_low_fitness", "plot_high_fitness", "plot_delta_high_minus_low", "plot_mean_fitness", "plot_absmax_fitness"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    blocks = []
    boundaries = []
    start = 0
    for label in CLASS_ORDER:
        sub = sort_class_block(df[df["threshold_m1p5_label"] == label], label).copy()
        sub["row_order"] = np.arange(start, start + len(sub))
        sub["within_class_order"] = np.arange(len(sub))
        blocks.append(sub)
        end = start + len(sub)
        boundaries.append({"pattern": label, "start": start, "end": end, "n": len(sub)})
        start = end
    return pd.concat(blocks, ignore_index=True), boundaries


def export_sources(ordered: pd.DataFrame, boundaries: list[dict[str, int | str]], vmin: float, vmax: float) -> None:
    row_cols = [
        "row_order",
        "within_class_order",
        "gene_id",
        "refseq_old_locus_tag",
        "old_locus_tag",
        "threshold_m1p5_label",
        "threshold_label_source",
        "plot_low_fitness",
        "plot_high_fitness",
        "plot_delta_high_minus_low",
        "plot_low_source_condition",
        "plot_high_source_condition",
        "threshold_LL_state",
        "threshold_HL_state",
        "threshold_pattern_raw_LL_to_HL",
    ]
    row_cols = [c for c in row_cols if c in ordered.columns]
    row_order = ordered[row_cols].copy()
    row_order["defect_cutoff"] = DEFECT_CUTOFF
    row_order["survive_cutoff"] = SURVIVE_CUTOFF
    row_order["heatmap_colorbar_vmin"] = vmin
    row_order["heatmap_colorbar_vmax"] = vmax
    row_order.to_csv(ROW_ORDER_CSV, index=False)

    long_rows = []
    for _, row in ordered.iterrows():
        for condition_order, (condition, col) in enumerate(HEATMAP_CONDITIONS):
            state_col = "threshold_LL_state" if condition == "LL" else "threshold_HL_state"
            source_col = "plot_low_source_condition" if condition == "LL" else "plot_high_source_condition"
            long_rows.append({
                "gene_id": row["gene_id"],
                "refseq_old_locus_tag": row.get("refseq_old_locus_tag", np.nan),
                "threshold_m1p5_label": row["threshold_m1p5_label"],
                "threshold_label_source": row["threshold_label_source"],
                "row_order": int(row["row_order"]),
                "within_class_order": int(row["within_class_order"]),
                "condition": condition,
                "condition_order": condition_order,
                "source_condition": row[source_col],
                "fitness": float(row[col]),
                "threshold_state_for_display": row[state_col],
                "defect_cutoff": DEFECT_CUTOFF,
                "survive_cutoff": SURVIVE_CUTOFF,
                "heatmap_colorbar_vmin": vmin,
                "heatmap_colorbar_vmax": vmax,
            })
    pd.DataFrame(long_rows).to_csv(SOURCE_LONG_CSV, index=False)

    pd.DataFrame(boundaries).to_csv(SOURCE_DIR / "fig3b_crispri_validation_hybrid_with_amb_counts.csv", index=False)


def draw_figure(ordered: pd.DataFrame, boundaries: list[dict[str, int | str]]) -> tuple[plt.Figure, float, float]:
    fitness_mat = ordered[[col for _, col in HEATMAP_CONDITIONS]].to_numpy(dtype=float)
    n_rows = len(ordered)
    vmin = float(np.floor(np.nanmin(fitness_mat) * 2) / 2)
    vmax = float(np.ceil(np.nanmax(fitness_mat) * 2) / 2)
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = make_fitness_cmap(vmin, vmax)

    fig = plt.figure(figsize=(7.1, 6.45))
    gs = fig.add_gridspec(
        nrows=1,
        ncols=3,
        width_ratios=[0.86, 1.0, 0.075],
        left=0.25,
        right=0.92,
        top=0.89,
        bottom=0.19,
        wspace=0.20,
    )
    ax_group = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[0, 1])
    ax_cb = fig.add_subplot(gs[0, 2])

    im = ax.imshow(fitness_mat, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")

    ax_group.set_xlim(0, 1)
    ax_group.set_ylim(n_rows, 0)
    ax_group.axis("off")
    for b in boundaries:
        y0 = int(b["start"])
        height = int(b["end"]) - int(b["start"])
        label = str(b["pattern"])
        info = CLASS_INFO[label]
        ax_group.add_patch(Rectangle((0.75, y0), 0.18, height, facecolor=info["color"], edgecolor="none", alpha=0.98))
        ax_group.text(
            0.69,
            y0 + height / 2,
            f"{label}\nn={height}",
            ha="right",
            va="center",
            fontsize=6.8,
            color="#374151",
            fontweight="bold",
            linespacing=0.92,
        )

    ax.set_xticks(np.arange(len(HEATMAP_CONDITIONS)))
    ax.set_xticklabels([label for label, _ in HEATMAP_CONDITIONS])
    ax.set_yticks([])
    ax.set_title("Hybrid CRISPRi fitness evidence", loc="center", pad=8)
    ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, length=0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#374151")
        spine.set_linewidth(0.8)
    for x in [-0.5, 0.5, len(HEATMAP_CONDITIONS) - 0.5]:
        ax.axvline(x, color="#374151", linewidth=0.8, zorder=3)
    for b in boundaries[1:]:
        ax.axhline(int(b["start"]) - 0.5, color="#374151", linewidth=0.8, zorder=3)

    cb_pos = ax_cb.get_position()
    ax_cb.set_position([cb_pos.x0, cb_pos.y0 + cb_pos.height * 0.16, cb_pos.width, cb_pos.height * 0.68])
    tick_candidates = [-6, -4, DEFECT_CUTOFF, SURVIVE_CUTOFF, 0, 2, 4]
    ticks = sorted({float(t) for t in tick_candidates if vmin <= t <= vmax})
    cbar = fig.colorbar(im, cax=ax_cb, ticks=ticks)
    cbar.set_label("CRISPRi fitness", rotation=270, labelpad=13)
    cbar.ax.axhline(DEFECT_CUTOFF, color="#111827", linewidth=0.9)
    cbar.ax.axhline(SURVIVE_CUTOFF, color="#6B7280", linewidth=0.8, linestyle="--")

    class_handles = [
        Patch(facecolor=CLASS_INFO[p]["color"], edgecolor="none", label=CLASS_INFO[p]["legend"])
        for p in CLASS_ORDER
    ]
    fig.legend(
        handles=class_handles,
        loc="lower left",
        bbox_to_anchor=(0.25, 0.070),
        frameon=False,
        ncol=2,
        handlelength=1.0,
        handletextpad=0.45,
        columnspacing=0.8,
    )
    fig.text(
        0.25,
        0.965,
        "Hybrid CRISPRi fitness heatmap with revised LL/HL labels",
        ha="left",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color="#111827",
    )
    fig.text(
        0.25,
        0.940,
        "AMB genes are retained as borderline CRISPRi evidence; FluxStack model evaluation uses only LIE/LLE/HLE/LINE.",
        ha="left",
        va="top",
        fontsize=7.2,
        color="#4B5563",
    )
    fig.text(
        0.25,
        0.045,
        "Rows use 2023 LL/HL evidence when available, otherwise Yao 2020 L100/L300. Red = severe defect, teal = above defect range.",
        ha="left",
        va="bottom",
        fontsize=7.0,
        color="#4B5563",
    )
    return fig, vmin, vmax


def main() -> None:
    ordered, boundaries = load_ordered()
    fig, vmin, vmax = draw_figure(ordered, boundaries)
    export_sources(ordered, boundaries, vmin, vmax)

    for stem in (OUT_BASE, HYBRID_OUT_BASE):
        for ext in ("pdf", "png", "svg"):
            fig.savefig(f"{stem}.{ext}")
    plt.close(fig)

    counts = ordered["threshold_m1p5_label"].value_counts().reindex(CLASS_ORDER).astype(int)
    print(counts.to_string())
    print("Rows:", len(ordered))
    print(f"Saved {OUT_BASE}.png/.pdf/.svg")
    print(f"Saved {HYBRID_OUT_BASE}.png/.pdf/.svg")
    print(f"Saved {ROW_ORDER_CSV}")
    print(f"Saved {SOURCE_LONG_CSV}")


if __name__ == "__main__":
    main()
