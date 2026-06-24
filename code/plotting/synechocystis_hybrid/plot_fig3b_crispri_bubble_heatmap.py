"""
All-gene CRISPRi fitness bubble heatmap for Figure 4.

The plot shows every gene in the four CRISPRi-defined classes. Panel height is
proportional to the real class size, so the class imbalance remains visible.

Color  -> signed fitness (red = lower/worse, white = neutral, teal = higher/better)
Size   -> signed fitness (larger bubble = higher/better fitness)
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
DATA_CSV = os.path.join(BASE, "figures", "source_data", "fig3b_essentiality_heatmap.csv")
SOURCE_LONG_CSV = os.path.join(
    BASE, "figures", "source_data", "fig3b_crispri_validation_all_genes_bubble_source.csv"
)
OUT_DIR = os.path.join(BASE, "figures", "biology_analysis")
os.makedirs(OUT_DIR, exist_ok=True)

CM = 1 / 2.54
PANEL_W_IN = 1.95 * CM
ROW_H_IN = 0.048
TITLE_H_IN = 0.26
PANEL_GAP_IN = 0.08
LEFT_IN = 0.28
RIGHT_IN = 0.08
CBAR_GAP_IN = 0.22
CBAR_W_IN = 0.16
CBAR_LBL_IN = 0.66
BOTTOM_IN = 1.05
TOP_IN = 0.22

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "figure.dpi": 300,
    "savefig.dpi": 600,
})

CONDITIONS = ["fitness_HC, LL", "fitness_HC, IL", "fitness_HC, HL"]
CONDITION_LABELS = ["LL", "IL", "HL"]

CAT_META = [
    {
        "csv": "Constitutively essential",
        "display": "Light-independent essential (LIE)",
        "short": "LIE",
        "color": "#cac6e8",
        "sort": lambda d: d.assign(_sort=d[CONDITIONS].mean(axis=1)).sort_values("_sort", ascending=True),
    },
    {
        "csv": "High-light essential",
        "display": "High-light essential (HLE)",
        "short": "HLE",
        "color": "#92a7e6",
        "sort": lambda d: d.assign(_sort=d["fitness_HC, HL"] - d["fitness_HC, LL"]).sort_values("_sort", ascending=True),
    },
    {
        "csv": "Low-light essential",
        "display": "Low-light essential (LLE)",
        "short": "LLE",
        "color": "#9dc4eb",
        "sort": lambda d: d.assign(_sort=d["fitness_HC, HL"] - d["fitness_HC, LL"]).sort_values("_sort", ascending=False),
    },
    {
        "csv": "Condition-neutral",
        "display": "Light-independent non-essential (LINE)",
        "short": "LINE",
        "color": "#afe3ee",
        "sort": lambda d: d.assign(_sort=d[CONDITIONS].abs().max(axis=1)).sort_values("_sort", ascending=True),
    },
]

FITNESS_CMAP = LinearSegmentedColormap.from_list(
    "fitness_red_white_teal", ["#d95f5f", "#fef2f2", "#62c3bd"]
)


def load_data():
    df = pd.read_csv(DATA_CSV)
    missing = [c for c in ["gene_id", "dynamic_category", *CONDITIONS] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {DATA_CSV}: {missing}")
    for c in CONDITIONS:
        df[c] = df[c].astype(float)

    data = []
    for meta in CAT_META:
        sub = df[df["dynamic_category"] == meta["csv"]].copy()
        sub = meta["sort"](sub).reset_index(drop=True)
        sub["display_category"] = meta["display"]
        sub["category_short"] = meta["short"]
        sub["row_order"] = np.arange(len(sub))
        data.append((meta, sub))
    return data


def main():
    data = load_data()
    n_cols = len(CONDITIONS)
    max_rows = max(len(sub) for _, sub in data)

    # The three HC light-condition columns range mostly from strong negative defects
    # to mildly positive/no-effect values. Values outside this interval are clipped.
    vmin, vcenter, vmax = -6.0, 0.0, 3.0
    color_norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)

    cell_w_in = PANEL_W_IN / n_cols
    cell_h_in = ROW_H_IN
    bubble_diam_in = min(cell_w_in, cell_h_in) * 0.86
    bubble_diam_pt = bubble_diam_in * 72
    s_max = bubble_diam_pt ** 2
    s_min = s_max * 0.20

    def v2s(v):
        # Signed fitness mapping: lower/more negative fitness is worse and smaller.
        scaled = np.clip((np.asarray(v) - vmin) / (vmax - vmin), 0, 1)
        return s_min + (s_max - s_min) * scaled

    n_panels = len(CAT_META)
    max_panel_h_in = max_rows * ROW_H_IN
    fig_w_in = (
        LEFT_IN
        + n_panels * PANEL_W_IN
        + (n_panels - 1) * PANEL_GAP_IN
        + CBAR_GAP_IN
        + CBAR_W_IN
        + CBAR_LBL_IN
        + RIGHT_IN
    )
    fig_h_in = BOTTOM_IN + max_panel_h_in + TITLE_H_IN + TOP_IN
    fig = plt.figure(figsize=(fig_w_in, fig_h_in))

    source_rows = []
    sc_last = None
    panel_bottom_in = BOTTOM_IN

    for i, (meta, sub) in enumerate(data):
        n_rows = len(sub)
        panel_h_in = n_rows * ROW_H_IN
        panel_left_in = LEFT_IN + i * (PANEL_W_IN + PANEL_GAP_IN)
        mat = sub[CONDITIONS].to_numpy(dtype=float)
        X, Y = np.meshgrid(np.arange(n_cols), np.arange(n_rows))
        vals = mat.flatten()

        title_ax = fig.add_axes([
            panel_left_in / fig_w_in,
            (panel_bottom_in + panel_h_in) / fig_h_in,
            PANEL_W_IN / fig_w_in,
            TITLE_H_IN / fig_h_in,
        ])
        title_ax.set_axis_off()
        title_ax.add_patch(plt.Rectangle(
            (0, 0.12), 1, 0.76,
            transform=title_ax.transAxes,
            facecolor=meta["color"],
            edgecolor="none",
            clip_on=False,
        ))
        title_ax.text(
            0.5, 0.50, f"{meta['short']}\nn={n_rows}",
            ha="center", va="center", transform=title_ax.transAxes,
            fontsize=7.2, color="#111827", linespacing=0.92,
        )

        ax = fig.add_axes([
            panel_left_in / fig_w_in,
            panel_bottom_in / fig_h_in,
            PANEL_W_IN / fig_w_in,
            panel_h_in / fig_h_in,
        ])
        sc = ax.scatter(
            X.flatten(), Y.flatten(),
            s=v2s(vals), c=vals,
            cmap=FITNESS_CMAP, norm=color_norm,
            edgecolors="none", linewidths=0,
            zorder=3,
        )
        sc_last = sc

        ax.set_xlim(-0.5, n_cols - 0.5)
        ax.set_ylim(n_rows - 0.5, -0.5)
        ax.set_xticks(np.arange(n_cols))
        ax.set_xticklabels(CONDITION_LABELS, rotation=0)
        ax.set_yticks([])
        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        # Keep horizontal guides light: enough to show all rows without creating a dense grid.
        ax.set_yticks(np.arange(-0.5, n_rows, 5), minor=True)
        ax.grid(which="minor", color="#D1D5DB", linestyle="--", linewidth=0.25, zorder=0)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(axis="x", which="major", pad=2, length=2.2)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_linewidth(0.7)
            ax.spines[spine].set_color("#374151")

        for row_idx, row in sub.iterrows():
            for cond_idx, (cond, label) in enumerate(zip(CONDITIONS, CONDITION_LABELS)):
                fitness = float(row[cond])
                source_rows.append({
                    "gene_id": row["gene_id"],
                    "dynamic_category": meta["csv"],
                    "display_category": meta["display"],
                    "category_short": meta["short"],
                    "row_order": int(row_idx),
                    "condition": label,
                    "condition_column": cond,
                    "fitness": fitness,
                    "bubble_size": float(v2s(fitness)),
                })

    cbar_h_in = max_panel_h_in * 0.50
    cbar_left_in = LEFT_IN + n_panels * PANEL_W_IN + (n_panels - 1) * PANEL_GAP_IN + CBAR_GAP_IN
    cbar_bottom_in = BOTTOM_IN + (max_panel_h_in - cbar_h_in) / 2
    cax = fig.add_axes([
        cbar_left_in / fig_w_in,
        cbar_bottom_in / fig_h_in,
        CBAR_W_IN / fig_w_in,
        cbar_h_in / fig_h_in,
    ])
    cb = fig.colorbar(sc_last, cax=cax)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(width=0.6, length=2.2, pad=2)
    cb.set_ticks([-6, -4, -2, 0, 2, 3])
    cax.text(
        1.0, 1.04, "Fitness\n(higher = better)",
        ha="center", va="bottom", transform=cax.transAxes, fontsize=7.4,
    )

    legend_total_w_in = n_panels * PANEL_W_IN + (n_panels - 1) * PANEL_GAP_IN
    lax = fig.add_axes([
        LEFT_IN / fig_w_in,
        0.08 / fig_h_in,
        legend_total_w_in / fig_w_in,
        0.78 / fig_h_in,
    ])
    lax.set_axis_off()
    legend_vals = [-5.0, 0.0, 2.0]
    xs = np.linspace(0.40, 0.60, len(legend_vals))
    for x, v in zip(xs, legend_vals):
        lax.scatter([x], [0.58], s=v2s(v), facecolor="#9CA3AF", edgecolor="none",
                    transform=lax.transAxes, clip_on=False)
        lax.text(x, 0.18, f"{v:+.1f}", ha="center", va="top",
                 transform=lax.transAxes, fontsize=7.4)
    lax.text(0.5, 0.94, "Fitness score  (larger = better)",
             ha="center", va="top", transform=lax.transAxes, fontsize=7.4)
    lax.text(0.5, -0.05, "All 323 genes shown; panel height is proportional to class size.",
             ha="center", va="top", transform=lax.transAxes, fontsize=7.2, color="#4B5563")

    pd.DataFrame(source_rows).to_csv(SOURCE_LONG_CSV, index=False)

    out_base = os.path.join(OUT_DIR, "fig3b_crispri_validation")
    bbox = Bbox.from_bounds(0, 0, fig_w_in, fig_h_in)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_base}.{ext}", bbox_inches=bbox)
    plt.close(fig)

    counts = {meta["short"]: len(sub) for meta, sub in data}
    print(f"Saved {out_base}.pdf / .png")
    print(f"Saved source table: {SOURCE_LONG_CSV}")
    print(f"Class counts: {counts}")
    print(f"Canvas: {fig_w_in * 2.54:.2f} cm x {fig_h_in * 2.54:.2f} cm")


if __name__ == "__main__":
    main()
