"""
Build and plot hybrid ecGEM labels with the user-defined LL/HL threshold rules.

Evidence priority:
  1. If 2023 LL/HL fitness is available, use 2023 HC/LL and HC/HL.
  2. Otherwise use Yao 2020 L100 and L300 mean fitness.

Label rules are aligned to the heatmap colors:
  - D: F < -2.5, severe red defect.
  - B: -2.5 <= F < -1.5, borderline.
  - S: F >= -1.5, above defect range.
  - LIE: D-D only, so the LIE block is fully red.
  - LLE: D-B, D-S, or B-S.
  - HLE: B-D, S-D, or S-B.
  - LINE: S-S.
  - AMB: B-B.
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
YAO_DIR = os.path.join(BASE, "yao2020_crispri")
SRC_DIR = os.path.join(BASE, "figures", "source_data")

ECGEM_ALL = os.path.join(YAO_DIR, "yao2020_ecgem_all_genes_with_yao_labels.csv")
MIAO_CSV = os.path.join(SRC_DIR, "fig3b_essentiality_heatmap.csv")

OUT_LABELS = os.path.join(YAO_DIR, "hybrid_threshold_m1p5_ecgem_labels.csv")
OUT_SUMMARY = os.path.join(YAO_DIR, "hybrid_threshold_m1p5_ecgem_summary.csv")
OUT_BASE = os.path.join(YAO_DIR, "hybrid_threshold_m1p5_fig3b_crispri_validation")
SOURCE_LONG_CSV = os.path.join(YAO_DIR, "hybrid_threshold_m1p5_fig3b_long.csv")
ROW_ORDER_CSV = os.path.join(YAO_DIR, "hybrid_threshold_m1p5_fig3b_row_order.csv")

DEFECT_CUTOFF = -2.5
SURVIVE_CUTOFF = -1.5

DEEP_LOW_COLOR = "#b91c1c"
LOW_COLOR = "#e86f73"
BORDERLINE_LOW_COLOR = "#f2e2dc"
BORDERLINE_MID_COLOR = "#f7f5f2"
BORDERLINE_HIGH_COLOR = "#eaf3f1"
HIGH_COLOR = "#4fbfb7"
DEEP_HIGH_COLOR = "#087f7a"
AMBIGUOUS_COLOR = "#b8bec8"

CLASS_ORDER = ["LIE", "LLE", "HLE", "LINE", "AMB"]
CLASS_INFO = {
    "LIE": {
        "name": "Light-independent essential (LIE)",
        "legend": "LIE: LL and HL severe",
        "color": "#dad7ef",
    },
    "LLE": {
        "name": "Low-light essential (LLE)",
        "legend": "LLE: improves from LL to HL",
        "color": "#c2e8b9",
    },
    "HLE": {
        "name": "High-light essential (HLE)",
        "legend": "HLE: worsens from LL to HL",
        "color": "#9cc3ea",
    },
    "LINE": {
        "name": "Light-independent non-essential (LINE)",
        "legend": "LINE: LL and HL above range",
        "color": "#d9e496",
    },
    "AMB": {
        "name": "Borderline / ambiguous (AMB)",
        "legend": "AMB: both -2.5 to -1.5",
        "color": AMBIGUOUS_COLOR,
    },
}

HEATMAP_CONDITIONS = [
    ("LL", "plot_low_fitness"),
    ("HL", "plot_high_fitness"),
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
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
    "axes.linewidth": 0.8,
})


def make_fitness_cmap(vmin, vmax):
    def pos(value):
        return (value - vmin) / (vmax - vmin)

    defect_pos = pos(DEFECT_CUTOFF)
    survive_pos = pos(SURVIVE_CUTOFF)
    eps = min(0.004, max((survive_pos - defect_pos) / 20, 0.001))
    mid_pos = (defect_pos + survive_pos) / 2
    return LinearSegmentedColormap.from_list(
        "crispri_fitness",
        [
            (0.0, DEEP_LOW_COLOR),
            (max(defect_pos - eps, 0.0), LOW_COLOR),
            (min(defect_pos + eps, 1.0), BORDERLINE_LOW_COLOR),
            (mid_pos, BORDERLINE_MID_COLOR),
            (max(survive_pos - eps, 0.0), BORDERLINE_HIGH_COLOR),
            (min(survive_pos + eps, 1.0), HIGH_COLOR),
            (1.0, DEEP_HIGH_COLOR),
        ],
        N=256,
    )


def threshold_state(value):
    if pd.isna(value):
        return "M"
    if value < DEFECT_CUTOFF:
        return "D"
    if value < SURVIVE_CUTOFF:
        return "B"
    return "S"


def assign_label(low, high):
    if pd.isna(low) or pd.isna(high):
        return "UNLABELED"
    low_state = threshold_state(low)
    high_state = threshold_state(high)
    pattern = f"{low_state}-{high_state}"
    if pattern == "D-D":
        return "LIE"
    if pattern in {"D-B", "D-S", "B-S"}:
        return "LLE"
    if pattern in {"B-D", "S-D", "S-B"}:
        return "HLE"
    if pattern == "S-S":
        return "LINE"
    if pattern == "B-B":
        return "AMB"
    return "UNLABELED"


def load_and_label():
    ecgem = pd.read_csv(ECGEM_ALL)
    miao = pd.read_csv(MIAO_CSV)
    miao_cols = [
        "gene_id",
        "dynamic_category",
        "fitness_HC, LL",
        "fitness_HC, IL",
        "fitness_HC, HL",
        "mean_fitness",
        "hl_ll_diff",
        "fitness_std",
    ]
    miao_cols = [c for c in miao_cols if c in miao.columns]
    df = ecgem.merge(miao[miao_cols], on="gene_id", how="left", suffixes=("", "_2023"))

    numeric_cols = [
        "fitness_HC, LL",
        "fitness_HC, HL",
        "fitness_L100_mean",
        "fitness_L300_mean",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    has_2023 = df[["fitness_HC, LL", "fitness_HC, HL"]].notna().all(axis=1)
    has_2020 = df[["fitness_L100_mean", "fitness_L300_mean"]].notna().all(axis=1)
    df["threshold_label_source"] = np.where(
        has_2023,
        "2023_LL_HL",
        np.where(has_2020, "2020_L100_L300", "unlabeled_no_low_high"),
    )
    df["plot_low_fitness"] = np.where(has_2023, df["fitness_HC, LL"], df["fitness_L100_mean"])
    df["plot_high_fitness"] = np.where(has_2023, df["fitness_HC, HL"], df["fitness_L300_mean"])
    df["plot_low_source_condition"] = np.where(has_2023, "2023 HC/LL", "Yao 2020 L100")
    df["plot_high_source_condition"] = np.where(has_2023, "2023 HC/HL", "Yao 2020 L300")
    df["threshold_LL_state"] = df["plot_low_fitness"].apply(threshold_state)
    df["threshold_HL_state"] = df["plot_high_fitness"].apply(threshold_state)
    df["threshold_pattern_raw_LL_to_HL"] = df["threshold_LL_state"] + "-" + df["threshold_HL_state"]
    df["threshold_m1p5_label"] = [
        assign_label(low, high)
        for low, high in zip(df["plot_low_fitness"], df["plot_high_fitness"])
    ]
    df["plot_delta_high_minus_low"] = df["plot_high_fitness"] - df["plot_low_fitness"]
    df["plot_mean_fitness"] = df[["plot_low_fitness", "plot_high_fitness"]].mean(axis=1)
    df["plot_absmax_fitness"] = df[["plot_low_fitness", "plot_high_fitness"]].abs().max(axis=1)
    return df


def sort_class_block(sub, label):
    sub = sub.copy()
    if label == "LIE":
        return sub.sort_values(["threshold_pattern_raw_LL_to_HL", "plot_low_fitness", "plot_high_fitness", "gene_id"], ascending=[True, True, True, True])
    if label == "LLE":
        # Keep the LL column visually ordered: severe-red LL rows first, borderline/pale LL rows at the bottom.
        pattern_rank = {"D-S": 0, "D-B": 1, "B-S": 2}
        sub["_pattern_rank"] = sub["threshold_pattern_raw_LL_to_HL"].map(pattern_rank).fillna(99)
        return sub.sort_values(["_pattern_rank", "plot_delta_high_minus_low", "plot_low_fitness", "gene_id"], ascending=[True, False, True, True])
    if label == "HLE":
        # Keep the LL column visually ordered: above-range/teal LL rows first, borderline/pale LL rows at the bottom.
        pattern_rank = {"S-D": 0, "S-B": 1, "B-D": 2}
        sub["_pattern_rank"] = sub["threshold_pattern_raw_LL_to_HL"].map(pattern_rank).fillna(99)
        return sub.sort_values(["_pattern_rank", "plot_delta_high_minus_low", "plot_high_fitness", "gene_id"], ascending=[True, True, True, True])
    if label == "LINE":
        return sub.sort_values(["plot_absmax_fitness", "plot_mean_fitness", "gene_id"], ascending=[True, False, True])
    return sub.sort_values(["plot_mean_fitness", "plot_delta_high_minus_low", "gene_id"], ascending=[True, True, True])


def order_rows(df):
    df = df[df["threshold_m1p5_label"].isin(CLASS_ORDER)].copy()
    blocks = []
    boundaries = []
    start = 0
    for label in CLASS_ORDER:
        sub = df[df["threshold_m1p5_label"] == label].copy()
        if sub.empty:
            continue
        sub = sort_class_block(sub, label)
        sub["row_order"] = np.arange(start, start + len(sub))
        sub["within_class_order"] = np.arange(len(sub))
        blocks.append(sub)
        end = start + len(sub)
        boundaries.append({"pattern": label, "start": start, "end": end, "n": len(sub)})
        start = end
    return pd.concat(blocks, ignore_index=True), boundaries


def write_tables(df, ordered, boundaries, vmin, vmax):
    df.to_csv(OUT_LABELS, index=False)

    summary_rows = []
    total = len(df)
    labeled = int(df["threshold_m1p5_label"].isin(CLASS_ORDER).sum())
    for label in [*CLASS_ORDER, "UNLABELED"]:
        sub = df[df["threshold_m1p5_label"] == label]
        summary_rows.append({
            "threshold_m1p5_label": label,
            "n": len(sub),
            "pct_of_ecgem_816": 100 * len(sub) / total,
            "pct_of_labeled": 100 * len(sub) / labeled if label != "UNLABELED" and labeled else np.nan,
            "n_from_2023_LL_HL": int((sub["threshold_label_source"] == "2023_LL_HL").sum()),
            "n_from_2020_L100_L300": int((sub["threshold_label_source"] == "2020_L100_L300").sum()),
            "n_unlabeled_source": int((sub["threshold_label_source"] == "unlabeled_no_low_high").sum()),
        })
    pd.DataFrame(summary_rows).to_csv(OUT_SUMMARY, index=False)

    long_rows = []
    for _, row in ordered.iterrows():
        for order, (condition, col) in enumerate(HEATMAP_CONDITIONS):
            state_col = "threshold_LL_state" if condition == "LL" else "threshold_HL_state"
            source_col = "plot_low_source_condition" if condition == "LL" else "plot_high_source_condition"
            long_rows.append({
                "gene_id": row["gene_id"],
                "old_locus_tag": row.get("old_locus_tag", np.nan),
                "threshold_m1p5_label": row["threshold_m1p5_label"],
                "threshold_label_source": row["threshold_label_source"],
                "row_order": int(row["row_order"]),
                "within_class_order": int(row["within_class_order"]),
                "condition": condition,
                "condition_order": order,
                "source_condition": row[source_col],
                "fitness": float(row[col]),
                "threshold_state_for_display": row[state_col],
                "defect_cutoff": DEFECT_CUTOFF,
                "survive_cutoff": SURVIVE_CUTOFF,
                "heatmap_colorbar_vmin": float(vmin),
                "heatmap_colorbar_vmax": float(vmax),
            })
    pd.DataFrame(long_rows).to_csv(SOURCE_LONG_CSV, index=False)

    row_cols = [
        "row_order",
        "within_class_order",
        "gene_id",
        "old_locus_tag",
        "refseq_name",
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
        "fitness_HC, LL",
        "fitness_HC, HL",
        "fitness_L100_mean",
        "fitness_L300_mean",
    ]
    row_cols = [c for c in row_cols if c in ordered.columns]
    row_order = ordered[row_cols].copy()
    row_order["defect_cutoff"] = DEFECT_CUTOFF
    row_order["survive_cutoff"] = SURVIVE_CUTOFF
    row_order["heatmap_colorbar_vmin"] = float(vmin)
    row_order["heatmap_colorbar_vmax"] = float(vmax)
    row_order.to_csv(ROW_ORDER_CSV, index=False)


def draw_figure(ordered, boundaries):
    fitness_mat = ordered[[col for _, col in HEATMAP_CONDITIONS]].to_numpy(dtype=float)
    n_rows = len(ordered)
    vmin = np.floor(np.nanmin(fitness_mat) * 2) / 2
    vmax = np.ceil(np.nanmax(fitness_mat) * 2) / 2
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
        y0 = b["start"]
        height = b["end"] - b["start"]
        info = CLASS_INFO[b["pattern"]]
        ax_group.add_patch(Rectangle((0.75, y0), 0.18, height, facecolor=info["color"], edgecolor="none", alpha=0.98))
        label = f"{b['pattern']}\nn={b['n']}" if height >= 12 else f"{b['pattern']} n={b['n']}"
        ax_group.text(
            0.69,
            y0 + height / 2,
            label,
            ha="right",
            va="center",
            fontsize=6.8 if height >= 12 else 5.6,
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
        ax.axhline(b["start"] - 0.5, color="#374151", linewidth=0.8, zorder=3)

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
        "Class rules use D/B/S states: D < -2.5, B = [-2.5, -1.5), S >= -1.5. LIE is D-D only.",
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
    return fig, n_rows, vmin, vmax


def main():
    df = load_and_label()
    ordered, boundaries = order_rows(df)
    fig, n_rows, vmin, vmax = draw_figure(ordered, boundaries)
    write_tables(df, ordered, boundaries, vmin, vmax)

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT_BASE}.{ext}")
    plt.close(fig)

    print(f"Saved {OUT_LABELS}")
    print(f"Saved {OUT_SUMMARY}")
    print(f"Saved {OUT_BASE}.pdf / .png")
    print(f"Saved {SOURCE_LONG_CSV}")
    print(f"Saved {ROW_ORDER_CSV}")
    print("Counts:")
    print(df["threshold_m1p5_label"].value_counts().reindex([*CLASS_ORDER, "UNLABELED"]).to_string())
    print("By source:")
    print(
        df[df["threshold_m1p5_label"].isin(CLASS_ORDER)]
        .groupby(["threshold_m1p5_label", "threshold_label_source"])
        .size()
        .unstack(fill_value=0)
        .reindex(CLASS_ORDER)
        .to_string()
    )
    print("Rows:", n_rows)
    print("Colorbar range:", float(vmin), float(DEFECT_CUTOFF), float(SURVIVE_CUTOFF), float(vmax))


if __name__ == "__main__":
    main()
