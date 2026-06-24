"""
Figure 4 source image: continuous CRISPRi fitness heatmap with LL -> HL classes.

Rows are all 323 genes. The heatmap columns show the original LL and HL
CRISPRi fitness values. Fitness is interpreted with three states:
D = severe defect, fitness < -2.5
B = borderline/moderate defect, -2.5 <= fitness < -1.5
S = above defect range, fitness >= -1.5

Directional LL-to-HL changes are assigned to the sigmoid-style classes: D-B,
D-S, and B-S are Low-light essential (LLE); S-B, S-D, and B-D are High-light
essential (HLE). D-D is LIE, S-S is LINE, and only B-B is Borderline /
ambiguous.
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle, Patch
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
SRC_DIR = os.path.join(BASE, "figures", "source_data")
OUT_DIR = os.path.join(BASE, "figures", "biology_analysis")
os.makedirs(SRC_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

DATA_CSV = os.path.join(SRC_DIR, "fig3b_essentiality_heatmap.csv")
OUT_BASE = os.path.join(OUT_DIR, "fig3b_crispri_validation")
SOURCE_LONG_CSV = os.path.join(SRC_DIR, "fig4_crispri_threshold_state_heatmap_long.csv")
ROW_ORDER_CSV = os.path.join(SRC_DIR, "fig4_crispri_threshold_state_heatmap_row_order.csv")
SUMMARY_CSV = os.path.join(SRC_DIR, "fig4_crispri_threshold_state_heatmap_summary.csv")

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
BORDERLINE_TRANSITION_COLOR = "#d7dbe2"

HEATMAP_CONDITIONS = [
    ("LL", "fitness_HC, LL"),
    ("HL", "fitness_HC, HL"),
]
CAT_SHORT = {
    "Constitutively essential": "LIE",
    "High-light essential": "HLE",
    "Low-light essential": "LLE",
    "Condition-neutral": "LINE",
}

CLASS_ORDER = ["LIE", "LLE", "HLE", "LINE", "AMB"]
CLASS_BY_RAW_PATTERN = {
    "D-D": "LIE",
    "D-B": "LLE",
    "D-S": "LLE",
    "B-S": "LLE",
    "B-D": "HLE",
    "S-D": "HLE",
    "S-B": "HLE",
    "S-S": "LINE",
    "B-B": "AMB",
}
RAW_PATTERN_RANK = {
    "D-D": 0,
    "D-B": 1,
    "D-S": 2,
    "B-S": 3,
    "B-D": 4,
    "S-D": 5,
    "S-B": 6,
    "S-S": 7,
    "B-B": 8,
}
CLASS_INFO = {
    "LIE": {
        "name": "Light-independent essential (LIE)",
        "short": "LIE",
        "label": "LIE",
        "legend": "LIE: LL and HL severe",
        "color": "#dad7ef",
        "group_type": "stable_defect_class",
    },
    "LLE": {
        "name": "Low-light essential (LLE)",
        "short": "LLE",
        "label": "LLE",
        "legend": "LLE: improves from LL to HL",
        "color": "#c2e8b9",
        "group_type": "directional_change_class",
    },
    "HLE": {
        "name": "High-light essential (HLE)",
        "short": "HLE",
        "label": "HLE",
        "legend": "HLE: worsens from LL to HL",
        "color": "#9cc3ea",
        "group_type": "directional_change_class",
    },
    "LINE": {
        "name": "Light-independent non-essential (LINE)",
        "short": "LINE",
        "label": "LINE",
        "legend": "LINE: LL and HL above range",
        "color": "#d9e496",
        "group_type": "stable_above_range_class",
    },
    "AMB": {
        "name": "Borderline / ambiguous",
        "short": "AMB",
        "label": "AMB",
        "legend": "AMB: LL and HL borderline",
        "color": AMBIGUOUS_COLOR,
        "group_type": "borderline_ambiguous",
    },
}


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


def threshold_state(value):
    if value < DEFECT_CUTOFF:
        return "D"
    if value < SURVIVE_CUTOFF:
        return "B"
    return "S"


def sort_class_block(sub, pattern):
    if pattern == "LIE":
        return sub.sort_values(["fitness_HC, LL", "fitness_HC, HL"], ascending=[True, True])
    if pattern == "LLE":
        return sub.sort_values(["raw_pattern_rank", "fitness_HC, LL", "fitness_HC, HL"], ascending=[True, True, False])
    if pattern == "HLE":
        return sub.sort_values(["raw_pattern_rank", "fitness_HC, HL", "fitness_HC, LL"], ascending=[True, True, False])
    if pattern == "LINE":
        return sub.sort_values(["fitness_HC, LL", "fitness_HC, HL"], ascending=[False, False])
    return sub.sort_values(["fitness_HC, LL", "fitness_HC, HL"], ascending=[True, True])


def load_and_order():
    df = pd.read_csv(DATA_CSV)
    required = [
        "gene_id",
        "dynamic_category",
        "mean_fitness",
        "fitness_HC, IL",
        *[col for _, col in HEATMAP_CONDITIONS],
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {DATA_CSV}: {missing}")

    df = df.copy()
    for col in ["mean_fitness", "fitness_HC, IL", *[c for _, c in HEATMAP_CONDITIONS]]:
        df[col] = df[col].astype(float)

    df["category_short"] = df["dynamic_category"].map(CAT_SHORT).fillna("UNK")
    for condition, col in HEATMAP_CONDITIONS:
        df[f"{condition}_state"] = df[col].apply(threshold_state)
        df[f"{condition}_defect_binary"] = (df[f"{condition}_state"] == "D").astype(int)
        df[f"{condition}_borderline_binary"] = (df[f"{condition}_state"] == "B").astype(int)
        df[f"{condition}_above_range_binary"] = (df[f"{condition}_state"] == "S").astype(int)

    df["threshold_pattern_raw"] = df["LL_state"] + "-" + df["HL_state"]
    df["threshold_pattern"] = df["threshold_pattern_raw"].map(CLASS_BY_RAW_PATTERN)
    df["raw_pattern_rank"] = df["threshold_pattern_raw"].map(RAW_PATTERN_RANK).astype(int)
    df["is_borderline_ambiguous"] = df["threshold_pattern"] == "AMB"
    df["threshold_class"] = df["threshold_pattern"].map(lambda x: CLASS_INFO[x]["name"])
    df["threshold_class_short"] = df["threshold_pattern"].map(lambda x: CLASS_INFO[x]["short"])
    df["threshold_group_type"] = df["threshold_pattern"].map(lambda x: CLASS_INFO[x]["group_type"])

    blocks = []
    boundaries = []
    start = 0
    for pattern in CLASS_ORDER:
        sub = df[df["threshold_pattern"] == pattern].copy()
        if sub.empty:
            continue
        sub = sort_class_block(sub, pattern)
        sub["row_order"] = np.arange(start, start + len(sub))
        sub["within_class_order"] = np.arange(len(sub))
        blocks.append(sub)
        end = start + len(sub)
        boundaries.append({"pattern": pattern, "start": start, "end": end, "n": len(sub)})
        start = end

    ordered = pd.concat(blocks, ignore_index=True)
    return ordered, boundaries


def export_sources(ordered, boundaries, vmin, vmax):
    long_rows = []
    for _, row in ordered.iterrows():
        for order, (condition, col) in enumerate(HEATMAP_CONDITIONS):
            state = row[f"{condition}_state"]
            long_rows.append({
                "gene_id": row["gene_id"],
                "dynamic_category_original": row["dynamic_category"],
                "category_short_original": row["category_short"],
                "threshold_class": row["threshold_class"],
                "threshold_class_short": row["threshold_class_short"],
                "threshold_group_type": row["threshold_group_type"],
                "threshold_pattern_LL_to_HL": row["threshold_pattern"],
                "threshold_pattern_raw_LL_to_HL": row["threshold_pattern_raw"],
                "is_borderline_ambiguous": bool(row["is_borderline_ambiguous"]),
                "row_order": int(row["row_order"]),
                "within_class_order": int(row["within_class_order"]),
                "condition": condition,
                "condition_order": order,
                "fitness": float(row[col]),
                "defect_cutoff": DEFECT_CUTOFF,
                "survive_cutoff": SURVIVE_CUTOFF,
                "threshold_state": state,
                "defect_binary": int(row[f"{condition}_defect_binary"]),
                "borderline_binary": int(row[f"{condition}_borderline_binary"]),
                "above_range_binary": int(row[f"{condition}_above_range_binary"]),
                "classification_uses_condition": True,
                "heatmap_colorbar_vmin": float(vmin),
                "heatmap_defect_cutoff": DEFECT_CUTOFF,
                "heatmap_survive_cutoff": SURVIVE_CUTOFF,
                "heatmap_colorbar_vmax": float(vmax),
                "heatmap_deep_low_color": DEEP_LOW_COLOR,
                "heatmap_low_color_at_defect_cutoff": LOW_COLOR,
                "heatmap_borderline_low_color": BORDERLINE_LOW_COLOR,
                "heatmap_borderline_mid_color": BORDERLINE_MID_COLOR,
                "heatmap_borderline_high_color": BORDERLINE_HIGH_COLOR,
                "heatmap_high_color_at_survive_cutoff": HIGH_COLOR,
                "heatmap_deep_high_color": DEEP_HIGH_COLOR,
                "ambiguous_class_color": AMBIGUOUS_COLOR,
                "borderline_transition_class_color": BORDERLINE_TRANSITION_COLOR,
            })
    pd.DataFrame(long_rows).to_csv(SOURCE_LONG_CSV, index=False)

    row_cols = [
        "gene_id",
        "dynamic_category",
        "category_short",
        "threshold_class",
        "threshold_class_short",
        "threshold_group_type",
        "threshold_pattern",
        "threshold_pattern_raw",
        "is_borderline_ambiguous",
        "row_order",
        "within_class_order",
        "mean_fitness",
        "fitness_HC, LL",
        "fitness_HC, IL",
        "fitness_HC, HL",
        "LL_state",
        "HL_state",
    ]
    row_order = ordered[row_cols].copy()
    row_order["defect_cutoff"] = DEFECT_CUTOFF
    row_order["survive_cutoff"] = SURVIVE_CUTOFF
    row_order["classification_conditions"] = "LL,HL"
    row_order["heatmap_conditions"] = "LL,HL"
    row_order["heatmap_colorbar_vmin"] = float(vmin)
    row_order["heatmap_defect_cutoff"] = DEFECT_CUTOFF
    row_order["heatmap_survive_cutoff"] = SURVIVE_CUTOFF
    row_order["heatmap_colorbar_vmax"] = float(vmax)
    row_order["heatmap_deep_low_color"] = DEEP_LOW_COLOR
    row_order["heatmap_low_color_at_defect_cutoff"] = LOW_COLOR
    row_order["heatmap_borderline_low_color"] = BORDERLINE_LOW_COLOR
    row_order["heatmap_borderline_mid_color"] = BORDERLINE_MID_COLOR
    row_order["heatmap_borderline_high_color"] = BORDERLINE_HIGH_COLOR
    row_order["heatmap_high_color_at_survive_cutoff"] = HIGH_COLOR
    row_order["heatmap_deep_high_color"] = DEEP_HIGH_COLOR
    row_order["ambiguous_class_color"] = AMBIGUOUS_COLOR
    row_order["borderline_transition_class_color"] = BORDERLINE_TRANSITION_COLOR
    row_order.to_csv(ROW_ORDER_CSV, index=False)

    summary_rows = []
    for b in boundaries:
        sub = ordered[ordered["threshold_pattern"] == b["pattern"]]
        info = CLASS_INFO[b["pattern"]]
        summary_rows.append({
            "threshold_pattern_LL_to_HL": b["pattern"],
            "threshold_class": info["name"],
            "threshold_class_short": info["short"],
            "threshold_group_type": info["group_type"],
            "class_color": info["color"],
            "n_genes": int(b["n"]),
            "n_raw_DD": int((sub["threshold_pattern_raw"] == "D-D").sum()),
            "n_raw_DB": int((sub["threshold_pattern_raw"] == "D-B").sum()),
            "n_raw_DS": int((sub["threshold_pattern_raw"] == "D-S").sum()),
            "n_raw_BD": int((sub["threshold_pattern_raw"] == "B-D").sum()),
            "n_raw_BB": int((sub["threshold_pattern_raw"] == "B-B").sum()),
            "n_raw_BS": int((sub["threshold_pattern_raw"] == "B-S").sum()),
            "n_raw_SD": int((sub["threshold_pattern_raw"] == "S-D").sum()),
            "n_raw_SB": int((sub["threshold_pattern_raw"] == "S-B").sum()),
            "n_raw_SS": int((sub["threshold_pattern_raw"] == "S-S").sum()),
            "n_original_LIE": int((sub["category_short"] == "LIE").sum()),
            "n_original_HLE": int((sub["category_short"] == "HLE").sum()),
            "n_original_LLE": int((sub["category_short"] == "LLE").sum()),
            "n_original_LINE": int((sub["category_short"] == "LINE").sum()),
            "LL_median_fitness": float(sub["fitness_HC, LL"].median()),
            "IL_median_fitness": float(sub["fitness_HC, IL"].median()),
            "HL_median_fitness": float(sub["fitness_HC, HL"].median()),
            "defect_cutoff": DEFECT_CUTOFF,
            "survive_cutoff": SURVIVE_CUTOFF,
            "classification_conditions": "LL,HL",
            "heatmap_conditions": "LL,HL",
            "heatmap_colorbar_vmin": float(vmin),
            "heatmap_defect_cutoff": DEFECT_CUTOFF,
            "heatmap_survive_cutoff": SURVIVE_CUTOFF,
            "heatmap_colorbar_vmax": float(vmax),
            "heatmap_deep_low_color": DEEP_LOW_COLOR,
            "heatmap_low_color_at_defect_cutoff": LOW_COLOR,
            "heatmap_borderline_low_color": BORDERLINE_LOW_COLOR,
            "heatmap_borderline_mid_color": BORDERLINE_MID_COLOR,
            "heatmap_borderline_high_color": BORDERLINE_HIGH_COLOR,
            "heatmap_high_color_at_survive_cutoff": HIGH_COLOR,
            "heatmap_deep_high_color": DEEP_HIGH_COLOR,
            "ambiguous_class_color": AMBIGUOUS_COLOR,
            "borderline_transition_class_color": BORDERLINE_TRANSITION_COLOR,
        })
    pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)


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
        color = info["color"]
        ax_group.add_patch(Rectangle((0.75, y0), 0.18, height, facecolor=color, edgecolor="none", alpha=0.98))
        if height < 12:
            label = f"{info['short']} n={b['n']}"
            fontsize = 5.6
        else:
            label = f"{info['label']}\nn={b['n']}"
            fontsize = 6.4 if "B" in b["pattern"] else 6.8
        ax_group.text(
            0.69,
            y0 + height / 2,
            label,
            ha="right",
            va="center",
            fontsize=fontsize,
            color="#374151",
            fontweight="bold",
            linespacing=0.92,
        )

    ax.set_xticks(np.arange(len(HEATMAP_CONDITIONS)))
    ax.set_xticklabels([label for label, _ in HEATMAP_CONDITIONS])
    ax.set_yticks([])
    ax.set_title("Original CRISPRi fitness score", loc="center", pad=8)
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
        ncol=3,
        handlelength=1.0,
        handletextpad=0.45,
        columnspacing=0.8,
    )

    fig.text(
        0.25,
        0.965,
        "CRISPRi fitness heatmap with LL-to-HL defect states",
        ha="left",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color="#111827",
    )
    fig.text(
        0.25,
        0.940,
        f"D < {DEFECT_CUTOFF}; B = {DEFECT_CUTOFF} to {SURVIVE_CUTOFF}; S >= {SURVIVE_CUTOFF}. Directional D/B/S changes define LLE/HLE; only B-B is ambiguous.",
        ha="left",
        va="top",
        fontsize=7.2,
        color="#4B5563",
    )
    fig.text(
        0.25,
        0.045,
        "Color shows original LL and HL fitness values; red = severe defect, pale tones = borderline, teal = above defect range.",
        ha="left",
        va="bottom",
        fontsize=7.0,
        color="#4B5563",
    )

    return fig, n_rows, vmin, vmax


def main():
    ordered, boundaries = load_and_order()
    fig, n_rows, vmin, vmax = draw_figure(ordered, boundaries)
    export_sources(ordered, boundaries, vmin, vmax)

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT_BASE}.{ext}")
    plt.close(fig)

    counts = ordered["threshold_pattern"].value_counts().reindex([b["pattern"] for b in boundaries]).to_dict()
    raw_counts = ordered["threshold_pattern_raw"].value_counts().sort_index().to_dict()
    print(f"Saved {OUT_BASE}.pdf / .png")
    print(f"Saved source table: {SOURCE_LONG_CSV}")
    print(f"Saved row order table: {ROW_ORDER_CSV}")
    print(f"Saved summary table: {SUMMARY_CSV}")
    print("Directional LL-to-HL classes:", counts)
    print("Raw D/B/S LL-to-HL patterns:", raw_counts)
    print("Rows:", n_rows)
    print("Heatmap conditions:", [label for label, _ in HEATMAP_CONDITIONS])
    print("Colorbar range:", float(vmin), float(DEFECT_CUTOFF), float(SURVIVE_CUTOFF), float(vmax))
    print("Cutoffs:", DEFECT_CUTOFF, SURVIVE_CUTOFF)
    print("Colors:", DEEP_LOW_COLOR, LOW_COLOR, BORDERLINE_LOW_COLOR, BORDERLINE_MID_COLOR, BORDERLINE_HIGH_COLOR, HIGH_COLOR, DEEP_HIGH_COLOR, AMBIGUOUS_COLOR, BORDERLINE_TRANSITION_COLOR)


if __name__ == "__main__":
    main()
