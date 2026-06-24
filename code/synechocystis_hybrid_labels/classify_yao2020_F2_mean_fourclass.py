"""
Classify Yao et al. 2020 CRISPRi genes using mean fitness threshold F < -2.0.

Definition:
  - A gene is essential under a light condition if its gene-level mean fitness
    is F < -2.0 in that condition.
  - LIE: essential in both L100 and L300.
  - LLE: essential only in L100.
  - HLE: essential only in L300.
  - LINE: non-essential in both conditions.

Rows with missing L100 or L300 mean fitness are labeled MISSING and excluded
from the four-class summary and heatmap.
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp/yao2020_crispri"
ALL_INPUT = os.path.join(BASE, "yao2020_gene_light_fitness_mapped.csv")
ECGEM_INPUT = os.path.join(BASE, "yao2020_ecgem_gene_light_labels_F0p5.csv")

ALL_OUT = os.path.join(BASE, "yao2020_all_orfs_F2_mean_fourclass_labels.csv")
ECGEM_OUT = os.path.join(BASE, "yao2020_ecgem801_F2_mean_fourclass_labels.csv")
SUMMARY_OUT = os.path.join(BASE, "yao2020_F2_mean_fourclass_summary.csv")
HEATMAP_SOURCE_OUT = os.path.join(BASE, "yao2020_ecgem801_F2_fig3b_heatmap_4class_source.csv")
HEATMAP_BASE = os.path.join(BASE, "yao2020_ecgem801_F2_fig3b_heatmap_4class")

F_CUTOFF = -2.0
CONDITIONS = [
    ("L100", "fitness_L100_mean"),
    ("L300", "fitness_L300_mean"),
]

# Original Fig. 3B order: constitutive, high-light, neutral, low-light.
CLASS_ORDER = ["LIE", "HLE", "LINE", "LLE"]
CLASS_META = {
    "LIE": {
        "display": "Light-independent essential",
        "color": "#c0392b",
    },
    "HLE": {
        "display": "High-light essential",
        "color": "#e67e22",
    },
    "LINE": {
        "display": "Light-independent non-essential",
        "color": "#2980b9",
    },
    "LLE": {
        "display": "Low-light essential",
        "color": "#27ae60",
    },
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})


def classify_row(row):
    f_l100 = row["fitness_L100_mean"]
    f_l300 = row["fitness_L300_mean"]
    if pd.isna(f_l100) or pd.isna(f_l300):
        return "MISSING"
    e_l100 = f_l100 < F_CUTOFF
    e_l300 = f_l300 < F_CUTOFF
    if e_l100 and e_l300:
        return "LIE"
    if e_l100 and not e_l300:
        return "LLE"
    if not e_l100 and e_l300:
        return "HLE"
    return "LINE"


def classify_table(path):
    df = pd.read_csv(path)
    df = df.copy()
    for _, col in CONDITIONS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["F2_cutoff"] = F_CUTOFF
    df["L100_F2_state"] = np.where(
        df["fitness_L100_mean"].isna(),
        "MISSING",
        np.where(df["fitness_L100_mean"] < F_CUTOFF, "E", "NE"),
    )
    df["L300_F2_state"] = np.where(
        df["fitness_L300_mean"].isna(),
        "MISSING",
        np.where(df["fitness_L300_mean"] < F_CUTOFF, "E", "NE"),
    )
    df["label_F2_mean_fourclass"] = df.apply(classify_row, axis=1)
    df["is_valid_F2_fourclass"] = df["label_F2_mean_fourclass"].isin(CLASS_ORDER)
    return df


def write_summary(all_df, ecgem_df):
    rows = []
    for scope, df in [
        ("all_Yao_ORFs", all_df),
        ("ecGEM_overlap_801", ecgem_df),
    ]:
        total = len(df)
        valid = int(df["is_valid_F2_fourclass"].sum())
        for label in [*CLASS_ORDER, "MISSING"]:
            n = int((df["label_F2_mean_fourclass"] == label).sum())
            rows.append({
                "scope": scope,
                "fitness_cutoff": F_CUTOFF,
                "label": label,
                "label_display": CLASS_META.get(label, {}).get("display", "Missing one or both conditions"),
                "n": n,
                "pct_of_total": 100 * n / total,
                "pct_of_valid_fourclass": 100 * n / valid if label != "MISSING" and valid else np.nan,
                "total_rows": total,
                "valid_fourclass_rows": valid,
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_OUT, index=False)
    return summary


def sort_for_heatmap(df):
    chunks = []
    for label in CLASS_ORDER:
        sub = df[df["label_F2_mean_fourclass"] == label].copy()
        sub["fitness_mean_two_light"] = sub[["fitness_L100_mean", "fitness_L300_mean"]].mean(axis=1)
        sub["fitness_absmax_two_light"] = sub[["fitness_L100_mean", "fitness_L300_mean"]].abs().max(axis=1)
        if label == "LIE":
            sub = sub.sort_values(
                ["fitness_mean_two_light", "delta_L300_minus_L100_mean", "old_locus_tag"],
                ascending=[True, True, True],
            )
        elif label == "HLE":
            sub = sub.sort_values(
                ["delta_L300_minus_L100_mean", "fitness_L300_mean", "old_locus_tag"],
                ascending=[True, True, True],
            )
        elif label == "LLE":
            sub = sub.sort_values(
                ["delta_L300_minus_L100_mean", "fitness_L100_mean", "old_locus_tag"],
                ascending=[False, True, True],
            )
        else:
            sub = sub.sort_values(
                ["fitness_absmax_two_light", "fitness_mean_two_light", "old_locus_tag"],
                ascending=[True, False, True],
            )
        chunks.append(sub)
    out = pd.concat(chunks, axis=0, ignore_index=True)
    out["row_order"] = np.arange(len(out))
    return out


def write_heatmap_source(sorted_df):
    cols = [
        "row_order",
        "old_locus_tag",
        "gene_id",
        "label_F2_mean_fourclass",
        "L100_F2_state",
        "L300_F2_state",
        "fitness_L100_mean",
        "fitness_L300_mean",
        "delta_L300_minus_L100_mean",
    ]
    available = [c for c in cols if c in sorted_df.columns]
    out = sorted_df[available].copy()
    out["essentiality_L100_display"] = -out["fitness_L100_mean"]
    out["essentiality_L300_display"] = -out["fitness_L300_mean"]
    out.to_csv(HEATMAP_SOURCE_OUT, index=False)


def draw_legend(ax, sorted_df):
    ax.set_axis_off()
    n_rows = len(sorted_df)
    ax.text(
        0.0, 0.98, "Dynamic category",
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=9.5, fontweight="bold", color="#111827",
    )
    y = 0.90
    for label in CLASS_ORDER:
        n = int((sorted_df["label_F2_mean_fourclass"] == label).sum())
        pct = 100 * n / n_rows
        ax.add_patch(mpatches.Rectangle(
            (0.0, y - 0.025), 0.055, 0.035,
            transform=ax.transAxes,
            facecolor=CLASS_META[label]["color"],
            edgecolor="none",
            clip_on=False,
        ))
        ax.text(
            0.075, y,
            f"{label}: {CLASS_META[label]['display']}\n"
            f"n={n}, {pct:.1f}%",
            transform=ax.transAxes,
            ha="left", va="center",
            fontsize=8.1, color="#111827", linespacing=1.15,
        )
        y -= 0.12

    ax.text(
        0.0, 0.18,
        "Classification uses gene-level mean fitness.\n"
        "Essential in a condition: F < -2.0.\n"
        "Rows with missing L100 or L300 are excluded.",
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=7.6, color="#4B5563",
        linespacing=1.25,
    )


def plot_heatmap(ecgem_df):
    valid = ecgem_df[ecgem_df["label_F2_mean_fourclass"].isin(CLASS_ORDER)].copy()
    sorted_df = sort_for_heatmap(valid)
    write_heatmap_source(sorted_df)

    heat = -sorted_df[[col for _, col in CONDITIONS]].to_numpy(dtype=float)
    label_to_int = {label: i for i, label in enumerate(CLASS_ORDER)}
    strip = sorted_df["label_F2_mean_fourclass"].map(label_to_int).to_numpy()[:, None]
    strip_cmap = ListedColormap([CLASS_META[label]["color"] for label in CLASS_ORDER])

    n_rows = len(sorted_df)
    fig_height = max(5.8, min(10.8, 2.2 + n_rows * 0.0105))
    fig = plt.figure(figsize=(6.8, fig_height))
    gs = GridSpec(
        1, 4,
        width_ratios=[0.10, 1.25, 0.12, 1.55],
        wspace=0.12,
        left=0.08,
        right=0.96,
        top=0.89,
        bottom=0.13,
    )
    ax_strip = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[0, 1])
    ax_cbar = fig.add_subplot(gs[0, 2])
    ax_leg = fig.add_subplot(gs[0, 3])

    ax_strip.imshow(strip, aspect="auto", interpolation="nearest", cmap=strip_cmap)
    ax_strip.set_xticks([])
    ax_strip.set_yticks([])
    for spine in ax_strip.spines.values():
        spine.set_visible(False)

    norm = TwoSlopeNorm(vmin=-2.0, vcenter=1.5, vmax=5.0)
    im = ax_heat.imshow(
        heat,
        aspect="auto",
        interpolation="nearest",
        cmap="RdYlBu_r",
        norm=norm,
    )
    ax_heat.set_xticks(np.arange(len(CONDITIONS)))
    ax_heat.set_xticklabels([label for label, _ in CONDITIONS])
    ax_heat.set_yticks([])
    ax_heat.set_xlabel("Light intensity condition")
    ax_heat.set_ylabel(f"{n_rows} genes ordered by F < -2.0 four-class label")
    ax_heat.set_xticks(np.arange(-0.5, len(CONDITIONS), 1), minor=True)
    ax_heat.grid(which="minor", axis="x", color="white", linewidth=1.1)
    ax_heat.tick_params(which="minor", bottom=False)
    for spine in ("top", "right"):
        ax_heat.spines[spine].set_visible(False)

    boundaries = [0]
    for label in CLASS_ORDER:
        boundaries.append(boundaries[-1] + int((sorted_df["label_F2_mean_fourclass"] == label).sum()))
    for boundary in boundaries[1:-1]:
        y = boundary - 0.5
        ax_heat.axhline(y=y, color="white", linewidth=2.0, zorder=4)
        ax_strip.axhline(y=y, color="white", linewidth=2.0, zorder=4)

    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.outline.set_linewidth(0.6)
    cbar.set_ticks([-2, 0, 1.5, 3, 5])
    cbar.ax.tick_params(width=0.6, length=2.4, pad=2)
    cbar.set_label("Gene essentiality\n(-CRISPRi fitness)", fontsize=8.4)

    draw_legend(ax_leg, sorted_df)
    fig.suptitle(
        "Yao 2020 CRISPRi four-class heatmap using F < -2.0",
        x=0.08, y=0.965, ha="left",
        fontsize=11, fontweight="bold", color="#111827",
    )
    fig.text(
        0.08, 0.925,
        "ecGEM-overlap genes with both L100 and L300 mean fitness values are shown.",
        ha="left", va="top",
        fontsize=8.1, color="#4B5563",
    )
    fig.text(
        0.08, 0.055,
        "Color follows the Fig. 3B convention: fitness is negated, so red indicates stronger depletion.",
        ha="left", va="bottom",
        fontsize=7.6, color="#4B5563",
    )

    for ext in ("pdf", "png"):
        fig.savefig(f"{HEATMAP_BASE}.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    all_df = classify_table(ALL_INPUT)
    ecgem_df = classify_table(ECGEM_INPUT)
    all_df.to_csv(ALL_OUT, index=False)
    ecgem_df.to_csv(ECGEM_OUT, index=False)
    summary = write_summary(all_df, ecgem_df)
    plot_heatmap(ecgem_df)

    print(f"Saved {ALL_OUT}")
    print(f"Saved {ECGEM_OUT}")
    print(f"Saved {SUMMARY_OUT}")
    print(f"Saved {HEATMAP_SOURCE_OUT}")
    print(f"Saved {HEATMAP_BASE}.png / .pdf")
    print(summary.to_string(index=False, formatters={
        "pct_of_total": "{:.2f}".format,
        "pct_of_valid_fourclass": "{:.2f}".format,
    }))


if __name__ == "__main__":
    main()
