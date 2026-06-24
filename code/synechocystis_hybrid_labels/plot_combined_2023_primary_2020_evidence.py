"""
Combine 2023 CRISPRi four-class labels with Yao 2020 CRISPRi evidence.

The 2023 data define the primary light-dependent classes. Yao 2020 is shown as
an independent evidence layer for the same genes under L100/L300, without
merging fitness values across studies.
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

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
YAO_DIR = os.path.join(BASE, "yao2020_crispri")
MIAO_CSV = os.path.join(BASE, "figures", "source_data", "fig3b_essentiality_heatmap.csv")
YAO_CSV = os.path.join(YAO_DIR, "yao2020_ecgem801_F2_mean_fourclass_labels.csv")

MERGED_CSV = os.path.join(YAO_DIR, "combined_2023_primary_2020_yao_evidence_merged.csv")
SUMMARY_CSV = os.path.join(YAO_DIR, "combined_2023_primary_2020_yao_evidence_summary.csv")
OUT_BASE = os.path.join(YAO_DIR, "combined_2023_primary_2020_yao_evidence_heatmap")

MIAO_CONDITIONS = [
    ("2023 LL", "fitness_HC, LL"),
    ("2023 IL", "fitness_HC, IL"),
    ("2023 HL", "fitness_HC, HL"),
]
YAO_CONDITIONS = [
    ("Yao L100", "fitness_L100_mean"),
    ("Yao L300", "fitness_L300_mean"),
]

MIAO_TO_SHORT = {
    "Constitutively essential": "LIE",
    "High-light essential": "HLE",
    "Low-light essential": "LLE",
    "Condition-neutral": "LINE",
}

CLASS_ORDER = [
    "Constitutively essential",
    "High-light essential",
    "Condition-neutral",
    "Low-light essential",
]
CLASS_COLORS = {
    "Constitutively essential": "#c0392b",
    "High-light essential": "#e67e22",
    "Low-light essential": "#27ae60",
    "Condition-neutral": "#2980b9",
}
CLASS_TITLES = {
    "Constitutively essential": "LIE",
    "High-light essential": "HLE",
    "Low-light essential": "LLE",
    "Condition-neutral": "LINE",
}

RELATION_ORDER = [
    "exact_same_class",
    "supports_depletion_not_specific",
    "partial_condition_depletion",
    "not_supported_or_conflict",
    "missing_2020_evidence",
]
RELATION_COLORS = {
    "exact_same_class": "#1f9d55",
    "supports_depletion_not_specific": "#8bc34a",
    "partial_condition_depletion": "#f4b942",
    "not_supported_or_conflict": "#d95f5f",
    "missing_2020_evidence": "#bdbdbd",
}
RELATION_LABELS = {
    "exact_same_class": "Exact same class",
    "supports_depletion_not_specific": "Supports depletion, not specificity",
    "partial_condition_depletion": "Partial condition depletion",
    "not_supported_or_conflict": "Not supported / conflict",
    "missing_2020_evidence": "Missing 2020 evidence",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.8,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})


def classify_relation(row):
    primary = row["miao_label_short"]
    yao = row.get("label_F2_mean_fourclass")
    if pd.isna(yao) or yao == "MISSING":
        return "missing_2020_evidence"
    if primary == yao:
        return "exact_same_class"
    if primary in {"LIE", "HLE", "LLE"} and yao == "LIE":
        return "supports_depletion_not_specific"
    if primary == "LIE" and yao in {"HLE", "LLE"}:
        return "partial_condition_depletion"
    if primary in {"HLE", "LLE"} and yao in {"HLE", "LLE"}:
        return "not_supported_or_conflict"
    if primary in {"HLE", "LLE"} and yao == "LINE":
        return "not_supported_or_conflict"
    if primary == "LINE" and yao in {"LIE", "HLE", "LLE"}:
        return "not_supported_or_conflict"
    return "not_supported_or_conflict"


def load_and_merge():
    miao = pd.read_csv(MIAO_CSV)
    yao = pd.read_csv(YAO_CSV)

    miao = miao.copy()
    miao["miao_label_short"] = miao["dynamic_category"].map(MIAO_TO_SHORT)
    miao["miao_row_category"] = pd.Categorical(miao["dynamic_category"], CLASS_ORDER, ordered=True)

    yao_cols = [
        "gene_id",
        "old_locus_tag",
        "refseq_name",
        "fitness_L100_mean",
        "fitness_L300_mean",
        "delta_L300_minus_L100_mean",
        "label_F2_mean_fourclass",
        "L100_F2_state",
        "L300_F2_state",
        "is_valid_F2_fourclass",
    ]
    yao_cols = [c for c in yao_cols if c in yao.columns]
    merged = miao.merge(yao[yao_cols], on="gene_id", how="left", suffixes=("_miao", "_yao"))
    merged["yao_has_gene"] = merged["label_F2_mean_fourclass"].notna()
    merged["evidence_relation"] = merged.apply(classify_relation, axis=1)

    chunks = []
    for cat in CLASS_ORDER:
        sub = merged[merged["dynamic_category"] == cat].copy()
        if cat == "Constitutively essential":
            sub = sub.sort_values(["mean_fitness", "hl_ll_diff", "gene_id"], ascending=[True, True, True])
        elif cat == "High-light essential":
            sub = sub.sort_values(["hl_ll_diff", "fitness_HC, HL", "gene_id"], ascending=[True, True, True])
        elif cat == "Low-light essential":
            sub = sub.sort_values(["hl_ll_diff", "fitness_HC, LL", "gene_id"], ascending=[False, True, True])
        else:
            sub = sub.assign(_absmax=sub[[c for _, c in MIAO_CONDITIONS]].abs().max(axis=1))
            sub = sub.sort_values(["_absmax", "mean_fitness", "gene_id"], ascending=[True, False, True])
        chunks.append(sub)

    ordered = pd.concat(chunks, ignore_index=True)
    ordered["row_order"] = np.arange(len(ordered))
    return ordered


def write_outputs(df):
    out = df.copy()
    out.to_csv(MERGED_CSV, index=False)

    crosstab = pd.crosstab(
        out["miao_label_short"],
        out["label_F2_mean_fourclass"].fillna("NO_YAO_MATCH"),
        dropna=False,
    )
    relation = pd.crosstab(out["miao_label_short"], out["evidence_relation"], dropna=False)
    summary_rows = []
    for primary in ["LIE", "HLE", "LLE", "LINE"]:
        sub = out[out["miao_label_short"] == primary]
        row = {
            "primary_2023_label": primary,
            "n_2023": len(sub),
            "n_with_yao_gene": int(sub["yao_has_gene"].sum()),
        }
        for label in ["LIE", "HLE", "LLE", "LINE", "MISSING"]:
            row[f"yao_{label}"] = int((sub["label_F2_mean_fourclass"] == label).sum())
        row["yao_NO_MATCH"] = int(sub["label_F2_mean_fourclass"].isna().sum())
        for rel in RELATION_ORDER:
            row[f"relation_{rel}"] = int((sub["evidence_relation"] == rel).sum())
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SUMMARY_CSV, index=False)
    return crosstab, relation, summary


def draw_strip(ax, values, categories, colors):
    cat_to_int = {cat: i for i, cat in enumerate(categories)}
    strip = pd.Series(values).map(cat_to_int).to_numpy()[:, None]
    cmap = ListedColormap([colors[cat] for cat in categories])
    ax.imshow(strip, aspect="auto", interpolation="nearest", cmap=cmap)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_heatmap(ax, mat, xlabels, title):
    cmap = plt.get_cmap("RdYlBu_r").copy()
    cmap.set_bad("#eeeeee")
    masked = np.ma.masked_invalid(mat)
    norm = TwoSlopeNorm(vmin=-2.0, vcenter=1.5, vmax=5.0)
    im = ax.imshow(masked, aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)
    ax.set_xticks(np.arange(len(xlabels)))
    ax.set_xticklabels(xlabels, rotation=0)
    ax.set_yticks([])
    ax.set_title(title, loc="left", pad=4)
    ax.set_xticks(np.arange(-0.5, len(xlabels), 1), minor=True)
    ax.grid(which="minor", axis="x", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    return im


def add_boundaries(ax_list, df):
    boundaries = [0]
    for cat in CLASS_ORDER:
        boundaries.append(boundaries[-1] + int((df["dynamic_category"] == cat).sum()))
    for ax in ax_list:
        for boundary in boundaries[1:-1]:
            ax.axhline(boundary - 0.5, color="white", linewidth=2.0, zorder=4)


def draw_legend(ax, df, summary):
    ax.set_axis_off()
    ax.text(
        0.0, 0.98, "2023 primary labels",
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=9.3, fontweight="bold", color="#111827",
    )
    y = 0.91
    for cat in CLASS_ORDER:
        short = CLASS_TITLES[cat]
        n = int((df["dynamic_category"] == cat).sum())
        ax.add_patch(mpatches.Rectangle(
            (0.0, y - 0.022), 0.050, 0.032,
            transform=ax.transAxes,
            facecolor=CLASS_COLORS[cat],
            edgecolor="none",
            clip_on=False,
        ))
        ax.text(
            0.065, y, f"{short}: {cat} (n={n})",
            transform=ax.transAxes,
            ha="left", va="center",
            fontsize=7.8, color="#111827",
        )
        y -= 0.085

    y -= 0.035
    ax.text(
        0.0, y, "2020 evidence relation",
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=9.3, fontweight="bold", color="#111827",
    )
    y -= 0.07
    for rel in RELATION_ORDER:
        n = int((df["evidence_relation"] == rel).sum())
        ax.add_patch(mpatches.Rectangle(
            (0.0, y - 0.022), 0.050, 0.032,
            transform=ax.transAxes,
            facecolor=RELATION_COLORS[rel],
            edgecolor="none",
            clip_on=False,
        ))
        ax.text(
            0.065, y, f"{RELATION_LABELS[rel]} (n={n})",
            transform=ax.transAxes,
            ha="left", va="center",
            fontsize=7.55, color="#111827",
        )
        y -= 0.075

    lle_row = summary[summary["primary_2023_label"] == "LLE"].iloc[0]
    ax.text(
        0.0, 0.10,
        "2023 labels define the row groups. Yao 2020 is shown only as an\n"
        "independent depletion layer because its fitness scale and light regime\n"
        "are not directly interchangeable with the 2023 screen.\n\n"
        f"Among 2023 LLE genes (n={int(lle_row['n_2023'])}), Yao F<-2 calls: "
        f"LIE={int(lle_row['yao_LIE'])}, HLE={int(lle_row['yao_HLE'])}, "
        f"LLE={int(lle_row['yao_LLE'])}, LINE={int(lle_row['yao_LINE'])}.",
        transform=ax.transAxes,
        ha="left", va="bottom",
        fontsize=7.35, color="#4B5563",
        linespacing=1.22,
    )


def plot(df, summary):
    miao_mat = -df[[c for _, c in MIAO_CONDITIONS]].to_numpy(dtype=float)
    yao_mat = -df[[c for _, c in YAO_CONDITIONS]].to_numpy(dtype=float)

    fig = plt.figure(figsize=(8.2, 7.0))
    gs = GridSpec(
        1, 7,
        width_ratios=[0.10, 1.28, 0.12, 0.88, 0.10, 0.12, 1.95],
        wspace=0.16,
        left=0.07,
        right=0.965,
        top=0.88,
        bottom=0.12,
    )
    ax_class = fig.add_subplot(gs[0, 0])
    ax_miao = fig.add_subplot(gs[0, 1])
    ax_cbar = fig.add_subplot(gs[0, 2])
    ax_yao = fig.add_subplot(gs[0, 3])
    ax_rel = fig.add_subplot(gs[0, 4])
    ax_gap = fig.add_subplot(gs[0, 5])
    ax_leg = fig.add_subplot(gs[0, 6])
    ax_gap.set_axis_off()

    draw_strip(ax_class, df["dynamic_category"], CLASS_ORDER, CLASS_COLORS)
    im = draw_heatmap(ax_miao, miao_mat, [x for x, _ in MIAO_CONDITIONS], "2023 primary CRISPRi")
    draw_heatmap(ax_yao, yao_mat, [x for x, _ in YAO_CONDITIONS], "Yao 2020 evidence")
    draw_strip(ax_rel, df["evidence_relation"], RELATION_ORDER, RELATION_COLORS)
    add_boundaries([ax_class, ax_miao, ax_yao, ax_rel], df)

    ax_miao.set_ylabel(f"{len(df)} genes ordered by 2023 class")
    ax_class.set_title("Class", fontsize=8.2, pad=4)
    ax_rel.set_title("Evidence", fontsize=8.2, pad=4)

    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.outline.set_linewidth(0.6)
    cbar.set_ticks([-2, 0, 1.5, 3, 5])
    cbar.ax.tick_params(width=0.6, length=2.4, pad=2)
    cbar.set_label("Gene essentiality\n(-CRISPRi fitness)", fontsize=8.1)

    draw_legend(ax_leg, df, summary)

    fig.suptitle(
        "2023 light-dependent CRISPRi classes with Yao 2020 depletion evidence",
        x=0.07, y=0.965, ha="left",
        fontsize=11.2, fontweight="bold", color="#111827",
    )
    fig.text(
        0.07, 0.925,
        "Rows are defined by the 2023 four-class labels; Yao 2020 L100/L300 fitness is shown as an independent evidence layer.",
        ha="left", va="top",
        fontsize=8.2, color="#4B5563",
    )
    fig.text(
        0.07, 0.055,
        "Color convention follows Fig. 3B: fitness is negated, so red indicates stronger depletion. Gray cells indicate missing Yao 2020 values.",
        ha="left", va="bottom",
        fontsize=7.6, color="#4B5563",
    )

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT_BASE}.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    df = load_and_merge()
    crosstab, relation, summary = write_outputs(df)
    plot(df, summary)

    print(f"Saved {MERGED_CSV}")
    print(f"Saved {SUMMARY_CSV}")
    print(f"Saved {OUT_BASE}.png / .pdf")
    print("\n2023 primary x Yao F<-2 label:")
    print(crosstab.to_string())
    print("\nEvidence relation:")
    print(relation.to_string())
    print("\nSummary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
