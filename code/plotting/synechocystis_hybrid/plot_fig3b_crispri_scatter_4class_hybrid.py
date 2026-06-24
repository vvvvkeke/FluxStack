"""
Hybrid Figure 3B CRISPRi scatter plot.

Each panel shows Low Light versus High Light CRISPRi fitness for one
Hybrid 4-class label. The Hybrid labels use the threshold_m1p5 label set.
"""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = Path("/home/huangjiesheng/flux_sampling/Synechocystis sp")
LABEL_CSV = BASE / "yao2020_crispri" / "hybrid_threshold_m1p5_fluxstack_labels.csv"
OUT_DIR = BASE / "figures" / "biology_analysis"
SOURCE_DIR = BASE / "figures" / "source_data"
PRISM_DIR = BASE / "4class" / "image" / "prism"

for path in (OUT_DIR, SOURCE_DIR, PRISM_DIR):
    path.mkdir(parents=True, exist_ok=True)

CLASS_ORDER = ["LIE", "LLE", "HLE", "LINE"]
CLASS_META = {
    "LIE": {
        "title": "Light-independent essential (LIE)",
        "color": "#cac6e8",
    },
    "LLE": {
        "title": "Low-light essential (LLE)",
        "color": "#9dc4eb",
    },
    "HLE": {
        "title": "High-light essential (HLE)",
        "color": "#92a7e6",
    },
    "LINE": {
        "title": "Light-independent non-essential (LINE)",
        "color": "#afe3ee",
    },
}

SOURCE_DISPLAY = {
    "2023_LL_HL": "2023 LL/HL",
    "2020_L100_L300": "Yao 2020 L100/L300",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.linewidth": 0.8,
})


def load_hybrid_labels() -> pd.DataFrame:
    df = pd.read_csv(LABEL_CSV)
    required = {
        "gene_id",
        "refseq_old_locus_tag",
        "threshold_class_short",
        "threshold_label_source",
        "plot_low_fitness",
        "plot_high_fitness",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in {LABEL_CSV}: {missing}")

    df = df[df["threshold_class_short"].isin(CLASS_ORDER)].copy()
    df["fitness_low_light"] = pd.to_numeric(df["plot_low_fitness"], errors="coerce")
    df["fitness_high_light"] = pd.to_numeric(df["plot_high_fitness"], errors="coerce")
    df = df.dropna(subset=["fitness_low_light", "fitness_high_light"]).copy()
    df["fitness_hl_minus_ll"] = df["fitness_high_light"] - df["fitness_low_light"]
    df["threshold_class_short"] = pd.Categorical(
        df["threshold_class_short"], categories=CLASS_ORDER, ordered=True
    )
    df = df.sort_values(
        ["threshold_class_short", "fitness_hl_minus_ll", "gene_id"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    return df


def export_source_tables(df: pd.DataFrame) -> None:
    keep_cols = [
        "gene_id",
        "refseq_old_locus_tag",
        "old_locus_tag",
        "threshold_class_short",
        "category_short",
        "threshold_class_long",
        "threshold_label_source",
        "plot_low_source_condition",
        "plot_high_source_condition",
        "fitness_low_light",
        "fitness_high_light",
        "fitness_hl_minus_ll",
        "threshold_LL_state",
        "threshold_HL_state",
        "threshold_pattern_raw_LL_to_HL",
    ]
    keep_cols = [col for col in keep_cols if col in df.columns]
    source = df[keep_cols].copy()
    source.rename(
        columns={
            "threshold_class_short": "hybrid_crispri_class",
            "threshold_label_source": "hybrid_label_source",
        },
        inplace=True,
    )
    source.to_csv(SOURCE_DIR / "fig3b_crispri_scatter_4class_hybrid.csv", index=False)

    wide = source.copy()
    wide.to_csv(PRISM_DIR / "hybrid_crispri_scatter_4class_source_wide.csv", index=False)

    low = source.copy()
    low["condition"] = "Low Light"
    low["fitness"] = low["fitness_low_light"]
    high = source.copy()
    high["condition"] = "High Light"
    high["fitness"] = high["fitness_high_light"]
    long = pd.concat([low, high], ignore_index=True)
    long = long[
        [
            "gene_id",
            "refseq_old_locus_tag",
            "hybrid_crispri_class",
            "hybrid_label_source",
            "condition",
            "fitness",
        ]
    ]
    long.to_csv(PRISM_DIR / "hybrid_crispri_scatter_4class_source_long.csv", index=False)

    summary_rows = []
    for klass in CLASS_ORDER:
        sub = df[df["threshold_class_short"] == klass]
        summary_rows.append({
            "hybrid_crispri_class": klass,
            "n": len(sub),
            "fitness_low_light_mean": sub["fitness_low_light"].mean(),
            "fitness_low_light_sd": sub["fitness_low_light"].std(ddof=1),
            "fitness_high_light_mean": sub["fitness_high_light"].mean(),
            "fitness_high_light_sd": sub["fitness_high_light"].std(ddof=1),
            "fitness_hl_minus_ll_mean": sub["fitness_hl_minus_ll"].mean(),
            "fitness_hl_minus_ll_sd": sub["fitness_hl_minus_ll"].std(ddof=1),
            "n_2023_LL_HL": int((sub["threshold_label_source"] == "2023_LL_HL").sum()),
            "n_2020_L100_L300": int((sub["threshold_label_source"] == "2020_L100_L300").sum()),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(PRISM_DIR / "hybrid_crispri_scatter_4class_summary.csv", index=False)

    legend = pd.DataFrame(
        [
            {
                "hybrid_crispri_class": klass,
                "display_name": CLASS_META[klass]["title"],
                "color_hex": CLASS_META[klass]["color"],
                "n": int((df["threshold_class_short"] == klass).sum()),
            }
            for klass in CLASS_ORDER
        ]
    )
    legend.to_csv(PRISM_DIR / "hybrid_crispri_scatter_4class_color_legend.csv", index=False)


def draw_panel(ax, sub: pd.DataFrame, klass: str) -> None:
    color = CLASS_META[klass]["color"]
    ax.scatter(
        sub["fitness_low_light"],
        sub["fitness_high_light"],
        s=30,
        color=color,
        alpha=0.68,
        edgecolors="white",
        linewidths=0.45,
        zorder=3,
    )

    ax.plot([-8, 6], [-8, 6], color="#9CA3AF", linestyle="--", linewidth=1.0, zorder=1)

    for threshold, line_color, width in [
        (-1.5, "#6B7280", 0.75),
        (-2.5, "#D1D5DB", 0.65),
    ]:
        ax.axhline(threshold, color=line_color, linewidth=width, linestyle=":", zorder=0)
        ax.axvline(threshold, color=line_color, linewidth=width, linestyle=":", zorder=0)

    ax.axhline(0, color="#E5E7EB", linewidth=0.6, zorder=0)
    ax.axvline(0, color="#E5E7EB", linewidth=0.6, zorder=0)

    mean_diff = sub["fitness_hl_minus_ll"].mean()
    ax.set_title(
        f"{CLASS_META[klass]['title']}\n(n={len(sub)}, mean HL-LL = {mean_diff:+.2f})",
        color=color,
        fontweight="bold",
        pad=7,
    )
    ax.set_xlim(-8, 6)
    ax.set_ylim(-8, 6)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.tick_params(length=3, width=0.7, color="#6B7280")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#4B5563")
        ax.spines[spine].set_linewidth(0.8)


def plot(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 9.4), sharex=True, sharey=True)

    for ax, klass in zip(axes.flat, CLASS_ORDER):
        sub = df[df["threshold_class_short"] == klass]
        draw_panel(ax, sub, klass)

    fig.text(
        0.5,
        0.025,
        "CRISPRi fitness at Low Light",
        ha="center",
        va="center",
        fontsize=12,
    )
    fig.text(
        0.025,
        0.5,
        "CRISPRi fitness at High Light",
        ha="center",
        va="center",
        rotation=90,
        fontsize=12,
    )

    source_counts = df["threshold_label_source"].value_counts().to_dict()
    source_note = ", ".join(
        f"{SOURCE_DISPLAY.get(source, source)} n={source_counts[source]}"
        for source in sorted(source_counts)
    )
    threshold_handle = Line2D([0], [0], color="#6B7280", linestyle=":", linewidth=0.9)
    diagonal_handle = Line2D([0], [0], color="#9CA3AF", linestyle="--", linewidth=1.0)
    fig.legend(
        [diagonal_handle, threshold_handle],
        ["No light dependence", "Classification threshold F = -1.5"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.938),
        ncol=2,
        frameon=False,
        handlelength=2.8,
    )
    fig.suptitle(
        "Hybrid CRISPRi fitness landscape by 4-class label\n"
        f"AMB genes excluded; {source_note}",
        fontsize=12,
        y=0.99,
    )
    fig.tight_layout(rect=[0.055, 0.055, 1.0, 0.90])

    for stem in ("fig3b_crispri_scatter_4class", "fig3b_crispri_scatter_4class_hybrid"):
        for ext in ("pdf", "png"):
            fig.savefig(OUT_DIR / f"{stem}.{ext}")
    plt.close(fig)


def main() -> None:
    df = load_hybrid_labels()
    export_source_tables(df)
    plot(df)

    counts = df["threshold_class_short"].value_counts().reindex(CLASS_ORDER).astype(int)
    print("Saved Hybrid CRISPRi scatter plots")
    print(f"Input: {LABEL_CSV}")
    print(f"Main PNG/PDF stem: {OUT_DIR / 'fig3b_crispri_scatter_4class'}")
    print(f"Hybrid PNG/PDF stem: {OUT_DIR / 'fig3b_crispri_scatter_4class_hybrid'}")
    print(counts.to_string())


if __name__ == "__main__":
    main()
