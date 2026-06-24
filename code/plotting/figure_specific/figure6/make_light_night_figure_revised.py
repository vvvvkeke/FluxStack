#!/usr/bin/env python3
"""
Revised light/night biology figure.

This version removes the artificial photon_factor=0.6 timecourse and uses only
real genes from the four-class CRISPRi data set plus their annotation features.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


ROOT = Path("/home/huangjiesheng/flux_sampling")
OUT_DIR = ROOT / "Synechocystis sp" / "light_night"
LABEL_PATH = (
    ROOT
    / "Synechocystis sp"
    / "4class"
    / "image"
    / "fig4_style_panel_a_labels.csv"
)
ANNOTATION_PATH = ROOT / "data" / "synechocystis_crispri_full" / "syn_323_annotation.npz"

CLASS_ORDER = ["LIE", "HLE", "LLE", "LINE"]
CLASS_NAMES = {
    "LIE": "Shared essential",
    "HLE": "High-light essential",
    "LLE": "Low-light essential",
    "LINE": "Non-essential",
}
CLASS_COLORS = {
    "LIE": "#C62828",
    "HLE": "#EF8A0C",
    "LLE": "#1565C0",
    "LINE": "#4D7C2F",
}


def load_light_data() -> pd.DataFrame:
    df = pd.read_csv(LABEL_PATH)
    high_col = "fitness_HC, HL"
    low_cols = [c for c in df.columns if c.startswith("fitness_") and ", LL" in c]
    if high_col not in df.columns or not low_cols:
        raise ValueError("Cannot find high-light or low-light fitness columns.")

    df["high_light_fitness"] = df[high_col]
    df["low_light_fitness"] = df[low_cols].mean(axis=1)
    df["high_light_defect"] = (-df["high_light_fitness"]).clip(lower=0)
    df["low_light_defect"] = (-df["low_light_fitness"]).clip(lower=0)
    df["condition_specificity"] = df["high_light_defect"] - df["low_light_defect"]
    return df


def select_representatives(df: pd.DataFrame) -> pd.DataFrame:
    reps = []
    for cls in CLASS_ORDER:
        sub = df[df["class"] == cls].copy()
        if cls == "HLE":
            sub = sub.sort_values("condition_specificity", ascending=False)
        elif cls == "LLE":
            sub = sub.sort_values("condition_specificity", ascending=True)
        elif cls == "LIE":
            sub["score"] = sub[["high_light_defect", "low_light_defect"]].min(axis=1)
            sub = sub.sort_values("score", ascending=False)
        else:
            sub["score"] = sub[["high_light_defect", "low_light_defect"]].max(axis=1)
            sub = sub.sort_values(["score", "gene_id"])
        reps.append(sub.iloc[0])
    reps = pd.DataFrame(reps).copy()
    reps["display_class"] = reps["class"].map(CLASS_NAMES)
    return reps


def build_annotation_enrichment(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    z = np.load(ANNOTATION_PATH, allow_pickle=True)
    ann = pd.DataFrame(z["X"], columns=z["feat_names"])
    ann.insert(0, "gene_id", z["gene_order"])
    merged = df[["gene_id", "class"]].merge(ann, on="gene_id", how="inner")

    feature_cols = [
        c
        for c in ann.columns
        if c.startswith(("kw_", "path_"))
    ]
    rows = []
    for feature in feature_cols:
        values = merged[feature].astype(float)
        for cls in CLASS_ORDER:
            in_class = merged["class"] == cls
            class_mean = values[in_class].mean()
            other_mean = values[~in_class].mean()
            rows.append(
                {
                    "feature": feature,
                    "class": cls,
                    "class_mean": class_mean,
                    "other_mean": other_mean,
                    "enrichment": class_mean - other_mean,
                }
            )
    enrich = pd.DataFrame(rows)

    selected = (
        enrich.assign(abs_enrichment=lambda x: x["enrichment"].abs())
        .sort_values("abs_enrichment", ascending=False)
        .drop_duplicates("feature")
        .head(12)["feature"]
        .tolist()
    )
    heat = (
        enrich[enrich["feature"].isin(selected)]
        .pivot(index="feature", columns="class", values="enrichment")
        .reindex(selected)
        .reindex(columns=CLASS_ORDER)
    )
    return enrich, heat


def clean_feature_name(name: str) -> str:
    return (
        name.replace("kw_LL_", "LL ")
        .replace("kw_HL_", "HL ")
        .replace("path_", "")
        .replace("_", " ")
    )


def plot_figure(df: pd.DataFrame, reps: pd.DataFrame, heat: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(15.8, 6.2))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.05, 1.15], wspace=0.36)
    ax_scatter = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[0, 1])
    ax_reps = fig.add_subplot(gs[0, 2])

    # A: phenotype space.
    for cls in CLASS_ORDER:
        sub = df[df["class"] == cls]
        ax_scatter.scatter(
            sub["high_light_defect"],
            sub["low_light_defect"],
            s=34,
            alpha=0.78,
            c=CLASS_COLORS[cls],
            edgecolor="white",
            linewidth=0.45,
            label=f"{CLASS_NAMES[cls]} (n={len(sub)})",
        )
    max_xy = max(df["high_light_defect"].max(), df["low_light_defect"].max()) * 1.07
    ax_scatter.plot([0, max_xy], [0, max_xy], color="#606060", lw=1.0, ls="--")
    ax_scatter.axvline(1.0, color="#A0A0A0", lw=0.8, ls=":")
    ax_scatter.axhline(1.0, color="#A0A0A0", lw=0.8, ls=":")
    ax_scatter.set_xlim(-0.15, max_xy)
    ax_scatter.set_ylim(-0.15, max_xy)
    ax_scatter.set_xlabel("High-light fitness defect")
    ax_scatter.set_ylabel("Low-light fitness defect")
    ax_scatter.set_title("A  Light-dependent CRISPRi phenotypes", loc="left", weight="bold")
    ax_scatter.legend(frameon=False, fontsize=8, loc="upper left")

    # B: annotation enrichment.
    data = heat.to_numpy(dtype=float)
    vmax = np.nanmax(np.abs(data))
    im = ax_heat.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax_heat.set_xticks(np.arange(len(CLASS_ORDER)))
    ax_heat.set_xticklabels(CLASS_ORDER, fontsize=9)
    ax_heat.set_yticks(np.arange(len(heat.index)))
    ax_heat.set_yticklabels([clean_feature_name(x) for x in heat.index], fontsize=8)
    ax_heat.set_title("B  Functional features enriched by class", loc="left", weight="bold")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            ax_heat.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7)
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.03)
    cbar.set_label("Mean feature enrichment", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    # C: representative real genes from the data set.
    x = np.arange(len(reps))
    width = 0.35
    ax_reps.bar(
        x - width / 2,
        reps["high_light_defect"],
        width=width,
        color="#F3B43F",
        edgecolor="#4F4F4F",
        linewidth=0.6,
        label="High light",
    )
    ax_reps.bar(
        x + width / 2,
        reps["low_light_defect"],
        width=width,
        color="#4E79A7",
        edgecolor="#4F4F4F",
        linewidth=0.6,
        label="Low light mean",
    )
    for i, (_, row) in enumerate(reps.iterrows()):
        ax_reps.text(
            i,
            max(row["high_light_defect"], row["low_light_defect"]) + 0.25,
            row["class"],
            color=CLASS_COLORS[row["class"]],
            ha="center",
            va="bottom",
            fontsize=9,
            weight="bold",
        )
    ax_reps.axhline(1.0, color="#A0A0A0", lw=0.8, ls=":")
    ax_reps.set_xticks(x)
    ax_reps.set_xticklabels(reps["gene_id"], rotation=25, ha="right", fontsize=8)
    ax_reps.set_ylabel("Fitness defect from real CRISPRi data")
    ax_reps.set_title("C  Representative real gene perturbations", loc="left", weight="bold")
    ax_reps.legend(frameon=False, fontsize=8)

    for ax in [ax_scatter, ax_reps]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#E0E0E0", lw=0.6, alpha=0.7)

    fig.suptitle(
        "Four-class essentiality is supported by light-dependent phenotypes and function",
        fontsize=14,
        weight="bold",
        y=1.03,
    )
    return fig


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_light_data()
    reps = select_representatives(df)
    enrich, heat = build_annotation_enrichment(df)

    df.to_csv(OUT_DIR / "revised_light_night_all_genes.csv", index=False)
    reps.to_csv(OUT_DIR / "revised_light_night_representative_genes.csv", index=False)
    enrich.to_csv(OUT_DIR / "revised_functional_enrichment_all.csv", index=False)
    heat.to_csv(OUT_DIR / "revised_functional_enrichment_heatmap.csv")

    fig = plot_figure(df, reps, heat)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT_DIR / f"revised_light_night_four_class_biology.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved revised outputs to {OUT_DIR}")
    print("Representative genes:")
    print(
        reps[
            [
                "gene_id",
                "class",
                "high_light_defect",
                "low_light_defect",
                "condition_specificity",
            ]
        ].to_string(index=False)
    )
    print("\\nSelected functional features:")
    print(heat.to_string())


if __name__ == "__main__":
    main()
