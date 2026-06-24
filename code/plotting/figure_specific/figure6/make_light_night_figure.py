#!/usr/bin/env python3
"""
Create an intuitive light/night biology figure for the FluxStack 4-class task.

The figure connects four essentiality labels to measured high-light and
low-light CRISPRi fitness defects, then keeps the existing WT vs light-impaired
diel timecourse as mechanistic context.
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
DIEL_DIR = ROOT / "Synechocystis sp" / "diel_analysis"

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

    out = df.copy()
    out["high_light_fitness"] = out[high_col]
    out["low_light_fitness"] = out[low_cols].mean(axis=1)
    out["high_light_defect"] = (-out["high_light_fitness"]).clip(lower=0)
    out["low_light_defect"] = (-out["low_light_fitness"]).clip(lower=0)
    out["condition_specificity"] = out["high_light_defect"] - out["low_light_defect"]
    return out


def select_representatives(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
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
            sub = sub.sort_values(["score", "gene_id"], ascending=True)
        rows.append(sub.iloc[0])
    reps = pd.DataFrame(rows).copy()
    reps["display_class"] = reps["class"].map(CLASS_NAMES)
    return reps


def class_summary(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for cls in CLASS_ORDER:
        sub = df[df["class"] == cls]
        records.append(
            {
                "class": cls,
                "display_class": CLASS_NAMES[cls],
                "n_genes": len(sub),
                "median_high_light_defect": sub["high_light_defect"].median(),
                "median_low_light_defect": sub["low_light_defect"].median(),
                "median_condition_specificity": sub["condition_specificity"].median(),
            }
        )
    return pd.DataFrame(records)


def add_diel_shading(ax, t_max: float) -> None:
    t = 0.0
    while t < t_max:
        ax.axvspan(t, min(t + 12, t_max), color="#FFF2C6", alpha=0.55, lw=0)
        ax.axvspan(t + 12, min(t + 24, t_max), color="#DCE5EF", alpha=0.6, lw=0)
        t += 24


def plot_figure(df: pd.DataFrame, reps: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(15.5, 8.2))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.15, 1.0, 1.25], wspace=0.35, hspace=0.38)

    ax_scatter = fig.add_subplot(gs[:, 0])
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_delta = fig.add_subplot(gs[1, 1])
    ax_time = fig.add_subplot(gs[:, 2])

    # Panel A: all genes in high/low defect space.
    for cls in CLASS_ORDER:
        sub = df[df["class"] == cls]
        ax_scatter.scatter(
            sub["high_light_defect"],
            sub["low_light_defect"],
            s=36,
            alpha=0.78,
            c=CLASS_COLORS[cls],
            edgecolor="white",
            linewidth=0.45,
            label=f"{CLASS_NAMES[cls]} (n={len(sub)})",
        )
    max_xy = max(df["high_light_defect"].max(), df["low_light_defect"].max()) * 1.07
    ax_scatter.plot([0, max_xy], [0, max_xy], color="#606060", lw=1.1, ls="--")
    ax_scatter.axvline(1.0, color="#9E9E9E", lw=0.9, ls=":")
    ax_scatter.axhline(1.0, color="#9E9E9E", lw=0.9, ls=":")
    ax_scatter.set_xlim(-0.15, max_xy)
    ax_scatter.set_ylim(-0.15, max_xy)
    ax_scatter.set_xlabel("High-light fitness defect")
    ax_scatter.set_ylabel("Low-light fitness defect")
    ax_scatter.set_title("A  Four-class labels reflect light-dependent defects", loc="left", weight="bold")
    ax_scatter.legend(frameon=False, fontsize=8, loc="upper left")

    # Panel B: representative genes.
    x = np.arange(len(reps))
    width = 0.36
    ax_bar.bar(
        x - width / 2,
        reps["high_light_defect"],
        width=width,
        color="#F3B43F",
        edgecolor="#4F4F4F",
        linewidth=0.6,
        label="High light",
    )
    ax_bar.bar(
        x + width / 2,
        reps["low_light_defect"],
        width=width,
        color="#4E79A7",
        edgecolor="#4F4F4F",
        linewidth=0.6,
        label="Low light",
    )
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(reps["gene_id"], rotation=25, ha="right", fontsize=8)
    for i, cls in enumerate(reps["class"]):
        ax_bar.text(i, ax_bar.get_ylim()[1] * 0.96, cls, ha="center", va="top", color=CLASS_COLORS[cls], weight="bold")
    ax_bar.set_ylabel("Fitness defect")
    ax_bar.set_title("B  Representative genes", loc="left", weight="bold")
    ax_bar.legend(frameon=False, fontsize=8)

    # Panel C: high minus low specificity.
    spec = reps["condition_specificity"].to_numpy()
    ax_delta.barh(
        np.arange(len(reps)),
        spec,
        color=[CLASS_COLORS[c] for c in reps["class"]],
        edgecolor="#4F4F4F",
        linewidth=0.6,
    )
    ax_delta.axvline(0, color="#333333", lw=1)
    ax_delta.set_yticks(np.arange(len(reps)))
    ax_delta.set_yticklabels([f"{g} ({c})" for g, c in zip(reps["gene_id"], reps["class"])], fontsize=8)
    ax_delta.set_xlabel("High defect - low defect")
    ax_delta.set_title("C  Direction of light dependence", loc="left", weight="bold")

    # Panel D: WT vs light-impaired diel timecourse.
    wt = pd.read_csv(DIEL_DIR / "dfba_timecourse_wt.csv")
    mut = pd.read_csv(DIEL_DIR / "dfba_timecourse_mut.csv")
    add_diel_shading(ax_time, wt["time"].max())
    ax_time.plot(wt["time"], wt["biomass"], color="#2E7D32", lw=2.4, label="WT biomass")
    ax_time.plot(mut["time"], mut["biomass"], color="#C62828", lw=2.4, label="Light-impaired KO biomass")
    ax_time.set_xlabel("Time (h)")
    ax_time.set_ylabel("Biomass (gDW/L)")
    ax_time.set_title("D  Diel growth context", loc="left", weight="bold")
    ax_time.set_xlim(0, wt["time"].max())
    ax_time.set_xticks(np.arange(0, wt["time"].max() + 1, 12))
    ax_time.legend(frameon=False, fontsize=9, loc="upper left")
    for t, label in [(6, "Day"), (18, "Night"), (30, "Day"), (42, "Night"), (54, "Day"), (66, "Night")]:
        ax_time.text(t, ax_time.get_ylim()[1] * 0.96, label, ha="center", va="top", fontsize=8, color="#4F4F4F")
    wt_final = wt["biomass"].iloc[-1]
    mut_final = mut["biomass"].iloc[-1]
    reduction = (1 - mut_final / wt_final) * 100
    ax_time.text(
        0.98,
        0.05,
        f"72 h biomass reduction: {reduction:.1f}%",
        ha="right",
        va="bottom",
        transform=ax_time.transAxes,
        fontsize=9,
        color="#C62828",
        weight="bold",
    )

    for ax in [ax_scatter, ax_bar, ax_delta, ax_time]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#E0E0E0", lw=0.6, alpha=0.7)

    fig.suptitle(
        "Light/night biology supports condition-dependent essentiality",
        fontsize=15,
        weight="bold",
        y=0.995,
    )
    return fig


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_light_data()
    reps = select_representatives(df)
    summary = class_summary(df)

    df.to_csv(OUT_DIR / "light_night_all_genes.csv", index=False)
    reps.to_csv(OUT_DIR / "light_night_representative_genes.csv", index=False)
    summary.to_csv(OUT_DIR / "light_night_class_summary.csv", index=False)

    fig = plot_figure(df, reps)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT_DIR / f"light_night_four_class_biology.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved outputs to {OUT_DIR}")
    print(summary.to_string(index=False))
    print("\\nRepresentatives:")
    print(
        reps[
            [
                "gene_id",
                "class",
                "display_class",
                "high_light_defect",
                "low_light_defect",
                "condition_specificity",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
