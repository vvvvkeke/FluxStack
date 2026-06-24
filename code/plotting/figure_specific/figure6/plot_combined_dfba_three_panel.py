#!/usr/bin/env python3
"""
Combine the high/low diel dFBA analysis with the four-class diel timecourse.

Layout:
  A: endpoint KO/WT biomass ratio under high-light and low-light diel settings
  B: day/night biomass-gain contribution
  C: full representative diel dFBA growth curves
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

CLASS_ORDER = ["LIE", "HLE", "LLE", "LINE"]
CLASS_COLORS = {
    "LIE": "#C62828",
    "HLE": "#EF8A0C",
    "LLE": "#1565C0",
    "LINE": "#4D7C2F",
}
LINE_STYLES = {
    "LIE": "-",
    "HLE": "-.",
    "LLE": ":",
    "LINE": "--",
}


def add_diel_shading(ax, t_max: float) -> None:
    t = 0.0
    while t < t_max:
        ax.axvspan(t, min(t + 12, t_max), color="#FFF2C6", alpha=0.55, lw=0, zorder=0)
        ax.axvspan(t + 12, min(t + 24, t_max), color="#DCE5EF", alpha=0.58, lw=0, zorder=0)
        t += 24


def plot_panel_a(ax, endpoints: pd.DataFrame) -> None:
    x = np.arange(len(CLASS_ORDER))
    width = 0.34
    specs = [
        ("High-light diel", -width / 2, "#F3B43F", "High-light diel"),
        ("Low-light diel", width / 2, "#4E79A7", "Low-light diel"),
    ]
    for condition, offset, color, label in specs:
        vals = []
        for cls in CLASS_ORDER:
            row = endpoints[(endpoints["condition"] == condition) & (endpoints["curve_label"] == cls)]
            vals.append(row["endpoint_ko_wt_ratio"].iloc[0])
        ax.bar(x + offset, vals, width=width, color=color, edgecolor="#4F4F4F", linewidth=0.6, label=label)

    ax.axhline(0.8, color="#777777", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_ORDER)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Endpoint biomass ratio (KO / WT)")
    ax.set_title("A  Condition-specific growth impact", loc="left", weight="bold")
    ax.legend(frameon=False, fontsize=8)


def plot_panel_b(ax, phase_gains: pd.DataFrame) -> None:
    rows = []
    labels = []
    colors = []
    for condition in ["High-light diel", "Low-light diel"]:
        for cls in CLASS_ORDER:
            row = phase_gains[(phase_gains["condition"] == condition) & (phase_gains["curve_label"] == cls)].iloc[0]
            rows.append([row["Day"], row["Night"]])
            labels.append(f"{cls} | {'HL' if condition.startswith('High') else 'LL'}")
            colors.append(CLASS_COLORS[cls])
    rows = np.array(rows)
    y = np.arange(len(rows))
    ax.barh(y, rows[:, 0], color="#F3B43F", edgecolor="#4F4F4F", linewidth=0.5, label="Day gain")
    ax.barh(y, rows[:, 1], left=rows[:, 0], color="#4E79A7", edgecolor="#4F4F4F", linewidth=0.5, label="Night gain")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    for tick, color in zip(ax.get_yticklabels(), colors):
        tick.set_color(color)
        tick.set_weight("bold")
    ax.set_xlabel("Total biomass gain over 72 h")
    ax.set_title("B  Day/night growth contribution", loc="left", weight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.invert_yaxis()


def plot_panel_c(ax, curves: pd.DataFrame, factors: pd.DataFrame) -> None:
    add_diel_shading(ax, curves["time"].max())
    wt = curves[curves["curve_label"] == "WT"]
    ax.plot(wt["time"], wt["biomass"], color="#616161", lw=2.0, ls="--", label="WT reference")

    for cls in CLASS_ORDER:
        sub = curves[curves["curve_label"] == cls]
        row = factors[factors["class"] == cls].iloc[0]
        label = f"{cls}  {row['gene_label']} ({row['gene_id']})"
        ax.plot(
            sub["time"],
            sub["biomass"],
            color=CLASS_COLORS[cls],
            lw=2.6,
            ls=LINE_STYLES[cls],
            label=label,
        )
        ax.scatter(
            sub["time"].iloc[-1],
            sub["biomass"].iloc[-1],
            color=CLASS_COLORS[cls],
            s=34,
            edgecolor="white",
            linewidth=0.7,
            zorder=4,
        )

    y_top = ax.get_ylim()[1]
    for t, text in [(6, "Day"), (18, "Night"), (30, "Day"), (42, "Night"), (54, "Day"), (66, "Night")]:
        ax.text(t, y_top * 0.96, text, ha="center", va="top", fontsize=8, color="#4F4F4F")

    ax.set_xlim(0, 72)
    ax.set_xticks(np.arange(0, 73, 12))
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Biomass (gDW/L)")
    ax.set_title("C  Representative diel dFBA growth trajectories", loc="left", weight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)


def main() -> None:
    endpoints = pd.read_csv(OUT_DIR / "high_low_dfba_endpoint_ratios.csv")
    phase_gains = pd.read_csv(OUT_DIR / "high_low_dfba_day_night_gains.csv")
    curves = pd.read_csv(OUT_DIR / "four_class_dfba_timecourse.csv")
    factors = pd.read_csv(OUT_DIR / "four_class_dfba_gene_factors.csv")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(11.4, 8.6))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.25], hspace=0.38, wspace=0.33)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    plot_panel_a(ax_a, endpoints)
    plot_panel_b(ax_b, phase_gains)
    plot_panel_c(ax_c, curves, factors)

    for ax in [ax_a, ax_b, ax_c]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax_a.grid(axis="y", color="#E0E0E0", lw=0.6, alpha=0.8)
    ax_b.grid(axis="x", color="#E0E0E0", lw=0.6, alpha=0.8)
    ax_c.grid(axis="y", color="#E0E0E0", lw=0.7, alpha=0.8)

    fig.suptitle(
        "Diel dFBA links light-dependent essentiality classes to growth outcomes",
        fontsize=14,
        weight="bold",
        y=0.99,
    )
    fig.savefig(OUT_DIR / "combined_three_panel_diel_dfba_analysis.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "combined_three_panel_diel_dfba_analysis.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "combined_three_panel_diel_dfba_analysis.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved combined figure to {OUT_DIR}")


if __name__ == "__main__":
    main()
