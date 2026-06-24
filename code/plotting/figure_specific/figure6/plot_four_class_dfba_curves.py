#!/usr/bin/env python3
"""
Plot four representative diel dFBA growth curves.

Each class is represented by one gene from the four-class data set. The dFBA
day photon factor is estimated from the previous overlap-diel ecFBA heatmap as
the mean KO/WT growth ratio across the photon uptake grid.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("/home/huangjiesheng/flux_sampling")
OUT_DIR = ROOT / "Synechocystis sp" / "light_night"
OVERLAY_PATH = (
    ROOT
    / "Synechocystis sp"
    / "final"
    / "test"
    / "prism"
    / "heatmap"
    / "fig3b_ecfba_proteome_alloc_heatmap.csv"
)

REPRESENTATIVES = [
    ("LIE", "Shared essential", "SGL_RS14465"),
    ("HLE", "High-light essential", "SGL_RS02680"),
    ("LLE", "Low-light essential", "SGL_RS03265"),
    ("LINE", "Non-essential", "SGL_RS06375"),
]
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

PARAMS = dict(
    mu_max=0.077,
    X_max=2.8,
    Km_co2=0.5,
    G_max=0.65,
    k_syn=0.055,
    k_deg=0.040,
    Km_gly=0.08,
    CO2_sat=4.5,
    kLa=0.03,
    q_co2=0.80,
    q_resp=0.08,
    mu_maint=0.004,
    DAY_H=12.0,
    CYCLE=24.0,
)


def load_gene_factors() -> pd.DataFrame:
    overlay = pd.read_csv(OVERLAY_PATH)
    flux_cols = [c for c in overlay.columns if "mmol/gDW/h" in c]
    records = []
    for class_code, class_name, gene_id in REPRESENTATIVES:
        row = overlay.loc[overlay["gene_id"] == gene_id]
        if row.empty:
            raise ValueError(f"{gene_id} not found in {OVERLAY_PATH}")
        row = row.iloc[0]
        ratios = row[flux_cols].astype(float)
        factor = float(np.clip(ratios.mean(), 0.0, 1.0))
        records.append(
            {
                "class": class_code,
                "class_name": class_name,
                "gene_id": gene_id,
                "gene_label": row.get("gene_label", gene_id),
                "overlay_category": row.get("category", ""),
                "truth_category": row.get("truth_category", ""),
                "day_photon_factor": factor,
                "min_ko_wt_ratio": float(ratios.min()),
                "mean_ko_wt_ratio": float(ratios.mean()),
                "max_ko_wt_ratio": float(ratios.max()),
                "ratio_20_mmol_gDW_h": float(row.get("20 mmol/gDW/h", np.nan)),
                "ratio_300_mmol_gDW_h": float(row.get("300 mmol/gDW/h", np.nan)),
            }
        )
    return pd.DataFrame(records)


def solve_dfba(photon_factor: float, label: str) -> pd.DataFrame:
    p = PARAMS
    mu_max_eff = p["mu_max"] * photon_factor
    k_syn_eff = p["k_syn"] * photon_factor
    q_co2_eff = p["q_co2"] * photon_factor

    def is_day(t):
        return (t % p["CYCLE"]) < p["DAY_H"]

    def rhs(t, y):
        X = max(y[0], 1e-8)
        G = np.clip(y[1], 0.001, p["G_max"])
        CO2 = max(y[2], 0.01)
        f_logistic = max(1.0 - X / p["X_max"], 0.0)
        f_co2 = CO2 / (p["Km_co2"] + CO2)
        f_gly = G / (p["Km_gly"] + G)

        if is_day(t):
            mu = mu_max_eff * f_logistic * f_co2
            dG = k_syn_eff * (1.0 - G / p["G_max"]) * f_co2
            dCO2_bio = -q_co2_eff * X * f_co2
        else:
            mu = p["mu_maint"] * f_gly * f_logistic
            dG = -p["k_deg"] * f_gly
            dCO2_bio = p["q_resp"] * X

        dX = mu * X
        dCO2_transfer = p["kLa"] * (p["CO2_sat"] - CO2)
        return [dX, dG, dCO2_bio + dCO2_transfer]

    t_eval = np.arange(0, 72.01, 0.25)
    sol = solve_ivp(
        rhs,
        (0.0, 72.0),
        [0.10, 0.05, 4.5],
        method="RK45",
        t_eval=t_eval,
        max_step=0.5,
        rtol=1e-6,
        atol=1e-9,
    )
    if not sol.success:
        raise RuntimeError(sol.message)

    return pd.DataFrame(
        {
            "time": np.round(sol.t, 2),
            "biomass": np.round(np.maximum(sol.y[0], 0), 6),
            "internal_glycogen": np.round(np.clip(sol.y[1], 0.001, p["G_max"]), 6),
            "external_co2": np.round(np.maximum(sol.y[2], 0), 4),
            "phase": ["Day" if is_day(t) else "Night" for t in sol.t],
            "curve_label": label,
            "photon_factor": photon_factor,
        }
    )


def add_diel_shading(ax, t_max: float) -> None:
    t = 0.0
    while t < t_max:
        ax.axvspan(t, min(t + 12, t_max), color="#FFF2C6", alpha=0.55, lw=0, zorder=0)
        ax.axvspan(t + 12, min(t + 24, t_max), color="#DCE5EF", alpha=0.58, lw=0, zorder=0)
        t += 24


def plot_curves(factors: pd.DataFrame, curves: pd.DataFrame) -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
        }
    )
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    add_diel_shading(ax, curves["time"].max())

    wt = curves[curves["curve_label"] == "WT"]
    ax.plot(wt["time"], wt["biomass"], color="#616161", lw=2.0, ls="--", label="WT reference")

    for _, row in factors.iterrows():
        label = f"{row['class']}  {row['gene_label']} ({row['gene_id']})"
        sub = curves[curves["curve_label"] == row["class"]]
        ax.plot(
            sub["time"],
            sub["biomass"],
            color=CLASS_COLORS[row["class"]],
            lw=2.6,
            ls=LINE_STYLES[row["class"]],
            label=label,
        )
        ax.scatter(
            sub["time"].iloc[-1],
            sub["biomass"].iloc[-1],
            color=CLASS_COLORS[row["class"]],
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
    ax.set_title("Representative diel dFBA growth curves for four essentiality classes", weight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", color="#E0E0E0", lw=0.7, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    note = "KO day photon factors are estimated from overlap-diel ecFBA mean KO/WT ratios across the photon uptake grid."
    ax.text(0.99, 0.04, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#555555")
    fig.tight_layout()
    return fig


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    factors = load_gene_factors()

    curve_frames = [solve_dfba(1.0, "WT")]
    for _, row in factors.iterrows():
        curve = solve_dfba(row["day_photon_factor"], row["class"])
        curve["gene_id"] = row["gene_id"]
        curve["gene_label"] = row["gene_label"]
        curve["class_name"] = row["class_name"]
        curve_frames.append(curve)
    curves = pd.concat(curve_frames, ignore_index=True)

    factors.to_csv(OUT_DIR / "four_class_dfba_gene_factors.csv", index=False)
    curves.to_csv(OUT_DIR / "four_class_dfba_timecourse.csv", index=False)

    fig = plot_curves(factors, curves)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT_DIR / f"four_class_diel_dfba_growth_curves.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    endpoints = curves.groupby("curve_label").tail(1)[["curve_label", "gene_id", "gene_label", "biomass", "photon_factor"]]
    print(f"Saved to {OUT_DIR}")
    print(factors.to_string(index=False))
    print("\\n72 h endpoints:")
    print(endpoints.to_string(index=False))


if __name__ == "__main__":
    main()
