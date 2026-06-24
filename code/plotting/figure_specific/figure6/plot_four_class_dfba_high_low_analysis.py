#!/usr/bin/env python3
"""
High-light versus low-light diel dFBA analysis for four representative genes.

This figure is intended to explain the biological meaning of the four-class
essentiality labels. It runs two diel simulations for each representative gene:
one under high-light day phases and one under low-light day phases. KO photon
factors are taken from the previous overlap-diel ecFBA heatmap at the
corresponding photon uptake columns.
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
CONDITIONS = [
    {
        "condition": "High-light diel",
        "short": "High light",
        "model_flux": 300.0,
        "base_day_factor": 1.0,
        "paper_light": "1000 umol photons m-2 s-1",
    },
    {
        "condition": "Low-light diel",
        "short": "Low light",
        "model_flux": 20.0,
        "base_day_factor": 20.0 / 300.0,
        "paper_light": "60 umol photons m-2 s-1",
    },
]
CLASS_COLORS = {
    "LIE": "#C62828",
    "HLE": "#EF8A0C",
    "LLE": "#1565C0",
    "LINE": "#4D7C2F",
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


def solve_dfba(day_factor: float, label: str, condition: str) -> pd.DataFrame:
    p = PARAMS
    mu_max_eff = p["mu_max"] * day_factor
    k_syn_eff = p["k_syn"] * day_factor
    q_co2_eff = p["q_co2"] * day_factor

    def is_day(t):
        return (t % p["CYCLE"]) < p["DAY_H"]

    def rhs(t, y):
        x = max(y[0], 1e-8)
        glycogen = np.clip(y[1], 0.001, p["G_max"])
        co2 = max(y[2], 0.01)
        f_logistic = max(1.0 - x / p["X_max"], 0.0)
        f_co2 = co2 / (p["Km_co2"] + co2)
        f_gly = glycogen / (p["Km_gly"] + glycogen)
        if is_day(t):
            mu = mu_max_eff * f_logistic * f_co2
            d_gly = k_syn_eff * (1.0 - glycogen / p["G_max"]) * f_co2
            d_co2_bio = -q_co2_eff * x * f_co2
        else:
            mu = p["mu_maint"] * f_gly * f_logistic
            d_gly = -p["k_deg"] * f_gly
            d_co2_bio = p["q_resp"] * x
        d_x = mu * x
        d_co2_transfer = p["kLa"] * (p["CO2_sat"] - co2)
        return [d_x, d_gly, d_co2_bio + d_co2_transfer]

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
            "biomass": np.maximum(sol.y[0], 0),
            "internal_glycogen": np.clip(sol.y[1], 0.001, p["G_max"]),
            "external_co2": np.maximum(sol.y[2], 0),
            "phase": ["Day" if is_day(t) else "Night" for t in sol.t],
            "curve_label": label,
            "condition": condition,
            "day_factor": day_factor,
        }
    )


def load_gene_condition_factors() -> pd.DataFrame:
    overlay = pd.read_csv(OVERLAY_PATH)
    records = []
    for class_code, class_name, gene_id in REPRESENTATIVES:
        row = overlay.loc[overlay["gene_id"] == gene_id]
        if row.empty:
            raise ValueError(f"{gene_id} not found")
        row = row.iloc[0]
        for cond in CONDITIONS:
            col = f"{int(cond['model_flux'])} mmol/gDW/h"
            ko_wt_ratio = float(row[col])
            records.append(
                {
                    "class": class_code,
                    "class_name": class_name,
                    "gene_id": gene_id,
                    "gene_label": row.get("gene_label", gene_id),
                    "overlay_category": row.get("category", ""),
                    "truth_category": row.get("truth_category", ""),
                    "condition": cond["condition"],
                    "condition_short": cond["short"],
                    "paper_light": cond["paper_light"],
                    "model_flux_mmol_gDW_h": cond["model_flux"],
                    "wt_day_factor": cond["base_day_factor"],
                    "ko_wt_ratio_from_overlap_fba": ko_wt_ratio,
                    "ko_day_factor": cond["base_day_factor"] * np.clip(ko_wt_ratio, 0.0, 1.0),
                }
            )
    return pd.DataFrame(records)


def summarize_timecourse(curves: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    endpoints = []
    gains = []
    for (condition, curve_label), sub in curves.groupby(["condition", "curve_label"]):
        sub = sub.sort_values("time")
        endpoints.append(
            {
                "condition": condition,
                "curve_label": curve_label,
                "final_biomass": sub["biomass"].iloc[-1],
                "day_factor": sub["day_factor"].iloc[0],
            }
        )
        for start in np.arange(0, 72, 12):
            end = start + 12
            start_biomass = sub.loc[np.isclose(sub["time"], start), "biomass"].iloc[0]
            end_biomass = sub.loc[np.isclose(sub["time"], end), "biomass"].iloc[0]
            phase = "Day" if int(start / 12) % 2 == 0 else "Night"
            gains.append(
                {
                    "condition": condition,
                    "curve_label": curve_label,
                    "phase": phase,
                    "interval_start_h": start,
                    "interval_end_h": end,
                    "biomass_gain": end_biomass - start_biomass,
                }
            )
    endpoints = pd.DataFrame(endpoints)
    wt = endpoints[endpoints["curve_label"] == "WT"][["condition", "final_biomass"]].rename(
        columns={"final_biomass": "wt_final_biomass"}
    )
    endpoints = endpoints.merge(wt, on="condition", how="left")
    endpoints["endpoint_ko_wt_ratio"] = endpoints["final_biomass"] / endpoints["wt_final_biomass"]

    gains = pd.DataFrame(gains)
    phase_gains = (
        gains.groupby(["condition", "curve_label", "phase"], as_index=False)["biomass_gain"]
        .sum()
        .pivot(index=["condition", "curve_label"], columns="phase", values="biomass_gain")
        .reset_index()
        .rename_axis(None, axis=1)
    )
    for col in ["Day", "Night"]:
        if col not in phase_gains:
            phase_gains[col] = 0.0
    return endpoints, phase_gains


def plot_analysis(factors: pd.DataFrame, endpoints: pd.DataFrame, phase_gains: pd.DataFrame) -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    classes = [x[0] for x in REPRESENTATIVES]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.7), gridspec_kw={"width_ratios": [1.05, 1.15]})

    ax = axes[0]
    x = np.arange(len(classes))
    width = 0.34
    for offset, cond in [(-width / 2, "High-light diel"), (width / 2, "Low-light diel")]:
        vals = []
        for cls in classes:
            row = endpoints[(endpoints["condition"] == cond) & (endpoints["curve_label"] == cls)]
            vals.append(row["endpoint_ko_wt_ratio"].iloc[0])
        color = "#F3B43F" if cond.startswith("High") else "#4E79A7"
        label = "High-light diel" if cond.startswith("High") else "Low-light diel"
        ax.bar(x + offset, vals, width=width, color=color, edgecolor="#4F4F4F", linewidth=0.6, label=label)
    ax.axhline(0.8, color="#777777", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Endpoint biomass ratio (KO / WT)")
    ax.set_title("A  Condition-specific growth impact", loc="left", weight="bold")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    rows = []
    labels = []
    colors = []
    for cond in ["High-light diel", "Low-light diel"]:
        for cls in classes:
            row = phase_gains[(phase_gains["condition"] == cond) & (phase_gains["curve_label"] == cls)].iloc[0]
            rows.append([row["Day"], row["Night"]])
            labels.append(f"{cls} | {'HL' if cond.startswith('High') else 'LL'}")
            colors.append(CLASS_COLORS[cls])
    y = np.arange(len(rows))
    rows = np.array(rows)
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

    for ax in axes:
        ax.grid(axis="x" if ax is axes[1] else "y", color="#E0E0E0", lw=0.6, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("High- and low-light diel dFBA separates representative essentiality classes", fontsize=13, weight="bold")
    fig.tight_layout()
    return fig


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    factors = load_gene_condition_factors()
    curves = []
    for cond in CONDITIONS:
        curves.append(solve_dfba(cond["base_day_factor"], "WT", cond["condition"]))
    for _, row in factors.iterrows():
        curve = solve_dfba(row["ko_day_factor"], row["class"], row["condition"])
        for col in ["class_name", "gene_id", "gene_label", "condition_short", "ko_wt_ratio_from_overlap_fba"]:
            curve[col] = row[col]
        curves.append(curve)
    curves = pd.concat(curves, ignore_index=True)
    endpoints, phase_gains = summarize_timecourse(curves)

    factors.to_csv(OUT_DIR / "high_low_dfba_gene_condition_factors.csv", index=False)
    curves.to_csv(OUT_DIR / "high_low_dfba_timecourse.csv", index=False)
    endpoints.to_csv(OUT_DIR / "high_low_dfba_endpoint_ratios.csv", index=False)
    phase_gains.to_csv(OUT_DIR / "high_low_dfba_day_night_gains.csv", index=False)

    fig = plot_analysis(factors, endpoints, phase_gains)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT_DIR / f"high_low_diel_dfba_class_analysis.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved to {OUT_DIR}")
    print(factors.to_string(index=False))
    print("\\nEndpoint ratios:")
    print(endpoints.to_string(index=False))
    print("\\nDay/night gains:")
    print(phase_gains.to_string(index=False))


if __name__ == "__main__":
    main()
