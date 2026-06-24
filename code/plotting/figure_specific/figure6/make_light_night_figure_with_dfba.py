#!/usr/bin/env python3
"""
Light/night biology figure with a gene-specific diel dFBA panel.

Panel D keeps the previous WT-vs-KO diel timecourse design, but the KO photon
effect is now estimated from the overlay-diel ecFBA heatmap for a representative
four-class gene instead of using an arbitrary photon_factor=0.6.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


ROOT = Path("/home/huangjiesheng/flux_sampling")
OUT_DIR = ROOT / "Synechocystis sp" / "light_night"
LABEL_PATH = ROOT / "Synechocystis sp" / "4class" / "image" / "fig4_style_panel_a_labels.csv"
ANNOTATION_PATH = ROOT / "data" / "synechocystis_crispri_full" / "syn_323_annotation.npz"
OVERLAY_PATH = (
    ROOT
    / "Synechocystis sp"
    / "final"
    / "test"
    / "prism"
    / "heatmap"
    / "fig3b_ecfba_proteome_alloc_heatmap.csv"
)

REPRESENTATIVE_DFBA_GENE = "SGL_RS02680"
PAPER_HL_UMOL = 1000.0
PAPER_LL_UMOL = 60.0
MODEL_HL_FLUX = 300.0
MODEL_LL_FLUX = 20.0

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


def load_light_data() -> pd.DataFrame:
    df = pd.read_csv(LABEL_PATH)
    high_col = "fitness_HC, HL"
    low_cols = [c for c in df.columns if c.startswith("fitness_") and ", LL" in c]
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
    feature_cols = [c for c in ann.columns if c.startswith(("kw_", "path_"))]

    rows = []
    for feature in feature_cols:
        values = merged[feature].astype(float)
        for cls in CLASS_ORDER:
            in_class = merged["class"] == cls
            rows.append(
                {
                    "feature": feature,
                    "class": cls,
                    "class_mean": values[in_class].mean(),
                    "other_mean": values[~in_class].mean(),
                    "enrichment": values[in_class].mean() - values[~in_class].mean(),
                }
            )
    enrich = pd.DataFrame(rows)
    selected = (
        enrich.assign(abs_enrichment=lambda x: x["enrichment"].abs())
        .sort_values("abs_enrichment", ascending=False)
        .drop_duplicates("feature")
        .head(10)["feature"]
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


def get_dfba_gene_photon_factor(gene_id: str) -> tuple[float, pd.Series, pd.DataFrame]:
    overlay = pd.read_csv(OVERLAY_PATH)
    row = overlay.loc[overlay["gene_id"] == gene_id]
    if row.empty:
        raise ValueError(f"{gene_id} not found in {OVERLAY_PATH}")
    row = row.iloc[0]

    flux_cols = [c for c in overlay.columns if "mmol/gDW/h" in c]
    flux_values = np.array([float(c.split()[0]) for c in flux_cols])
    ratios = row[flux_cols].astype(float).to_numpy()

    # The Plant Cell paper reports high light as 1000 umol photons m-2 s-1 and
    # low light as 60. The existing overlap-diel heatmap maps these to the
    # nearest model photon columns, 300 and 20 mmol/gDW/h, respectively.
    hl_idx = int(np.argmin(np.abs(flux_values - MODEL_HL_FLUX)))
    ll_idx = int(np.argmin(np.abs(flux_values - MODEL_LL_FLUX)))
    factor = float(np.clip(ratios[hl_idx], 0.0, 1.0))

    summary = pd.DataFrame(
        [
            {
                "gene_id": gene_id,
                "gene_label": row.get("gene_label", gene_id),
                "overlay_category": row.get("category", ""),
                "truth_category": row.get("truth_category", ""),
                "paper_high_light_umol_photons_m2_s": PAPER_HL_UMOL,
                "paper_low_light_umol_photons_m2_s": PAPER_LL_UMOL,
                "model_high_light_flux_mmol_gDW_h": flux_values[hl_idx],
                "model_low_light_flux_mmol_gDW_h": flux_values[ll_idx],
                "ko_wt_ratio_at_high_light": ratios[hl_idx],
                "ko_wt_ratio_at_low_light": ratios[ll_idx],
                "dfba_day_photon_factor": factor,
            }
        ]
    )
    return factor, row, summary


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

    y0 = [0.10, 0.05, 4.5]
    t_eval = np.arange(0, 72.01, 0.25)
    sol = solve_ivp(rhs, (0.0, 72.0), y0, method="RK45", t_eval=t_eval, max_step=0.5, rtol=1e-6, atol=1e-9)
    if not sol.success:
        raise RuntimeError(sol.message)

    X = np.maximum(sol.y[0], 0)
    G = np.clip(sol.y[1], 0.001, p["G_max"])
    CO2 = np.maximum(sol.y[2], 0)
    mu_arr = []
    for i, t in enumerate(sol.t):
        f_l = max(1.0 - X[i] / p["X_max"], 0.0)
        f_c = CO2[i] / (p["Km_co2"] + CO2[i])
        f_g = G[i] / (p["Km_gly"] + G[i])
        mu_arr.append(mu_max_eff * f_l * f_c if is_day(t) else p["mu_maint"] * f_g * f_l)

    return pd.DataFrame(
        {
            "time": np.round(sol.t, 2),
            "biomass": np.round(X, 6),
            "internal_glycogen": np.round(G, 6),
            "external_co2": np.round(CO2, 4),
            "growth_rate": np.round(mu_arr, 6),
            "phase": ["Day" if is_day(t) else "Night" for t in sol.t],
            "label": label,
            "photon_factor": photon_factor,
        }
    )


def add_diel_shading(ax, t_max: float) -> None:
    t = 0.0
    while t < t_max:
        ax.axvspan(t, min(t + 12, t_max), color="#FFF2C6", alpha=0.55, lw=0)
        ax.axvspan(t + 12, min(t + 24, t_max), color="#DCE5EF", alpha=0.6, lw=0)
        t += 24


def plot_figure(df: pd.DataFrame, reps: pd.DataFrame, heat: pd.DataFrame, wt: pd.DataFrame, ko: pd.DataFrame, gene_summary: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(15.8, 8.5))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.1, 1.0, 1.25], hspace=0.42, wspace=0.34)
    ax_scatter = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[0, 1])
    ax_reps = fig.add_subplot(gs[0, 2])
    ax_time = fig.add_subplot(gs[1, :])

    for cls in CLASS_ORDER:
        sub = df[df["class"] == cls]
        ax_scatter.scatter(
            sub["high_light_defect"],
            sub["low_light_defect"],
            s=31,
            alpha=0.78,
            c=CLASS_COLORS[cls],
            edgecolor="white",
            linewidth=0.4,
            label=f"{cls} (n={len(sub)})",
        )
    max_xy = max(df["high_light_defect"].max(), df["low_light_defect"].max()) * 1.07
    ax_scatter.plot([0, max_xy], [0, max_xy], color="#606060", lw=1.0, ls="--")
    ax_scatter.axvline(1.0, color="#A0A0A0", lw=0.8, ls=":")
    ax_scatter.axhline(1.0, color="#A0A0A0", lw=0.8, ls=":")
    ax_scatter.set_xlim(-0.15, max_xy)
    ax_scatter.set_ylim(-0.15, max_xy)
    ax_scatter.set_xlabel("High-light fitness defect")
    ax_scatter.set_ylabel("Low-light fitness defect")
    ax_scatter.set_title("A  Light-dependent phenotypes", loc="left", weight="bold")
    ax_scatter.legend(frameon=False, fontsize=8, loc="upper left")

    data = heat.to_numpy(dtype=float)
    vmax = np.nanmax(np.abs(data))
    im = ax_heat.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax_heat.set_xticks(np.arange(len(CLASS_ORDER)))
    ax_heat.set_xticklabels(CLASS_ORDER, fontsize=9)
    ax_heat.set_yticks(np.arange(len(heat.index)))
    ax_heat.set_yticklabels([clean_feature_name(x) for x in heat.index], fontsize=8)
    ax_heat.set_title("B  Functional features", loc="left", weight="bold")
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.03)
    cbar.set_label("Enrichment", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    x = np.arange(len(reps))
    width = 0.35
    ax_reps.bar(x - width / 2, reps["high_light_defect"], width=width, color="#F3B43F", edgecolor="#4F4F4F", linewidth=0.6, label="High light")
    ax_reps.bar(x + width / 2, reps["low_light_defect"], width=width, color="#4E79A7", edgecolor="#4F4F4F", linewidth=0.6, label="Low light mean")
    for i, (_, row) in enumerate(reps.iterrows()):
        ax_reps.text(i, max(row["high_light_defect"], row["low_light_defect"]) + 0.25, row["class"], color=CLASS_COLORS[row["class"]], ha="center", va="bottom", fontsize=9, weight="bold")
    ax_reps.axhline(1.0, color="#A0A0A0", lw=0.8, ls=":")
    ax_reps.set_xticks(x)
    ax_reps.set_xticklabels(reps["gene_id"], rotation=25, ha="right", fontsize=8)
    ax_reps.set_ylabel("Fitness defect")
    ax_reps.set_title("C  Representative real perturbations", loc="left", weight="bold")
    ax_reps.legend(frameon=False, fontsize=8)

    add_diel_shading(ax_time, wt["time"].max())
    ax_time.plot(wt["time"], wt["biomass"], color="#2E7D32", lw=2.4, label="WT")
    gene_label = gene_summary["gene_label"].iloc[0]
    gene_id = gene_summary["gene_id"].iloc[0]
    ko_factor = gene_summary["dfba_day_photon_factor"].iloc[0]
    ax_time.plot(ko["time"], ko["biomass"], color="#C62828", lw=2.4, label=f"{gene_label} KO ({gene_id})")
    ax_time.set_xlim(0, wt["time"].max())
    ax_time.set_xticks(np.arange(0, wt["time"].max() + 1, 12))
    ax_time.set_xlabel("Time (h)")
    ax_time.set_ylabel("Biomass (gDW/L)")
    ax_time.set_title("D  Gene-specific diel dFBA from overlap-FBA light response", loc="left", weight="bold")
    ax_time.legend(frameon=False, loc="upper left")
    wt_final = wt["biomass"].iloc[-1]
    ko_final = ko["biomass"].iloc[-1]
    reduction = (1 - ko_final / wt_final) * 100
    note = (
        f"Paper HL: {PAPER_HL_UMOL:.0f} umol photons m-2 s-1 -> model {MODEL_HL_FLUX:.0f} mmol/gDW/h\n"
        f"KO/WT photon-growth factor from overlap FBA = {ko_factor:.3f}; 72 h biomass reduction = {reduction:.1f}%"
    )
    ax_time.text(0.99, 0.05, note, ha="right", va="bottom", transform=ax_time.transAxes, fontsize=9, color="#444444")

    for t, label in [(6, "Day"), (18, "Night"), (30, "Day"), (42, "Night"), (54, "Day"), (66, "Night")]:
        ax_time.text(t, ax_time.get_ylim()[1] * 0.96, label, ha="center", va="top", fontsize=8, color="#4F4F4F")

    for ax in [ax_scatter, ax_reps, ax_time]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#E0E0E0", lw=0.6, alpha=0.7)

    fig.suptitle("Light-dependent essentiality links CRISPRi classes to diel growth", fontsize=14, weight="bold", y=0.995)
    return fig


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_light_data()
    reps = select_representatives(df)
    enrich, heat = build_annotation_enrichment(df)
    ko_factor, _, gene_summary = get_dfba_gene_photon_factor(REPRESENTATIVE_DFBA_GENE)
    wt = solve_dfba(1.0, "WT")
    ko = solve_dfba(ko_factor, REPRESENTATIVE_DFBA_GENE)

    df.to_csv(OUT_DIR / "dfba_panel_all_genes.csv", index=False)
    reps.to_csv(OUT_DIR / "dfba_panel_representative_genes.csv", index=False)
    enrich.to_csv(OUT_DIR / "dfba_panel_functional_enrichment_all.csv", index=False)
    heat.to_csv(OUT_DIR / "dfba_panel_functional_enrichment_heatmap.csv")
    gene_summary.to_csv(OUT_DIR / "dfba_panel_gene_photon_factor.csv", index=False)
    pd.concat([wt, ko], ignore_index=True).to_csv(OUT_DIR / "dfba_panel_timecourse.csv", index=False)

    fig = plot_figure(df, reps, heat, wt, ko, gene_summary)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT_DIR / f"light_night_four_class_with_gene_dfba.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved gene-specific dFBA figure to {OUT_DIR}")
    print(gene_summary.to_string(index=False))
    print(pd.concat([wt.tail(1), ko.tail(1)], ignore_index=True)[["label", "biomass", "internal_glycogen", "external_co2", "photon_factor"]].to_string(index=False))


if __name__ == "__main__":
    main()
