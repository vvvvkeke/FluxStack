"""
Figure 4: Rational strain-design loop for CO2-to-PHB manufacturing in Synechocystis.

Panel A — Growth-PHB tradeoff landscape (model-derived, from CRISPRi knockdown sweep)
Panel B — Proteome reallocation vs CRISPRi burden (experimental validation)
Panel C — Pareto-optimal single-target CRISPRi design space (model-predicted)
Panel D — Predicted pairwise synthetic lethality (model-predicted)
"""
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
SRC_DIR = os.path.join(BASE, "figures", "source_data")
OUT_DIR = os.path.join(BASE, "figures", "biology_analysis")
MODEL_JSON = os.path.join(BASE, "ecGEM_irr_enz_constraint.json")
PROTEOME_CSV = os.path.join(BASE, "1-s2.0-S2211124718314852-mmc4.csv")

os.makedirs(SRC_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

PALETTE = {
    "cloud": "#C9CED6",
    "front": "#2E8B57",
    "teal": "#0F766E",
    "blue": "#2563EB",
    "orange": "#D97706",
    "red": "#B91C1C",
    "gold": "#B8860B",
    "dark": "#111827",
}

PATHWAY_COLORS = {
    "Photosynthesis": "#E69F00",
    "Carbon fixation": "#56B4E9",
    "Energy": "#009E73",
    "Amino acid": "#CC79A7",
    "Lipid": "#D55E00",
    "Transport": "#6B7280",
    "Nucleotide": "#8B5CF6",
}

PROTEOME_PROCESS_TO_PATHWAY = {
    "Photosynth": "Photosynthesis",
    "CentralMet": "Carbon fixation",
    "Energy": "Energy",
    "AminoAcids": "Amino acid",
    "Translat": "Amino acid",
    "FattyAcids": "Lipid",
    "Transport": "Transport",
    "Nucleot": "Nucleotide",
}


def save_fig(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"))
    plt.close(fig)


def load_gene_annotation() -> pd.DataFrame:
    with open(MODEL_JSON, "r") as fh:
        model = json.load(fh)
    rows = []
    for gene in model.get("genes", []):
        ann = gene.get("annotation", {}) or {}
        rows.append({
            "gene_id": str(gene.get("id") or "").strip(),
            "gene_name": str(gene.get("name") or "").strip(),
            "old_locus": str(ann.get("refseq_old_locus_tag") or "").strip(),
        })
    ann_df = pd.DataFrame(rows)
    ann_df["display_label"] = ann_df.apply(_format_label, axis=1)
    return ann_df


def _format_label(row: pd.Series) -> str:
    gn = str(row.get("gene_name") or "").strip()
    ol = str(row.get("old_locus") or "").strip()
    gid = str(row.get("gene_id") or "").strip()
    if gn and gn != gid and not gn.startswith("SGL_RS"):
        return gn
    if ol:
        return ol
    return gid.replace("SGL_RS", "")


def compute_pareto_front(df: pd.DataFrame, x_col: str, y_col: str) -> pd.DataFrame:
    work = df[[x_col, y_col]].dropna().drop_duplicates()
    best_y = -np.inf
    keep = []
    for row in work.sort_values(x_col, ascending=False).itertuples(index=False):
        y_val = getattr(row, y_col)
        if y_val > best_y + 1e-12:
            keep.append((getattr(row, x_col), y_val))
            best_y = y_val
    return pd.DataFrame(keep, columns=[x_col, y_col]).sort_values(x_col)


# ---------------------------------------------------------------------------
# Panel A: Growth-PHB tradeoff from CRISPRi knockdown sweep
# ---------------------------------------------------------------------------
def load_panel_a_data(ann_df: pd.DataFrame):
    """Use fig4c_pareto_crispri which has the real growth-PHB tradeoff."""
    df = pd.read_csv(os.path.join(SRC_DIR, "fig4c_pareto_crispri.csv"))
    df = df.merge(ann_df[["gene_id", "display_label"]], on="gene_id", how="left")

    front = compute_pareto_front(df, "growth_ratio", "phb")

    # Export
    export = df[["gene_id", "knockdown", "growth_ratio", "phb"]].copy()
    export.to_csv(os.path.join(SRC_DIR, "fig4_final_panelA_tradeoff.csv"), index=False)
    return df, front


# ---------------------------------------------------------------------------
# Panel B: Proteome reallocation vs CRISPRi burden (experimental)
# Uses pre-computed bio11 CRISPRi summary + proteome Process.abbr aggregation
# ---------------------------------------------------------------------------
def load_panel_b_data():
    """Merge proteome reallocation with CRISPRi pathway burden."""
    # CRISPRi: use pre-computed pathway summary (7 pathways, 11 conditions)
    crispri_path = os.path.join(SRC_DIR, "bio11_crispri_pathway_condition_summary.csv")
    crispri = pd.read_csv(crispri_path)
    crispri_summary = (
        crispri.groupby("pathway", as_index=False)
        .agg(
            crispri_burden=("mean_abs_fitness", "mean"),
            n_genes_crispri=("n_genes", "max"),
            n_conditions_crispri=("condition_label", "nunique"),
        )
    )

    # Proteome: aggregate by Process.abbr mapped to broad pathway
    proteome = pd.read_csv(PROTEOME_CSV)
    proteome["broad_pathway"] = proteome["Process.abbr"].map(PROTEOME_PROCESS_TO_PATHWAY)
    proteome = proteome.dropna(subset=["broad_pathway"]).copy()

    proteome_cond = (
        proteome.groupby(["broad_pathway", "condition"], as_index=False)
        .agg(pathway_mass_fraction=("mean.mass.fraction.norm", "sum"))
    )
    pathway_means = proteome_cond.groupby("broad_pathway")["pathway_mass_fraction"].transform("mean")
    proteome_cond["fractional_shift"] = (
        (proteome_cond["pathway_mass_fraction"] - pathway_means).abs()
        / pathway_means.clip(lower=1e-12)
    )
    proteome_summary = (
        proteome_cond.groupby("broad_pathway", as_index=False)
        .agg(
            proteome_reallocation=("fractional_shift", "mean"),
            mean_mass_fraction=("pathway_mass_fraction", "mean"),
            n_conditions_proteome=("condition", "nunique"),
        )
    )

    # Merge on pathway name
    merged = proteome_summary.merge(
        crispri_summary, left_on="broad_pathway", right_on="pathway", how="inner"
    )
    merged = merged.drop(columns=["pathway"], errors="ignore")
    merged["highlight"] = merged["broad_pathway"].isin(["Photosynthesis", "Carbon fixation", "Lipid"])

    # Export
    merged.to_csv(os.path.join(SRC_DIR, "fig4_final_panelB_validation.csv"), index=False)
    return merged, proteome_cond


# ---------------------------------------------------------------------------
# Panel C: Pareto-optimal CRISPRi targets (partial knockdown only)
# ---------------------------------------------------------------------------
def load_panel_c_data(ann_df: pd.DataFrame):
    """Select meaningful partial-KD targets along the Pareto front."""
    pareto = pd.read_csv(os.path.join(SRC_DIR, "fig4c_pareto_crispri.csv"))
    pareto = pareto.merge(ann_df[["gene_id", "display_label"]], on="gene_id", how="left")
    pareto_front = compute_pareto_front(pareto, "growth_ratio", "phb")

    # Baseline PHB at WT (knockdown=1.0, growth~1.0)
    wt_phb = pareto.loc[
        (pareto["knockdown"] >= 0.95) & (pareto["growth_ratio"] >= 0.99), "phb"
    ].median()

    # Select partial-KD candidates: knockdown in [0.1, 0.8], exclude lethal
    candidates = pareto[
        (pareto["knockdown"] > 0.0)
        & (pareto["knockdown"] < 1.0)
        & (pareto["growth_ratio"] > 0.05)
    ].copy()
    candidates["phb_gain"] = candidates["phb"] - wt_phb

    # Pick top targets at different growth tiers for diversity
    top_targets = []
    for gr_min, gr_max in [(0.9, 1.0), (0.7, 0.9), (0.5, 0.7), (0.3, 0.5)]:
        tier = candidates[(candidates["growth_ratio"] >= gr_min) & (candidates["growth_ratio"] < gr_max)]
        if not tier.empty:
            best = tier.sort_values("phb", ascending=False).drop_duplicates("gene_id").head(2)
            top_targets.append(best)
    top_targets = pd.concat(top_targets, ignore_index=True).drop_duplicates("gene_id").head(6)

    # Export
    export = pareto.copy()
    export["is_top_target"] = export.index.isin(
        pareto[pareto["gene_id"].isin(top_targets["gene_id"]) &
               pareto["knockdown"].isin(top_targets["knockdown"])].index
    )
    export.to_csv(os.path.join(SRC_DIR, "fig4_final_panelC_pareto_targets.csv"), index=False)
    return pareto, pareto_front, top_targets, wt_phb


# ---------------------------------------------------------------------------
# Panel D: Pairwise synthetic lethality from double-KO viability matrix
# ---------------------------------------------------------------------------
def load_panel_d_data(ann_df: pd.DataFrame):
    """Load mixed essential/non-essential double-KO matrix + ML predictions.

    Matrix structure (10 essential + 10 non-essential):
      - Diagonal: single-KO viability (experimentally validated ground truth)
      - Off-diagonal: double-KO viability (ecFBA prediction, no exp. validation)

    Key comparison:
      - ecFBA accuracy on single-gene essentiality (diagonal)
      - ML model accuracy on same genes
      - How ecFBA single-gene errors propagate into pairwise predictions
    """
    hm = pd.read_csv(os.path.join(SRC_DIR, "fig4d_real_double_ko_viability.csv"), index_col=0)
    genes_meta = pd.read_csv(os.path.join(SRC_DIR, "fig4d_candidate_genes.csv"))
    cand_ids = genes_meta["gene_id"].tolist()

    # Load ML predictions
    ml_path = os.path.join(BASE, "final", "our_model", "our_model_predictions.csv")
    ml_preds = pd.read_csv(ml_path)
    ml_preds = ml_preds[ml_preds["gene_id"].isin(cand_ids)].drop_duplicates("gene_id")
    ml_map = dict(zip(ml_preds["gene_id"], ml_preds["prediction"]))

    # Load ecFBA baseline predictions
    fba_path = os.path.join(BASE, "final", "baselines", "baseline_ecfba_predictions.csv")
    fba_preds = pd.read_csv(fba_path)
    fba_preds = fba_preds[fba_preds["gene_id"].isin(cand_ids)].drop_duplicates("gene_id")
    fba_map = dict(zip(fba_preds["gene_id"], fba_preds["prediction"]))

    # Build comparison: true label from exp_class
    comparison = genes_meta.copy()
    comparison["true_label"] = comparison["exp_class"].map({"essential": 0, "non_essential": 1})
    comparison["ml_prediction"] = comparison["gene_id"].map(ml_map)
    comparison["fba_prediction"] = comparison["gene_id"].map(fba_map)
    comparison["ml_correct"] = comparison["ml_prediction"] == comparison["true_label"]
    comparison["fba_correct"] = comparison["fba_prediction"] == comparison["true_label"]

    ml_acc = comparison["ml_correct"].mean()
    fba_acc = comparison["fba_correct"].mean()

    # Export
    export = hm.stack().reset_index()
    export.columns = ["gene1", "gene2", "fba_growth_ratio"]
    export["fba_viable"] = export["fba_growth_ratio"] >= 0.05
    export.to_csv(os.path.join(SRC_DIR, "fig4_final_panelD_synergy_matrix.csv"), index=False)

    return hm, comparison, ml_acc, fba_acc


# ---------------------------------------------------------------------------
# Drawing functions
# ---------------------------------------------------------------------------
def draw_panel_a(ax, df: pd.DataFrame, front: pd.DataFrame):
    """Growth-PHB tradeoff cloud with Pareto front."""
    # Background cloud colored by knockdown intensity
    kd_colors = df["knockdown"].map(lambda k: plt.cm.Greys(0.25 + 0.4 * k))
    ax.scatter(
        df["growth_ratio"], df["phb"],
        s=14, c=kd_colors, alpha=0.45, edgecolors="none", zorder=1,
    )
    # Pareto front
    ax.plot(front["growth_ratio"], front["phb"], color=PALETTE["front"], linewidth=2.8, zorder=3)

    # Annotate key design states on the front
    states = [
        (1.0, "WT (no KD)", PALETTE["blue"]),
        (0.5, "50% growth\n(PHB ≈ 208)", PALETTE["orange"]),
        (0.1, "10% growth\n(PHB ≈ 264)", PALETTE["red"]),
    ]
    for gr_target, label, color in states:
        pt = front.iloc[(front["growth_ratio"] - gr_target).abs().argsort()[:1]]
        ax.scatter(pt["growth_ratio"], pt["phb"], s=90, color=color, edgecolor="white", linewidth=0.9, zorder=4)
        offset = (8, 6) if gr_target > 0.3 else (8, -12)
        ax.annotate(
            label, xy=(float(pt["growth_ratio"]), float(pt["phb"])),
            xytext=offset, textcoords="offset points",
            fontsize=7.5, color=color,
            arrowprops=dict(arrowstyle="-", lw=0.7, color=color),
        )

    # Direction arrow
    ax.annotate(
        "CRISPRi knockdown\nredirects flux to PHB",
        xy=(0.5, 208), xytext=(0.85, 220),
        fontsize=8.5, color=PALETTE["teal"],
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["teal"], lw=1.2),
    )
    ax.text(
        0.03, 0.96, "FCL model-derived", transform=ax.transAxes, fontsize=8,
        ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F3F4F6", edgecolor="#D1D5DB"),
    )
    ax.set_title("Growth–PHB production tradeoff landscape", loc="left", pad=8)
    ax.set_xlabel("Relative growth (fraction of WT)")
    ax.set_ylabel("PHB yield (mg/gDW/h)")
    ax.set_xlim(-0.03, 1.08)
    ax.set_ylim(-5, df["phb"].max() * 1.08)
    ax.grid(axis="both", linestyle="--", alpha=0.18)
    sns.despine(ax=ax)


def draw_panel_b(ax, merged: pd.DataFrame, proteome_cond: pd.DataFrame):
    """Scatter: proteome reallocation vs CRISPRi burden per pathway."""
    x = merged["proteome_reallocation"].to_numpy()
    y = merged["crispri_burden"].to_numpy()
    sizes = 80 + 12 * merged["n_genes_crispri"].to_numpy()
    colors = [PATHWAY_COLORS.get(p, "#9CA3AF") for p in merged["broad_pathway"]]

    ax.scatter(x, y, s=sizes, c=colors, alpha=0.92, edgecolors="white", linewidths=0.9, zorder=3)

    # Trend line
    if len(merged) >= 3:
        coeff = np.polyfit(x, y, 1)
        xx = np.linspace(x.min() * 0.9, x.max() * 1.1, 50)
        ax.plot(xx, coeff[0] * xx + coeff[1], color="#374151", linestyle="--", linewidth=1.1, zorder=2)
        r = np.corrcoef(x, y)[0, 1]
        ax.text(0.03, 0.06, f"r = {r:.2f} (n = {len(merged)} pathways)", transform=ax.transAxes, fontsize=8.5, color="#374151")

    # Label highlighted pathways
    for row in merged.itertuples(index=False):
        if row.highlight:
            ax.annotate(
                row.broad_pathway,
                xy=(row.proteome_reallocation, row.crispri_burden),
                xytext=(6, 6), textcoords="offset points",
                fontsize=8, color=PATHWAY_COLORS.get(row.broad_pathway, "#111827"),
                fontweight="bold",
            )
        else:
            ax.annotate(
                row.broad_pathway,
                xy=(row.proteome_reallocation, row.crispri_burden),
                xytext=(5, -8), textcoords="offset points",
                fontsize=7, color="#6B7280",
            )

    ax.set_title("Proteome reallocation vs. CRISPRi fitness burden", loc="left", pad=8)
    ax.set_xlabel("Proteome reallocation magnitude\n(mean |fractional shift| across conditions)")
    ax.set_ylabel("CRISPRi pathway burden\n(mean |fitness| across conditions)")
    ax.grid(axis="both", linestyle="--", alpha=0.18)
    sns.despine(ax=ax)


def draw_panel_c(ax, pareto: pd.DataFrame, front: pd.DataFrame, top_targets: pd.DataFrame, wt_phb: float):
    """Pareto design space with highlighted actionable targets."""
    # Background cloud
    ax.scatter(
        pareto["growth_ratio"], pareto["phb"],
        s=14, color=PALETTE["cloud"], alpha=0.45, edgecolors="none", zorder=1,
    )
    # Pareto front
    ax.plot(front["growth_ratio"], front["phb"], color=PALETTE["front"], linewidth=2.6, zorder=3)

    # WT baseline
    ax.axhline(wt_phb, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=2)
    ax.text(0.02, wt_phb + 3, f"WT baseline ({wt_phb:.0f})", fontsize=7.5, color="#64748B")

    # Top targets
    action_colors = [PALETTE["orange"], PALETTE["blue"], PALETTE["red"], PALETTE["gold"], PALETTE["teal"], "#7C3AED"]
    for idx, row in enumerate(top_targets.itertuples(index=False)):
        color = action_colors[idx % len(action_colors)]
        ax.scatter(row.growth_ratio, row.phb, s=88, color=color, edgecolor="white", linewidth=0.9, zorder=5)
        kd_pct = int((1 - row.knockdown) * 100)
        label = f"{row.display_label} ({kd_pct}% KD)"
        y_offset = 6 + 10 * (idx % 3)
        ax.annotate(
            label, xy=(row.growth_ratio, row.phb),
            xytext=(8, y_offset), textcoords="offset points",
            fontsize=7, color=PALETTE["dark"],
            arrowprops=dict(arrowstyle="->", lw=0.7, color=color),
        )

    ax.text(
        0.03, 0.96, "Model-predicted targets",
        transform=ax.transAxes, fontsize=8, ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F9FAFB", edgecolor="#D1D5DB"),
    )
    ax.set_title("Actionable Pareto-optimal CRISPRi targets", loc="left", pad=8)
    ax.set_xlabel("Relative growth (fraction of WT)")
    ax.set_ylabel("Predicted PHB yield (mg/gDW/h)")
    ax.set_xlim(-0.03, 1.08)
    ax.set_ylim(-5, pareto["phb"].max() * 1.06)
    ax.grid(axis="both", linestyle="--", alpha=0.18)
    sns.despine(ax=ax)


def draw_panel_d(ax, hm: pd.DataFrame, comparison: pd.DataFrame, ml_acc: float, fba_acc: float):
    """Mixed essential/non-essential double-KO heatmap with ML vs ecFBA comparison.

    Shows how ecFBA single-gene errors propagate into pairwise predictions,
    and how the ML model corrects these on the experimentally validated diagonal.
    """
    from matplotlib.lines import Line2D

    # Mask upper triangle
    mask = np.triu(np.ones_like(hm, dtype=bool), k=1)

    # Heatmap: growth ratio
    cmap = sns.color_palette(["#B91C1C", "#FECACA", "#FEF3C7", "#D1FAE5", "#065F46"], as_cmap=True)
    sns.heatmap(
        hm, mask=mask, cmap=cmap, vmin=0, vmax=1.0,
        linewidths=0.4, linecolor="white",
        cbar_kws={"label": "ecFBA growth ratio (KO / WT)", "shrink": 0.65},
        ax=ax, square=True,
    )

    # Draw quadrant boundary (between essential and non-essential blocks)
    n_ess = len(comparison[comparison["exp_class"] == "essential"])
    ax.axhline(n_ess, color="#374151", linewidth=1.2, linestyle="--", alpha=0.7)
    ax.axvline(n_ess, color="#374151", linewidth=1.2, linestyle="--", alpha=0.7)

    # Label quadrants
    ax.text(n_ess / 2, n_ess / 2, "Ess × Ess\n(trivially lethal)",
            ha="center", va="center", fontsize=6.5, color="#6B7280", style="italic")
    n = len(hm)
    mid_noness = n_ess + (n - n_ess) / 2
    ax.text(mid_noness, mid_noness, "NonEss × NonEss\n(uncertain)",
            ha="center", va="center", fontsize=6.5, color="#6B7280", style="italic")

    # Mark diagonal: ecFBA correct (green check) vs wrong (red marker) + ML correction (blue)
    for i in range(n):
        gene_label = hm.index[i]
        row = comparison[comparison["display_label"] == gene_label]
        if row.empty:
            continue
        row = row.iloc[0]

        if row["ml_correct"] and not row["fba_correct"]:
            # ML correct, ecFBA wrong → blue circle
            ax.plot(i + 0.5, i + 0.5, marker="o", markersize=6,
                    color="#1E40AF", markeredgewidth=0, zorder=6)
        elif not row["ml_correct"] and row["fba_correct"]:
            # ecFBA correct, ML wrong → orange diamond
            ax.plot(i + 0.5, i + 0.5, marker="D", markersize=5,
                    color="#D97706", markeredgewidth=0, zorder=6)
        elif not row["ml_correct"] and not row["fba_correct"]:
            # Both wrong → purple X
            ax.plot(i + 0.5, i + 0.5, marker="x", markersize=5.5,
                    color="#7C3AED", markeredgewidth=1.5, zorder=6)

    # Accuracy text box
    n_total = len(comparison)
    n_ess_genes = len(comparison[comparison["exp_class"] == "essential"])
    n_noness_genes = n_total - n_ess_genes

    # Per-class accuracy
    ess_rows = comparison[comparison["exp_class"] == "essential"]
    noness_rows = comparison[comparison["exp_class"] == "non_essential"]
    ml_ess_acc = ess_rows["ml_correct"].mean()
    ml_noness_acc = noness_rows["ml_correct"].mean()
    fba_ess_acc = ess_rows["fba_correct"].mean()
    fba_noness_acc = noness_rows["fba_correct"].mean()

    acc_text = (
        f"Diagonal accuracy (exp. ground truth):\n"
        f"         Essential  NonEss  Overall\n"
        f"  ML:    {ml_ess_acc*100:4.0f}%    {ml_noness_acc*100:4.0f}%   {ml_acc*100:.0f}%\n"
        f"  ecFBA: {fba_ess_acc*100:4.0f}%    {fba_noness_acc*100:4.0f}%   {fba_acc*100:.0f}%"
    )
    ax.text(
        0.02, 0.98, acc_text, transform=ax.transAxes,
        fontsize=7, va="top", ha="left", family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95),
    )

    # Legend
    legend_elements = [
        Rectangle((0, 0), 1, 1, facecolor="#065F46", edgecolor="grey", label="Viable (ecFBA)"),
        Rectangle((0, 0), 1, 1, facecolor="#B91C1C", edgecolor="grey", label="Lethal (ecFBA)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1E40AF",
               markersize=7, label="ML correct, ecFBA wrong"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#D97706",
               markersize=6, label="ecFBA correct, ML wrong"),
    ]
    ax.legend(handles=legend_elements, loc="lower left", fontsize=6.2, framealpha=0.92)

    ax.set_title("Model generalization on genetic interactions", loc="left", pad=8)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=45, labelsize=5.5)
    ax.tick_params(axis="y", rotation=0, labelsize=5.5)
    ax.text(
        0.02, -0.16,
        "10 essential + 10 non-essential genes (Tn-seq ground truth).\n"
        "Diagonal: single-KO prediction accuracy (experimentally validated).\n"
        "Off-diagonal: ecFBA double-KO predictions (no exp. data; errors propagate from single-gene mispredictions).",
        transform=ax.transAxes, fontsize=6.2, color="#4B5563",
    )


def add_panel_label(ax, label: str):
    ax.text(-0.12, 1.08, label, transform=ax.transAxes, fontsize=16, fontweight="bold", va="top", ha="left")


def main():
    ann_df = load_gene_annotation()

    # Load data
    panel_a_df, panel_a_front = load_panel_a_data(ann_df)
    panel_b_merged, panel_b_proteome = load_panel_b_data()
    panel_c_pareto, panel_c_front, panel_c_targets, wt_phb = load_panel_c_data(ann_df)

    # Build figure: 3-panel layout (top row: A + B, bottom row: C wide)
    fig = plt.figure(figsize=(13.2, 9.0))
    outer = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.15, 0.85],
        height_ratios=[1.0, 1.0],
        wspace=0.30, hspace=0.34,
    )

    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    ax_c = fig.add_subplot(outer[1, :])

    draw_panel_a(ax_a, panel_a_df, panel_a_front)
    draw_panel_b(ax_b, panel_b_merged, panel_b_proteome)
    draw_panel_c(ax_c, panel_c_pareto, panel_c_front, panel_c_targets, wt_phb)

    for label, ax in zip(["A", "B", "C"], [ax_a, ax_b, ax_c]):
        add_panel_label(ax, label)

    fig.suptitle(
        "Rational strain-design loop for CO$_2$-to-PHB manufacturing in Synechocystis",
        fontsize=14, y=0.99,
    )
    fig.text(
        0.5, 0.012,
        "A: model-derived growth–PHB tradeoff landscape. "
        "B: experimental proteome reallocation vs CRISPRi fitness burden. "
        "C: model-predicted Pareto-optimal single-target CRISPRi design space.",
        ha="center", fontsize=9, color="#374151",
    )

    save_fig(fig, "fig4_rational_design")
    print("Saved fig4_rational_design.pdf / .png")
    print("Saved source tables:")
    for name in [
        "fig4_final_panelA_tradeoff.csv",
        "fig4_final_panelB_validation.csv",
        "fig4_final_panelC_pareto_targets.csv",
    ]:
        print(f"  {os.path.join(SRC_DIR, name)}")


if __name__ == "__main__":
    main()

