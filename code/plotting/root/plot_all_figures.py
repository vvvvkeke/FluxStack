"""
Comprehensive visualization for Synechocystis gene essentiality prediction.

Generates publication-quality figures and exports source data for GraphPad Prism.

Outputs:
  figures/                    - Model analysis figures
  figures/biology_analysis/   - Biological interpretability figures
  figures/source_data/        - CSV source data for external plotting tools
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from collections import OrderedDict

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Paths ──────────────────────────────────────────────────────────────────
BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
FIG_DIR = os.path.join(BASE, "figures")
BIO_DIR = os.path.join(FIG_DIR, "biology_analysis")
SRC_DIR = os.path.join(FIG_DIR, "source_data")
for d in [FIG_DIR, BIO_DIR, SRC_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})

# Color palette (colorblind-friendly)
COLORS = {
    "FBA": "#999999",
    "RandomForest": "#E69F00",
    "SVM": "#56B4E9",
    "XGBoost": "#009E73",
    "CNN": "#F0E442",
    "LSTM": "#0072B2",
    "GNN(sage)+w+mfg": "#D55E00",
    "GNN(sage)+w+fcorr": "#CC79A7",
    "Stack": "#000000",
}

def save_fig(fig, name, subdir=FIG_DIR):
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(subdir, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  Saved {name}")


# ═══════════════════════════════════════════════════════════════════════════
# 1. MODEL ARCHITECTURE DIAGRAM
# ═══════════════════════════════════════════════════════════════════════════

def fig1_model_architecture():
    """Schematic of the stacking ensemble: FBA → flux sampling → GNN/XGB → stacking."""
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")

    box_kw = dict(boxstyle="round,pad=0.4", linewidth=1.5)
    arr_kw = dict(arrowstyle="-|>", lw=1.5, color="#333333")

    # ── Layer 0: Input ──
    ax.annotate("", xy=(2.5, 5.5), xytext=(0.5, 5.5), arrowprops=arr_kw)
    ax.text(0.3, 5.5, "ecGEM\nModel", fontsize=10, ha="center", va="center",
            bbox=dict(facecolor="#E8F4FD", edgecolor="#4A90D9", **box_kw))

    ax.text(3.5, 5.5, "Gene KO\nFlux Sampling\n(100 samples × 1568 rxns)", fontsize=9,
            ha="center", va="center",
            bbox=dict(facecolor="#E8F4FD", edgecolor="#4A90D9", **box_kw))

    # ── Layer 1: Graph construction ──
    ax.annotate("", xy=(6.2, 6.2), xytext=(4.8, 5.8), arrowprops=arr_kw)
    ax.annotate("", xy=(6.2, 5.5), xytext=(4.8, 5.5), arrowprops=arr_kw)
    ax.annotate("", xy=(6.2, 4.8), xytext=(4.8, 5.2), arrowprops=arr_kw)

    ax.text(7.5, 6.3, "MFG Graph\n(mass-flow edges)", fontsize=9, ha="center", va="center",
            bbox=dict(facecolor="#FFF3E0", edgecolor="#E65100", **box_kw))
    ax.text(7.5, 5.1, "Flux-Corr Graph\n(correlation edges)", fontsize=9, ha="center", va="center",
            bbox=dict(facecolor="#FFF3E0", edgecolor="#E65100", **box_kw))
    ax.text(7.5, 3.9, "Mean Flux Vector\n(1568 features)", fontsize=9, ha="center", va="center",
            bbox=dict(facecolor="#E8F5E9", edgecolor="#2E7D32", **box_kw))

    # ── Layer 2: Base models ──
    ax.annotate("", xy=(9.5, 6.3), xytext=(8.8, 6.3), arrowprops=arr_kw)
    ax.annotate("", xy=(9.5, 5.1), xytext=(8.8, 5.1), arrowprops=arr_kw)
    ax.annotate("", xy=(9.5, 3.9), xytext=(8.8, 3.9), arrowprops=arr_kw)

    ax.text(10.5, 6.3, "GraphSAGE\n(GNN-MFG)", fontsize=9, ha="center", va="center",
            bbox=dict(facecolor="#FCE4EC", edgecolor="#C62828", **box_kw), fontweight="bold")
    ax.text(10.5, 5.1, "GraphSAGE\n(GNN-Fcorr)", fontsize=9, ha="center", va="center",
            bbox=dict(facecolor="#FCE4EC", edgecolor="#C62828", **box_kw), fontweight="bold")
    ax.text(10.5, 3.9, "XGBoost", fontsize=9, ha="center", va="center",
            bbox=dict(facecolor="#E8F5E9", edgecolor="#2E7D32", **box_kw), fontweight="bold")

    # ── Layer 3: Stacking ──
    ax.annotate("", xy=(12.0, 5.3), xytext=(11.5, 6.1), arrowprops=arr_kw)
    ax.annotate("", xy=(12.0, 5.1), xytext=(11.5, 5.1), arrowprops=arr_kw)
    ax.annotate("", xy=(12.0, 4.9), xytext=(11.5, 4.1), arrowprops=arr_kw)

    ax.text(12.8, 5.1, "Logistic\nRegression\n(Meta-learner)", fontsize=9, ha="center", va="center",
            bbox=dict(facecolor="#EDE7F6", edgecolor="#4527A0", **box_kw), fontweight="bold")

    # ── Output ──
    ax.annotate("", xy=(13.8, 5.1), xytext=(13.5, 5.1), arrowprops=arr_kw)
    ax.text(13.8, 5.1, "Essential /\nNon-essential", fontsize=9, ha="left", va="center",
            fontweight="bold", color="#333333")

    # ── Labels ──
    ax.text(0.3, 6.8, "A", fontsize=16, fontweight="bold", transform=ax.transAxes,
            va="top", ha="left")
    ax.text(3.5, 6.8, "Data Generation", fontsize=10, ha="center", fontstyle="italic", color="#666")
    ax.text(7.5, 6.8, "Feature Engineering", fontsize=10, ha="center", fontstyle="italic", color="#666")
    ax.text(10.5, 6.8, "Base Learners", fontsize=10, ha="center", fontstyle="italic", color="#666")
    ax.text(12.8, 6.8, "Stacking", fontsize=10, ha="center", fontstyle="italic", color="#666")

    # ── GNN detail box ──
    detail_y = 1.8
    ax.add_patch(plt.Rectangle((1.0, 0.3), 12, 2.5, fill=True, facecolor="#F5F5F5",
                                edgecolor="#BDBDBD", linewidth=1, linestyle="--", zorder=0))
    ax.text(7, 2.6, "GNN Tower Detail (per gene)", fontsize=10, ha="center",
            fontstyle="italic", color="#666")

    steps = [
        ("Node Features\n(2n × 6)", "#E3F2FD"),
        ("→", None),
        ("SAGEConv\n+ LayerNorm\n+ ReLU (×2)", "#FFECB3"),
        ("→", None),
        ("Global Mean\nPooling", "#C8E6C9"),
        ("→", None),
        ("Linear\nProjection", "#F3E5F5"),
        ("→", None),
        ("Logit", "#FFCDD2"),
    ]
    x_pos = 1.5
    for label, color in steps:
        if color is None:
            ax.text(x_pos, detail_y, label, fontsize=11, ha="center", va="center", color="#666")
            x_pos += 0.5
        else:
            ax.text(x_pos + 0.6, detail_y, label, fontsize=8, ha="center", va="center",
                    bbox=dict(facecolor=color, edgecolor="#888", boxstyle="round,pad=0.3", linewidth=1))
            x_pos += 1.5

    save_fig(fig, "fig1_model_architecture")


# ═══════════════════════════════════════════════════════════════════════════
# 2. MODEL PERFORMANCE COMPARISON (bar chart + table)
# ═══════════════════════════════════════════════════════════════════════════

def fig2_performance_comparison():
    """Bar chart comparing all models on key metrics."""
    # Load data
    ml = pd.read_csv(os.path.join(BASE, "ml_metrics_per_fold.csv"))
    stk = pd.read_csv(os.path.join(BASE, "stacking_gnnmfg_gnnfcorr_xgb_metrics_per_fold.csv"))
    fba = pd.read_csv(os.path.join(BASE, "fba_metrics.csv"))

    # GNN matched5 results
    gnn_mfg = pd.read_csv(os.path.join(BASE, "lstm_gnn_matched5_fusion_mfg_metrics_per_fold.csv"))
    gnn_fcorr = pd.read_csv(os.path.join(BASE, "lstm_gnn_matched5_fcorr_metrics_per_fold.csv"))

    # Aggregate per method
    metrics = ["accuracy", "precision", "recall", "f1", "auc"]
    rows = []

    # FBA (single value, no folds)
    for m in metrics:
        if m in fba.columns:
            rows.append({"method": "FBA", "metric": m, "mean": fba[m].values[0], "std": 0.0})
        else:
            rows.append({"method": "FBA", "metric": m, "mean": np.nan, "std": 0.0})

    # ML baselines
    for method in ["RandomForest", "SVM", "XGBoost", "CNN", "LSTM"]:
        sub = ml[ml["method"] == method]
        for m in metrics:
            rows.append({"method": method, "metric": m,
                         "mean": sub[m].mean(), "std": sub[m].std()})

    # GNN models
    for df, name in [(gnn_mfg, "GNN-MFG"), (gnn_fcorr, "GNN-Fcorr")]:
        for m in metrics:
            rows.append({"method": name, "metric": m,
                         "mean": df[m].mean(), "std": df[m].std()})

    # Stacking
    for m in metrics:
        rows.append({"method": "Stacking", "metric": m,
                     "mean": stk[m].mean(), "std": stk[m].std()})

    perf = pd.DataFrame(rows)

    # Export source data
    pivot_mean = perf.pivot(index="method", columns="metric", values="mean")
    pivot_std = perf.pivot(index="method", columns="metric", values="std")
    export = pivot_mean.copy()
    for m in metrics:
        export[f"{m}_std"] = pivot_std[m]
    order = ["FBA", "RandomForest", "SVM", "XGBoost", "CNN", "LSTM",
             "GNN-MFG", "GNN-Fcorr", "Stacking"]
    export = export.reindex(order)
    export.to_csv(os.path.join(SRC_DIR, "fig2_performance_comparison.csv"))

    # Plot
    plot_metrics = ["accuracy", "f1", "auc"]
    method_order = order
    n_methods = len(method_order)
    n_metrics = len(plot_metrics)

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(n_methods)
    width = 0.25

    colors_bar = ["#4A90D9", "#E65100", "#2E7D32"]
    for i, m in enumerate(plot_metrics):
        vals = [perf[(perf["method"] == meth) & (perf["metric"] == m)]["mean"].values[0]
                for meth in method_order]
        errs = [perf[(perf["method"] == meth) & (perf["metric"] == m)]["std"].values[0]
                for meth in method_order]
        bars = ax.bar(x + i * width, vals, width, yerr=errs, label=m.upper(),
                      color=colors_bar[i], alpha=0.85, capsize=3, edgecolor="white", linewidth=0.5)

    ax.set_xticks(x + width)
    ax.set_xticklabels(method_order, rotation=30, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0.65, 1.02)
    ax.legend(loc="lower left", framealpha=0.9)
    ax.set_title("Model Performance Comparison (5-Fold CV)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.axhline(y=0.9, color="#ccc", linestyle="--", linewidth=0.8, zorder=0)

    save_fig(fig, "fig2_performance_comparison")



# ═══════════════════════════════════════════════════════════════════════════
# 3. PER-FOLD PERFORMANCE (generalization analysis)
# ═══════════════════════════════════════════════════════════════════════════

def fig3_per_fold_performance():
    """Per-fold AUC and F1 across models — shows variance / generalization."""
    ml = pd.read_csv(os.path.join(BASE, "ml_metrics_per_fold.csv"))
    stk = pd.read_csv(os.path.join(BASE, "stacking_gnnmfg_gnnfcorr_xgb_metrics_per_fold.csv"))
    gnn_mfg = pd.read_csv(os.path.join(BASE, "lstm_gnn_matched5_fusion_mfg_metrics_per_fold.csv"))

    methods = ["RandomForest", "XGBoost", "SVM", "LSTM", "CNN"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Export data
    export_rows = []

    for ax, metric, title in zip(axes, ["auc", "f1"], ["AUC", "F1 Score"]):
        for meth in methods:
            sub = ml[ml["method"] == meth]
            vals = sub[metric].values
            ax.plot(range(1, 6), vals, "o-", label=meth, alpha=0.7, markersize=5)
            for fold, v in enumerate(vals, 1):
                export_rows.append({"metric": metric, "method": meth, "fold": fold, "value": v})

        # GNN-MFG
        vals = gnn_mfg[metric].values
        ax.plot(range(1, 6), vals, "s-", label="GNN-MFG", color="#D55E00", alpha=0.8, markersize=6)
        for fold, v in enumerate(vals, 1):
            export_rows.append({"metric": metric, "method": "GNN-MFG", "fold": fold, "value": v})

        # Stacking
        vals = stk[metric].values
        ax.plot(range(1, 6), vals, "D-", label="Stacking", color="black", alpha=0.9, markersize=6, linewidth=2)
        for fold, v in enumerate(vals, 1):
            export_rows.append({"metric": metric, "method": "Stacking", "fold": fold, "value": v})

        ax.set_xlabel("Fold")
        ax.set_ylabel(title)
        ax.set_title(f"Per-Fold {title}")
        ax.set_xticks(range(1, 6))
        ax.set_ylim(0.75, 1.02)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax == axes[0]:
            ax.legend(fontsize=8, loc="lower left", ncol=2)

    pd.DataFrame(export_rows).to_csv(os.path.join(SRC_DIR, "fig3_per_fold_performance.csv"), index=False)
    fig.tight_layout()
    save_fig(fig, "fig3_per_fold_generalization")


# ═══════════════════════════════════════════════════════════════════════════
# 4. CROSS-VALIDATION ROBUSTNESS (2-fold vs 5-fold vs 10-fold)
# ═══════════════════════════════════════════════════════════════════════════

def fig4_cv_robustness():
    """Compare model performance across different CV fold counts."""
    # 5-fold data
    ml5 = pd.read_csv(os.path.join(BASE, "ml_metrics_per_fold.csv"))

    # 10-fold and 2-fold summaries
    f10 = os.path.join("/home/huangjiesheng/flux_sampling/10folds/overall_summary.csv")
    f2 = os.path.join("/home/huangjiesheng/flux_sampling/2folds/overall_summary.csv")

    rows = []
    # 5-fold
    for meth in ["RandomForest", "XGBoost", "SVM", "LSTM", "CNN"]:
        sub = ml5[ml5["method"] == meth]
        rows.append({"method": meth, "folds": 5,
                     "auc_mean": sub["auc"].mean(), "auc_std": sub["auc"].std(),
                     "f1_mean": sub["f1"].mean(), "f1_std": sub["f1"].std()})

    if os.path.exists(f10):
        df10 = pd.read_csv(f10)
        for _, r in df10.iterrows():
            rows.append({"method": r["method"], "folds": 10,
                         "auc_mean": r["auc_mean"], "auc_std": r["auc_std"],
                         "f1_mean": r["f1_mean"], "f1_std": r["f1_std"]})

    if os.path.exists(f2):
        df2 = pd.read_csv(f2)
        for _, r in df2.iterrows():
            rows.append({"method": r["method"], "folds": 2,
                         "auc_mean": r["auc_mean"], "auc_std": r["auc_std"],
                         "f1_mean": r["f1_mean"], "f1_std": r["f1_std"]})

    rob = pd.DataFrame(rows)
    rob.to_csv(os.path.join(SRC_DIR, "fig4_cv_robustness.csv"), index=False)

    # Plot: grouped bar for AUC across fold counts
    common_methods = ["RandomForest", "XGBoost", "LSTM", "SVM", "CNN"]
    fold_counts = sorted(rob["folds"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title in zip(axes, ["auc", "f1"], ["AUC", "F1 Score"]):
        x = np.arange(len(common_methods))
        width = 0.25
        fold_colors = {2: "#56B4E9", 5: "#009E73", 10: "#D55E00"}

        for i, nf in enumerate(fold_counts):
            means, stds = [], []
            for meth in common_methods:
                sub = rob[(rob["method"] == meth) & (rob["folds"] == nf)]
                if len(sub) > 0:
                    means.append(sub[f"{metric}_mean"].values[0])
                    stds.append(sub[f"{metric}_std"].values[0])
                else:
                    means.append(np.nan)
                    stds.append(0)
            ax.bar(x + i * width, means, width, yerr=stds, label=f"{nf}-fold",
                   color=fold_colors.get(nf, "#999"), alpha=0.85, capsize=3)

        ax.set_xticks(x + width)
        ax.set_xticklabels(common_methods, rotation=20, ha="right")
        ax.set_ylabel(title)
        ax.set_title(f"{title} Across CV Strategies")
        ax.set_ylim(0.85, 1.0)
        ax.legend()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    save_fig(fig, "fig4_cv_robustness")



# ═══════════════════════════════════════════════════════════════════════════
# 5. ABLATION STUDY
# ═══════════════════════════════════════════════════════════════════════════

def fig5_ablation():
    """Ablation: effect of edge gating, L1 regularization, graph source."""
    files = {
        "GNN(sage)+w\n(reference)": "lstm_gnn_formal_ablation_ref_gnn_sage_w_metrics_per_fold.csv",
        "Gate\n(residual)": "lstm_gnn_formal_ablation_gate_residual_gnn_sage_w_metrics_per_fold.csv",
        "Gate\n(mul)": "lstm_gnn_formal_ablation_gate_mul_gnn_sage_w_metrics_per_fold.csv",
        "Gate+L1\n(1e-3)": "lstm_gnn_formal_ablation_gate_mul_l1e3_gnn_sage_w_metrics_per_fold.csv",
        "Gate+L1\n(1e-4)": "lstm_gnn_formal_ablation_gate_mul_l1e4_gnn_sage_w_metrics_per_fold.csv",
    }

    rows = []
    for label, fname in files.items():
        path = os.path.join(BASE, fname)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        for m in ["accuracy", "f1", "auc"]:
            rows.append({"variant": label, "metric": m,
                         "mean": df[m].mean(), "std": df[m].std()})
        for fold in range(len(df)):
            rows.append({"variant": label, "metric": "auc_fold",
                         "mean": df["auc"].iloc[fold], "std": 0, "fold": fold + 1})

    # Add graph source ablation
    graph_files = {
        "MFG edges": "lstm_gnn_matched5_fusion_mfg_metrics_per_fold.csv",
        "Fcorr edges\n(Pearson)": "lstm_gnn_matched5_fcorr_metrics_per_fold.csv",
        "Fcorr edges\n(Cov)": "lstm_gnn_matched5_fcorr_cov_metrics_per_fold.csv",
    }
    graph_rows = []
    for label, fname in graph_files.items():
        path = os.path.join(BASE, fname)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        for m in ["accuracy", "f1", "auc"]:
            graph_rows.append({"variant": label, "metric": m,
                               "mean": df[m].mean(), "std": df[m].std()})

    abl = pd.DataFrame(rows)
    graph_abl = pd.DataFrame(graph_rows)

    # Export
    pd.concat([abl, graph_abl]).to_csv(os.path.join(SRC_DIR, "fig5_ablation.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel A: Gate ablation
    ax = axes[0]
    gate_variants = [v for v in files.keys() if v in abl["variant"].unique()]
    x = np.arange(len(gate_variants))
    width = 0.25
    for i, m in enumerate(["accuracy", "f1", "auc"]):
        means = [abl[(abl["variant"] == v) & (abl["metric"] == m)]["mean"].values[0] for v in gate_variants]
        stds = [abl[(abl["variant"] == v) & (abl["metric"] == m)]["std"].values[0] for v in gate_variants]
        ax.bar(x + i * width, means, width, yerr=stds, label=m.upper(),
               color=["#4A90D9", "#E65100", "#2E7D32"][i], alpha=0.85, capsize=3)
    ax.set_xticks(x + width)
    ax.set_xticklabels(gate_variants, fontsize=8)
    ax.set_ylabel("Score")
    ax.set_ylim(0.8, 1.0)
    ax.set_title("A. Edge Gate Ablation")
    ax.legend(fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Graph source ablation
    ax = axes[1]
    graph_variants = [v for v in graph_files.keys() if v in graph_abl["variant"].unique()]
    x = np.arange(len(graph_variants))
    for i, m in enumerate(["accuracy", "f1", "auc"]):
        means = [graph_abl[(graph_abl["variant"] == v) & (graph_abl["metric"] == m)]["mean"].values[0]
                 for v in graph_variants]
        stds = [graph_abl[(graph_abl["variant"] == v) & (graph_abl["metric"] == m)]["std"].values[0]
                for v in graph_variants]
        ax.bar(x + i * width, means, width, yerr=stds, label=m.upper(),
               color=["#4A90D9", "#E65100", "#2E7D32"][i], alpha=0.85, capsize=3)
    ax.set_xticks(x + width)
    ax.set_xticklabels(graph_variants, fontsize=8)
    ax.set_ylabel("Score")
    ax.set_ylim(0.6, 1.0)
    ax.set_title("B. Graph Construction Ablation")
    ax.legend(fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    save_fig(fig, "fig5_ablation_study")


# ═══════════════════════════════════════════════════════════════════════════
# 6. UNCERTAINTY ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def fig6_uncertainty():
    """Uncertainty calibration: confidence vs accuracy, entropy distribution."""
    pred_path = os.path.join(BASE, "stacking_gnnmfg_gnnfcorr_xgb_uncertainty_predictions.csv")
    if not os.path.exists(pred_path):
        print("  Skipping fig6: uncertainty predictions not found")
        return

    df = pd.read_csv(pred_path)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Panel A: Confidence histogram (correct vs incorrect)
    ax = axes[0]
    correct = df[df["correct"] == 1]["confidence"]
    incorrect = df[df["correct"] == 0]["confidence"]
    ax.hist(correct, bins=20, alpha=0.7, label=f"Correct (n={len(correct)})", color="#2E7D32", edgecolor="white")
    ax.hist(incorrect, bins=20, alpha=0.7, label=f"Incorrect (n={len(incorrect)})", color="#C62828", edgecolor="white")
    ax.set_xlabel("Prediction Confidence")
    ax.set_ylabel("Count")
    ax.set_title("A. Confidence Distribution")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Calibration curve (confidence bins vs accuracy)
    ax = axes[1]
    bins = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
    bin_centers, bin_accs, bin_counts = [], [], []
    for lo, hi in bins:
        mask = (df["confidence"] >= lo) & (df["confidence"] < hi + 0.001)
        sub = df[mask]
        if len(sub) > 0:
            bin_centers.append((lo + hi) / 2)
            bin_accs.append(sub["correct"].mean())
            bin_counts.append(len(sub))

    ax.plot([0.5, 1.0], [0.5, 1.0], "k--", alpha=0.5, label="Perfect calibration")
    ax.plot(bin_centers, bin_accs, "o-", color="#4A90D9", markersize=8, linewidth=2, label="Model")
    for bc, ba, bn in zip(bin_centers, bin_accs, bin_counts):
        ax.annotate(f"n={bn}", (bc, ba), textcoords="offset points", xytext=(0, 10),
                    fontsize=8, ha="center")
    ax.set_xlabel("Mean Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("B. Calibration Curve")
    ax.set_xlim(0.45, 1.05)
    ax.set_ylim(0.45, 1.05)
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Entropy distribution
    ax = axes[2]
    ax.hist(df["entropy"], bins=30, color="#4527A0", alpha=0.7, edgecolor="white")
    ax.axvline(df["entropy"].median(), color="#E65100", linestyle="--", linewidth=1.5,
               label=f"Median = {df['entropy'].median():.3f}")
    ax.set_xlabel("Prediction Entropy")
    ax.set_ylabel("Count")
    ax.set_title("C. Entropy Distribution")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Export
    export = df[["gene_id", "true_label", "prediction", "probability", "confidence",
                 "entropy", "correct", "confidence_bin"]].copy()
    export.to_csv(os.path.join(SRC_DIR, "fig6_uncertainty.csv"), index=False)

    calib_df = pd.DataFrame({"bin_center": bin_centers, "accuracy": bin_accs, "count": bin_counts})
    calib_df.to_csv(os.path.join(SRC_DIR, "fig6_calibration_curve.csv"), index=False)

    fig.tight_layout()
    save_fig(fig, "fig6_uncertainty_analysis")



# ═══════════════════════════════════════════════════════════════════════════
# 7. STACKING ENSEMBLE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def fig7_stacking_analysis():
    """Stacking: base learner comparison and stacking improvement."""
    comp = pd.read_csv(os.path.join(BASE, "stacking_baseline_comparison_table.csv"))
    comp.to_csv(os.path.join(SRC_DIR, "fig7_stacking_comparison.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # Panel A: AUC comparison (baselines vs stacking)
    ax = axes[0]
    # Parse mean ± std from string format
    def parse_mean_std(s):
        parts = str(s).split("±")
        return float(parts[0].strip()), float(parts[1].strip()) if len(parts) > 1 else 0.0

    models = comp["Model"].values
    types = comp["Type"].values
    auc_vals = [parse_mean_std(v) for v in comp["AUC"].values]

    colors_type = {"Baseline": "#4A90D9", "Stacking": "#C62828"}
    y_pos = np.arange(len(models))

    for i, (model, typ, (mean, std)) in enumerate(zip(models, types, auc_vals)):
        ax.barh(i, mean, xerr=std, height=0.6, color=colors_type.get(typ, "#999"),
                alpha=0.85, capsize=3, edgecolor="white")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, fontsize=8)
    ax.set_xlabel("AUC")
    ax.set_xlim(0.9, 0.98)
    ax.set_title("A. AUC: Baselines vs Stacking Ensembles")
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(handles=[
        mpatches.Patch(color="#4A90D9", label="Baseline"),
        mpatches.Patch(color="#C62828", label="Stacking"),
    ], loc="lower right")

    # Panel B: F1 comparison
    ax = axes[1]
    f1_vals = [parse_mean_std(v) for v in comp["F1"].values]
    for i, (model, typ, (mean, std)) in enumerate(zip(models, types, f1_vals)):
        ax.barh(i, mean, xerr=std, height=0.6, color=colors_type.get(typ, "#999"),
                alpha=0.85, capsize=3, edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, fontsize=8)
    ax.set_xlabel("F1 Score")
    ax.set_xlim(0.85, 0.96)
    ax.set_title("B. F1: Baselines vs Stacking Ensembles")
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    save_fig(fig, "fig7_stacking_analysis")


# ═══════════════════════════════════════════════════════════════════════════
# 8. ROC CURVES (per model)
# ═══════════════════════════════════════════════════════════════════════════

def fig8_roc_curves():
    """ROC curves from prediction files."""
    from sklearn.metrics import roc_curve, auc as sk_auc

    pred_files = {
        "XGBoost": ("ml_predictions.csv", "XGBoost"),
        "RandomForest": ("ml_predictions.csv", "RandomForest"),
        "SVM": ("ml_predictions.csv", "SVM"),
        "LSTM": ("ml_predictions.csv", "LSTM"),
        "CNN": ("ml_predictions.csv", "CNN"),
        "Stacking": ("stacking_gnnmfg_gnnfcorr_xgb_predictions.csv", None),
    }

    fig, ax = plt.subplots(figsize=(7, 6))
    roc_data = []

    colors_roc = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#F0E442", "#000000"]

    for (name, (fname, method_filter)), color in zip(pred_files.items(), colors_roc):
        path = os.path.join(BASE, fname)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        if method_filter:
            df = df[df["method"] == method_filter]

        if "probability" not in df.columns:
            continue

        y_true = df["true_label"].values
        y_prob = df["probability"].values
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = sk_auc(fpr, tpr)

        ax.plot(fpr, tpr, color=color, linewidth=2 if name == "Stacking" else 1.5,
                label=f"{name} (AUC={roc_auc:.3f})", alpha=0.9)

        for f, t in zip(fpr, tpr):
            roc_data.append({"method": name, "fpr": f, "tpr": t, "auc": roc_auc})

    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (All Folds Pooled)")
    ax.legend(loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    pd.DataFrame(roc_data).to_csv(os.path.join(SRC_DIR, "fig8_roc_curves.csv"), index=False)
    save_fig(fig, "fig8_roc_curves")


# ═══════════════════════════════════════════════════════════════════════════
# 9. CONFUSION MATRICES
# ═══════════════════════════════════════════════════════════════════════════

def fig9_confusion_matrices():
    """Confusion matrices for key models."""
    from sklearn.metrics import confusion_matrix

    models = {
        "XGBoost": ("ml_predictions.csv", "XGBoost"),
        "GNN-MFG": ("lstm_gnn_matched5_fusion_mfg_predictions.csv", None),
        "Stacking": ("stacking_gnnmfg_gnnfcorr_xgb_predictions.csv", None),
    }

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    cm_export = []

    for ax, (name, (fname, method_filter)) in zip(axes, models.items()):
        path = os.path.join(BASE, fname)
        if not os.path.exists(path):
            ax.set_title(f"{name}\n(data not found)")
            continue
        df = pd.read_csv(path)
        if method_filter:
            df = df[df["method"] == method_filter]

        y_true = df["true_label"].values
        y_pred = df["prediction"].values
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

        im = ax.imshow(cm, cmap="Blues", aspect="auto")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=14, fontweight="bold",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Essential", "Non-essential"])
        ax.set_yticklabels(["Essential", "Non-essential"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(name)

        cm_export.append({"model": name, "TP": cm[1, 1], "TN": cm[0, 0],
                          "FP": cm[0, 1], "FN": cm[1, 0]})

    pd.DataFrame(cm_export).to_csv(os.path.join(SRC_DIR, "fig9_confusion_matrices.csv"), index=False)
    fig.tight_layout()
    save_fig(fig, "fig9_confusion_matrices")



# ═══════════════════════════════════════════════════════════════════════════
#  BIOLOGY ANALYSIS FIGURES
# ═══════════════════════════════════════════════════════════════════════════

# ── B1. XGBoost SHAP Top Reactions ─────────────────────────────────────────

def bio1_xgb_shap_top_reactions():
    """Top-30 reactions by mean |SHAP| from XGBoost — horizontal bar chart."""
    path = os.path.join(BASE, "interpretability_xgb_shap_global.csv")
    if not os.path.exists(path):
        print("  Skipping bio1: XGB SHAP global not found")
        return
    df = pd.read_csv(path).head(30)
    df = df.sort_values("mean_abs_shap", ascending=True)  # for horizontal bar

    fig, ax = plt.subplots(figsize=(8, 9))
    y = np.arange(len(df))
    ax.barh(y, df["mean_abs_shap"], xerr=df["std_abs_shap"],
            color="#009E73", alpha=0.85, capsize=2, edgecolor="white", height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{rid}\n({rn[:30]})" if len(rn) > 30 else f"{rid}\n({rn})"
                        for rid, rn in zip(df["reaction_id"], df["reaction_name"])],
                       fontsize=7)
    ax.set_xlabel("Mean |SHAP Value|")
    ax.set_title("Top 30 Reactions by XGBoost SHAP Importance")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    df.to_csv(os.path.join(SRC_DIR, "bio1_xgb_shap_top30.csv"), index=False)
    fig.tight_layout()
    save_fig(fig, "bio1_xgb_shap_top_reactions", subdir=BIO_DIR)


# ── B2. GNN Node Importance Top Reactions ──────────────────────────────────

def bio2_gnn_importance_top_reactions():
    """Top-30 reactions by GNN gradient × input importance."""
    path = os.path.join(BASE, "interpretability_gnn_global_importance.csv")
    if not os.path.exists(path):
        print("  Skipping bio2: GNN global importance not found")
        return
    df = pd.read_csv(path).head(30)
    df = df.sort_values("mean_importance", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 9))
    y = np.arange(len(df))
    ax.barh(y, df["mean_importance"], xerr=df["std_importance"],
            color="#D55E00", alpha=0.85, capsize=2, edgecolor="white", height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{rid}\n({rn[:30]})" if len(rn) > 30 else f"{rid}\n({rn})"
                        for rid, rn in zip(df["reaction_id"], df["reaction_name"])],
                       fontsize=7)
    ax.set_xlabel("Mean Node Importance (|grad × input|)")
    ax.set_title("Top 30 Reactions by GNN Node Importance")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    df.to_csv(os.path.join(SRC_DIR, "bio2_gnn_importance_top30.csv"), index=False)
    fig.tight_layout()
    save_fig(fig, "bio2_gnn_node_importance_top_reactions", subdir=BIO_DIR)


# ── B3. GNN vs XGBoost Comparison ─────────────────────────────────────────

def bio3_gnn_vs_xgb_comparison():
    """Side-by-side comparison of GNN and XGBoost top reactions + overlap."""
    gnn_path = os.path.join(BASE, "interpretability_gnn_global_importance.csv")
    xgb_path = os.path.join(BASE, "interpretability_xgb_shap_global.csv")
    if not os.path.exists(gnn_path) or not os.path.exists(xgb_path):
        print("  Skipping bio3: interpretability files not found")
        return

    gnn = pd.read_csv(gnn_path)
    xgb = pd.read_csv(xgb_path)

    top_k = 50
    gnn_top = set(gnn.head(top_k)["reaction_id"])
    xgb_top = set(xgb.head(top_k)["reaction_id"])
    overlap = gnn_top & xgb_top
    gnn_only = gnn_top - xgb_top
    xgb_only = xgb_top - gnn_top

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    # Panel A: Rank correlation scatter
    ax = axes[0]
    merged = gnn[["reaction_id", "rank"]].rename(columns={"rank": "gnn_rank"}).merge(
        xgb[["reaction_id", "rank"]].rename(columns={"rank": "xgb_rank"}),
        on="reaction_id"
    )
    merged.to_csv(os.path.join(SRC_DIR, "bio3_rank_correlation.csv"), index=False)

    ax.scatter(merged["gnn_rank"], merged["xgb_rank"], alpha=0.3, s=10, color="#4A90D9")
    # Highlight top-50 overlap
    top_merged = merged[(merged["gnn_rank"] <= top_k) | (merged["xgb_rank"] <= top_k)]
    in_overlap = top_merged[top_merged["reaction_id"].isin(overlap)]
    ax.scatter(in_overlap["gnn_rank"], in_overlap["xgb_rank"], color="#C62828", s=30,
               zorder=5, label=f"Top-{top_k} overlap (n={len(overlap)})")
    ax.plot([0, 1568], [0, 1568], "k--", alpha=0.3)
    ax.set_xlabel("GNN Importance Rank")
    ax.set_ylabel("XGBoost SHAP Rank")
    ax.set_title("A. Rank Correlation: GNN vs XGBoost")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    from scipy.stats import spearmanr
    rho, pval = spearmanr(merged["gnn_rank"], merged["xgb_rank"])
    ax.text(0.05, 0.95, f"Spearman ρ = {rho:.3f}\np = {pval:.2e}",
            transform=ax.transAxes, fontsize=9, va="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    # Panel B: Venn-like bar showing overlap
    ax = axes[1]
    categories = [f"GNN only\n(n={len(gnn_only)})", f"Overlap\n(n={len(overlap)})",
                  f"XGBoost only\n(n={len(xgb_only)})"]
    counts = [len(gnn_only), len(overlap), len(xgb_only)]
    bar_colors = ["#D55E00", "#4527A0", "#009E73"]
    bars = ax.bar(categories, counts, color=bar_colors, alpha=0.85, edgecolor="white", width=0.6)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(count), ha="center", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Reactions")
    ax.set_title(f"B. Top-{top_k} Reaction Overlap")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    save_fig(fig, "bio3_gnn_vs_xgb_comparison", subdir=BIO_DIR)


# ── B4. Per-Gene SHAP Heatmap (top genes × top reactions) ─────────────────

def bio4_shap_heatmap():
    """Heatmap of SHAP values for top reactions across misclassified + high-confidence genes."""
    per_gene_path = os.path.join(BASE, "interpretability_xgb_shap_per_gene.csv")
    global_path = os.path.join(BASE, "interpretability_xgb_shap_global.csv")
    if not os.path.exists(per_gene_path) or not os.path.exists(global_path):
        print("  Skipping bio4: SHAP per-gene data not found")
        return

    top_rxns = pd.read_csv(global_path).head(20)["reaction_id"].tolist()
    pg = pd.read_csv(per_gene_path)
    pg_top = pg[pg["reaction_id"].isin(top_rxns)]

    # Average SHAP across folds per gene × reaction
    pivot = pg_top.groupby(["gene_id", "reaction_id"])["shap_value"].mean().unstack(fill_value=0)
    pivot = pivot[top_rxns]  # reorder columns

    # Get labels
    labels_path = os.path.join(BASE, "essential_genes.txt")
    ess_genes = set()
    if os.path.exists(labels_path):
        with open(labels_path) as f:
            ess_genes = {l.strip() for l in f if l.strip()}

    # Select interesting genes: top 15 essential + top 15 non-essential by SHAP magnitude
    gene_mag = pivot.abs().sum(axis=1).sort_values(ascending=False)
    ess_genes_in = [g for g in gene_mag.index if g in ess_genes][:15]
    noness_genes_in = [g for g in gene_mag.index if g not in ess_genes][:15]
    selected = ess_genes_in + noness_genes_in
    pivot_sel = pivot.loc[selected]

    # Export
    pivot_sel.to_csv(os.path.join(SRC_DIR, "bio4_shap_heatmap.csv"))

    fig, ax = plt.subplots(figsize=(14, 8))
    vmax = pivot_sel.abs().values.max()
    im = ax.imshow(pivot_sel.values, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(top_rxns)))
    ax.set_xticklabels(top_rxns, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(selected)))

    # Color gene labels by essentiality
    ylabels = []
    for g in selected:
        label = f"● {g}" if g in ess_genes else f"○ {g}"
        ylabels.append(label)
    ax.set_yticklabels(ylabels, fontsize=7)
    for i, g in enumerate(selected):
        color = "#C62828" if g in ess_genes else "#2E7D32"
        ax.get_yticklabels()[i].set_color(color)

    plt.colorbar(im, ax=ax, label="SHAP Value", shrink=0.8)
    ax.set_title("XGBoost SHAP Values: Top Reactions × Selected Genes\n"
                 "(● Essential  ○ Non-essential)")
    ax.set_xlabel("Reaction")
    ax.set_ylabel("Gene")

    fig.tight_layout()
    save_fig(fig, "bio4_shap_heatmap", subdir=BIO_DIR)


# ── B5. Essential vs Non-essential SHAP Distribution ───────────────────────

def bio5_shap_by_essentiality():
    """Distribution of SHAP values for top reactions, split by gene essentiality."""
    per_gene_path = os.path.join(BASE, "interpretability_xgb_shap_per_gene.csv")
    global_path = os.path.join(BASE, "interpretability_xgb_shap_global.csv")
    if not os.path.exists(per_gene_path):
        print("  Skipping bio5: SHAP per-gene data not found")
        return

    top_rxns = pd.read_csv(global_path).head(6)["reaction_id"].tolist()
    pg = pd.read_csv(per_gene_path)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    export_rows = []

    for ax, rxn in zip(axes.flat, top_rxns):
        sub = pg[pg["reaction_id"] == rxn]
        # Average across folds
        gene_avg = sub.groupby(["gene_id", "true_label"])["shap_value"].mean().reset_index()

        ess = gene_avg[gene_avg["true_label"] == 0]["shap_value"]
        noness = gene_avg[gene_avg["true_label"] == 1]["shap_value"]

        parts = ax.violinplot([ess.values, noness.values], positions=[0, 1], showmeans=True, showmedians=True)
        for i, pc in enumerate(parts["bodies"]):
            pc.set_facecolor(["#C62828", "#2E7D32"][i])
            pc.set_alpha(0.6)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Essential", "Non-essential"])
        ax.set_ylabel("SHAP Value")
        ax.set_title(rxn, fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for _, row in gene_avg.iterrows():
            export_rows.append({"reaction_id": rxn, "gene_id": row["gene_id"],
                                "true_label": int(row["true_label"]),
                                "mean_shap_value": row["shap_value"]})

    pd.DataFrame(export_rows).to_csv(os.path.join(SRC_DIR, "bio5_shap_by_essentiality.csv"), index=False)
    fig.suptitle("SHAP Value Distribution: Essential vs Non-essential Genes", fontsize=12, y=1.02)
    fig.tight_layout()
    save_fig(fig, "bio5_shap_by_essentiality", subdir=BIO_DIR)


# ── B6. GNN Importance by Essentiality ─────────────────────────────────────

def bio6_gnn_importance_by_essentiality():
    """GNN node importance: essential vs non-essential genes for top reactions."""
    per_gene_path = os.path.join(BASE, "interpretability_gnn_node_importance_per_gene.csv")
    global_path = os.path.join(BASE, "interpretability_gnn_global_importance.csv")
    if not os.path.exists(per_gene_path):
        print("  Skipping bio6: GNN per-gene data not found")
        return

    top_rxns = pd.read_csv(global_path).head(6)["reaction_id"].tolist()
    pg = pd.read_csv(per_gene_path)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    export_rows = []

    for ax, rxn in zip(axes.flat, top_rxns):
        sub = pg[pg["reaction_id"] == rxn]
        gene_avg = sub.groupby(["gene_id", "true_label"])["importance"].mean().reset_index()

        ess = gene_avg[gene_avg["true_label"] == 0]["importance"]
        noness = gene_avg[gene_avg["true_label"] == 1]["importance"]

        bp = ax.boxplot([ess.values, noness.values], tick_labels=["Essential", "Non-essential"],
                        patch_artist=True, widths=0.5)
        bp["boxes"][0].set_facecolor("#C62828")
        bp["boxes"][0].set_alpha(0.5)
        bp["boxes"][1].set_facecolor("#2E7D32")
        bp["boxes"][1].set_alpha(0.5)

        ax.set_ylabel("Node Importance")
        ax.set_title(rxn, fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for _, row in gene_avg.iterrows():
            export_rows.append({"reaction_id": rxn, "gene_id": row["gene_id"],
                                "true_label": int(row["true_label"]),
                                "mean_importance": row["importance"]})

    pd.DataFrame(export_rows).to_csv(os.path.join(SRC_DIR, "bio6_gnn_importance_by_essentiality.csv"), index=False)
    fig.suptitle("GNN Node Importance: Essential vs Non-essential Genes", fontsize=12, y=1.02)
    fig.tight_layout()
    save_fig(fig, "bio6_gnn_importance_by_essentiality", subdir=BIO_DIR)


# ── B7. Metabolic Pathway Enrichment (reaction category analysis) ──────────

def bio7_pathway_enrichment():
    """Categorize top reactions by metabolic subsystem from COBRA model."""
    import cobra

    model_path = os.path.join(BASE, "ecGEM_irr_enz_constraint.json")
    gnn_path = os.path.join(BASE, "interpretability_gnn_global_importance.csv")
    xgb_path = os.path.join(BASE, "interpretability_xgb_shap_global.csv")

    if not all(os.path.exists(p) for p in [model_path, gnn_path, xgb_path]):
        print("  Skipping bio7: required files not found")
        return

    model = cobra.io.load_json_model(model_path)
    rxn_subsystem = {}
    for rxn in model.reactions:
        ss = rxn.subsystem if rxn.subsystem else "Unassigned"
        rxn_subsystem[rxn.id] = ss

    gnn = pd.read_csv(gnn_path)
    xgb = pd.read_csv(xgb_path)

    top_k = 50

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    export_rows = []

    for ax, df, name, color in zip(axes, [gnn, xgb],
                                    ["GNN Node Importance", "XGBoost SHAP"],
                                    ["#D55E00", "#009E73"]):
        top = df.head(top_k).copy()
        top["subsystem"] = top["reaction_id"].map(rxn_subsystem).fillna("Unassigned")

        counts = top["subsystem"].value_counts().head(15)
        counts = counts.sort_values(ascending=True)

        y = np.arange(len(counts))
        ax.barh(y, counts.values, color=color, alpha=0.85, edgecolor="white", height=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(counts.index, fontsize=8)
        ax.set_xlabel("Number of Reactions in Top 50")
        ax.set_title(f"{name}\nTop-{top_k} by Subsystem")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for ss, cnt in counts.items():
            export_rows.append({"method": name, "subsystem": ss, "count": cnt})

    pd.DataFrame(export_rows).to_csv(os.path.join(SRC_DIR, "bio7_pathway_enrichment.csv"), index=False)

    # Also export full reaction → subsystem mapping for top reactions
    all_top = pd.concat([
        gnn.head(top_k)[["reaction_id", "reaction_name"]].assign(method="GNN"),
        xgb.head(top_k)[["reaction_id", "reaction_name"]].assign(method="XGBoost"),
    ])
    all_top["subsystem"] = all_top["reaction_id"].map(rxn_subsystem).fillna("Unassigned")
    all_top.to_csv(os.path.join(SRC_DIR, "bio7_top_reactions_subsystems.csv"), index=False)

    fig.tight_layout()
    save_fig(fig, "bio7_pathway_enrichment", subdir=BIO_DIR)



# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("Generating figures...")
    print("=" * 60)

    # Model analysis figures → figures/
    print("\n── Model Analysis ──")
    fig1_model_architecture()
    fig2_performance_comparison()
    fig3_per_fold_performance()
    fig4_cv_robustness()
    fig5_ablation()
    fig6_uncertainty()
    fig7_stacking_analysis()
    fig8_roc_curves()
    fig9_confusion_matrices()

    # Biology analysis figures → figures/biology_analysis/
    print("\n── Biology Analysis ──")
    bio1_xgb_shap_top_reactions()
    bio2_gnn_importance_top_reactions()
    bio3_gnn_vs_xgb_comparison()
    bio4_shap_heatmap()
    bio5_shap_by_essentiality()
    bio6_gnn_importance_by_essentiality()
    bio7_pathway_enrichment()

    print("\n" + "=" * 60)
    print("All figures saved.")
    print(f"  Figures:      {FIG_DIR}/")
    print(f"  Biology:      {BIO_DIR}/")
    print(f"  Source data:  {SRC_DIR}/")
    print("=" * 60)
