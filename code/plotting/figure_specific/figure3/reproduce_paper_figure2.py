import os
import textwrap
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

try:
    from adjustText import adjust_text
except ImportError:
    adjust_text = None

warnings.filterwarnings("ignore", category=FutureWarning)

BASE_FINAL = "/home/huangjiesheng/flux_sampling/Synechocystis sp/final"
BASELINES_DIR = os.path.join(BASE_FINAL, "baselines")
OUR_DIR = os.path.join(BASE_FINAL, "our_model")
OUT_DIR = os.path.join(BASE_FINAL, "test")
INTERP_DIR = "/home/huangjiesheng/flux_sampling/Synechocystis sp"

STACK_METHOD = "Stack(logreg):gnn_mfg+gnn_fcorr+xgb"
ML_METHODS = ["RandomForest", "SVM", "XGBoost", "CNN", "LSTM"]
PANEL_A_ORDER = ["Naive", "FBA", *ML_METHODS, "GNN-MFG", "GNN-Fcorr", STACK_METHOD]
PANEL_B_ORDER = ["Naive", "XGBoost", "GNN-MFG", "GNN-Fcorr", STACK_METHOD]

DISPLAY = {
    "Naive": "Naive",
    "FBA": "FBA",
    "RandomForest": "RF",
    "SVM": "SVM",
    "XGBoost": "XGB",
    "CNN": "CNN",
    "LSTM": "LSTM",
    "GNN-MFG": "MFG-GNN",
    "GNN-Fcorr": "Fcorr-GNN",
    STACK_METHOD: "Stack",
}
COLORS = {
    "Naive": "#9E9E9E",
    "FBA": "#616161",
    "RandomForest": "#E69F00",
    "SVM": "#56B4E9",
    "XGBoost": "#009E73",
    "CNN": "#F0E442",
    "LSTM": "#0072B2",
    "GNN-MFG": "#D55E00",
    "GNN-Fcorr": "#CC79A7",
    STACK_METHOD: "#000000",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})


def ensure_out_dir():
    os.makedirs(OUT_DIR, exist_ok=True)



def _panel_letter(ax, letter: str):
    ax.text(-0.12, 1.03, letter, transform=ax.transAxes, fontsize=13, fontweight="bold")



def save_fig(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"{stem}.{ext}"))
    plt.close(fig)



def sem(series: pd.Series) -> float:
    vals = pd.Series(series).dropna().astype(float)
    if len(vals) <= 1:
        return 0.0
    return float(vals.std(ddof=1) / np.sqrt(len(vals)))



def tidy_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.24)



def load_predictions() -> pd.DataFrame:
    frames = []

    stack = pd.read_csv(os.path.join(OUR_DIR, "our_model_predictions.csv"))
    stack = stack.copy()
    stack["method"] = STACK_METHOD
    frames.append(stack)

    ml = pd.read_csv(os.path.join(BASELINES_DIR, "baseline_ml_predictions.csv"))
    if "model" in ml.columns and "method" not in ml.columns:
        ml = ml.rename(columns={"model": "method"})
    frames.append(ml)

    gnn_mfg = pd.read_csv(os.path.join(BASELINES_DIR, "baseline_gnn_mfg_predictions.csv"))
    gnn_mfg = gnn_mfg.copy()
    gnn_mfg["method"] = "GNN-MFG"
    frames.append(gnn_mfg)

    gnn_fcorr = pd.read_csv(os.path.join(BASELINES_DIR, "baseline_gnn_fcorr_predictions.csv"))
    gnn_fcorr = gnn_fcorr.copy()
    gnn_fcorr["method"] = "GNN-Fcorr"
    frames.append(gnn_fcorr)

    pred = pd.concat(frames, ignore_index=True)
    pred["correct"] = (pred["prediction"] == pred["true_label"]).astype(int)
    pred["display"] = pred["method"].map(DISPLAY).fillna(pred["method"])
    return pred



def load_stack_sample_predictions() -> pd.DataFrame:
    sample_path = os.path.join(OUR_DIR, "our_model_sample_predictions.csv")
    if not os.path.exists(sample_path):
        raise FileNotFoundError(
            f"Missing sample-level stack predictions: {sample_path}. "
            "Generate sample-level inference exports before reproducing Figure 2 panel c."
        )

    sample_pred = pd.read_csv(sample_path)
    required = {"fold", "gene_id", "sample_idx", "true_label", "prediction", "probability"}
    missing = required.difference(sample_pred.columns)
    if missing:
        raise ValueError(f"Sample prediction file is missing required columns: {sorted(missing)}")

    sample_pred = sample_pred.copy()
    sample_pred["method"] = STACK_METHOD
    sample_pred["correct"] = (sample_pred["prediction"] == sample_pred["true_label"]).astype(int)
    sample_pred["sample_idx"] = sample_pred["sample_idx"].astype(int)
    return sample_pred



def _binary_roc_curve(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    order = np.argsort(-y_score, kind="mergesort")
    y_true = y_true[order]
    y_score = y_score[order]

    pos = int((y_true == 1).sum())
    neg = int((y_true == 0).sum())
    if pos == 0 or neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])

    tpr = [0.0]
    fpr = [0.0]
    tp = 0
    fp = 0
    idx = 0
    while idx < len(y_score):
        score = y_score[idx]
        while idx < len(y_score) and y_score[idx] == score:
            if y_true[idx] == 1:
                tp += 1
            else:
                fp += 1
            idx += 1
        tpr.append(tp / pos)
        fpr.append(fp / neg)

    if fpr[-1] != 1.0 or tpr[-1] != 1.0:
        fpr.append(1.0)
        tpr.append(1.0)
    return np.asarray(fpr), np.asarray(tpr)



def _binary_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=float)
    start = 0
    while start < len(sorted_scores):
        end = start + 1
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        avg_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = avg_rank
        start = end
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))



def build_naive_predictions(reference_df: pd.DataFrame) -> pd.DataFrame:
    base = (
        reference_df[["fold", "gene_id", "true_label"]]
        .drop_duplicates()
        .sort_values(["fold", "gene_id"])
        .reset_index(drop=True)
    )
    naive_parts = []
    for fold, sub in base.groupby("fold", sort=True):
        sub = sub.copy().reset_index(drop=True)
        positive_rate = float(sub["true_label"].mean())
        if len(sub) == 0:
            continue
        threshold = 1.0 - positive_rate
        score_rank = (np.arange(len(sub)) + 0.5) / len(sub)
        sub["probability"] = score_rank
        sub["prediction"] = (sub["probability"] >= threshold).astype(int)
        sub["method"] = "Naive"
        sub["correct"] = (sub["prediction"] == sub["true_label"]).astype(int)
        sub["display"] = DISPLAY["Naive"]
        sub["naive_positive_rate"] = positive_rate
        naive_parts.append(sub)

    naive = pd.concat(naive_parts, ignore_index=True) if naive_parts else base.iloc[0:0].copy()
    return naive



def per_fold_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fold, sub in df.groupby("fold"):
        tp = int(((sub["true_label"] == 1) & (sub["prediction"] == 1)).sum())
        tn = int(((sub["true_label"] == 0) & (sub["prediction"] == 0)).sum())
        fp = int(((sub["true_label"] == 0) & (sub["prediction"] == 1)).sum())
        fn = int(((sub["true_label"] == 1) & (sub["prediction"] == 0)).sum())
        total = len(sub)
        accuracy = (tp + tn) / total if total else np.nan
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        essential_acc = tp / (tp + fn) if (tp + fn) else np.nan
        nonessential_acc = tn / (tn + fp) if (tn + fp) else np.nan
        rows.append({
            "fold": int(fold),
            "n": total,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "essential_accuracy": essential_acc,
            "nonessential_accuracy": nonessential_acc,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
        })
    return pd.DataFrame(rows)



def panel_a_source(pred: pd.DataFrame, naive_pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    curve_rows = []

    for method in ["Naive", *ML_METHODS, "GNN-MFG", "GNN-Fcorr", STACK_METHOD]:
        sub = naive_pred if method == "Naive" else pred.loc[pred["method"] == method].copy()
        if sub.empty:
            continue
        fold_metrics = per_fold_metrics(sub)
        fold_metrics.insert(0, "method", method)
        fold_metrics.insert(1, "display", DISPLAY[method])
        fold_metrics.to_csv(os.path.join(OUT_DIR, f"panel_a_{method.replace(':', '_').replace('+', '_')}_per_fold.csv"), index=False)

        auc_values = []
        for fold, fold_sub in sub.groupby("fold"):
            y_true = fold_sub["true_label"].astype(int).to_numpy()
            y_score = fold_sub["probability"].astype(float).to_numpy()
            auc = _binary_auc(y_true, y_score)
            auc_values.append(auc)
            fpr, tpr = _binary_roc_curve(y_true, y_score)
            curve_rows.append(pd.DataFrame({
                "method": method,
                "display": DISPLAY[method],
                "fold": int(fold),
                "fpr": fpr,
                "tpr": tpr,
                "auc": auc,
            }))

        rows.append({
            "method": method,
            "display": DISPLAY[method],
            "mean_accuracy": fold_metrics["accuracy"].mean(),
            "se_accuracy": sem(fold_metrics["accuracy"]),
            "mean_precision": fold_metrics["precision"].mean(),
            "se_precision": sem(fold_metrics["precision"]),
            "mean_recall": fold_metrics["recall"].mean(),
            "se_recall": sem(fold_metrics["recall"]),
            "mean_f1": fold_metrics["f1"].mean(),
            "se_f1": sem(fold_metrics["f1"]),
            "mean_auc": float(pd.Series(auc_values).mean()),
            "se_auc": sem(pd.Series(auc_values)),
            "n_folds": len(fold_metrics),
            "source": "prediction-level recomputation",
        })

    fba = pd.read_csv(os.path.join(BASELINES_DIR, "baseline_fba_results.csv"))
    fba_pred_path = os.path.join(BASELINES_DIR, "baseline_ecfba_predictions.csv")
    fba_auc = np.nan
    if os.path.exists(fba_pred_path):
        fba_pred = pd.read_csv(fba_pred_path).copy()
        fba_pred["true_label_binary"] = (fba_pred["true_label_str"].astype(str).str.lower() == "essential").astype(int)
        fba_pred["essential_score"] = 1.0 - fba_pred["relative_biomass"].clip(lower=0.0, upper=1.0)
        fba_auc = _binary_auc(fba_pred["true_label_binary"].to_numpy(), fba_pred["essential_score"].to_numpy())
        fpr, tpr = _binary_roc_curve(fba_pred["true_label_binary"].to_numpy(), fba_pred["essential_score"].to_numpy())
        curve_rows.append(pd.DataFrame({
            "method": "FBA",
            "display": DISPLAY["FBA"],
            "fold": 1,
            "fpr": fpr,
            "tpr": tpr,
            "auc": fba_auc,
        }))

    rows.append({
        "method": "FBA",
        "display": DISPLAY["FBA"],
        "mean_accuracy": float(fba["accuracy"].iloc[0]),
        "se_accuracy": 0.0,
        "mean_precision": float(fba["precision"].iloc[0]) if "precision" in fba.columns else np.nan,
        "se_precision": 0.0,
        "mean_recall": float(fba["recall"].iloc[0]) if "recall" in fba.columns else np.nan,
        "se_recall": 0.0,
        "mean_f1": float(fba["f1"].iloc[0]) if "f1" in fba.columns else np.nan,
        "se_f1": 0.0,
        "mean_auc": fba_auc,
        "se_auc": 0.0,
        "n_folds": 1,
        "source": "baseline_fba_results.csv",
    })

    out = pd.DataFrame(rows)
    out["order"] = out["method"].map({m: i for i, m in enumerate(PANEL_A_ORDER)})
    out = out.sort_values("order").drop(columns="order")
    out.to_csv(os.path.join(OUT_DIR, "panel_a_overall_accuracy_summary.csv"), index=False)

    if curve_rows:
        curves = pd.concat(curve_rows, ignore_index=True)
        curves.to_csv(os.path.join(OUT_DIR, "panel_a_roc_curve_points.csv"), index=False)
    return out



def panel_b_source(pred: pd.DataFrame, naive_pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in PANEL_B_ORDER:
        sub = naive_pred if method == "Naive" else pred.loc[pred["method"] == method]
        fold_metrics = per_fold_metrics(sub)
        for class_name, metric_col in [("essential", "essential_accuracy"), ("nonessential", "nonessential_accuracy")]:
            rows.append({
                "method": method,
                "display": DISPLAY[method],
                "class": class_name,
                "mean_accuracy": fold_metrics[metric_col].mean(),
                "se_accuracy": sem(fold_metrics[metric_col]),
                "n_folds": len(fold_metrics),
            })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "panel_b_class_accuracy_summary.csv"), index=False)
    return out



def panel_c_sources() -> dict[str, pd.DataFrame]:
    sample_pred = load_stack_sample_predictions().copy()
    if "fold" in sample_pred.columns:
        fold_values = sorted(sample_pred["fold"].dropna().astype(int).unique().tolist())
        target_fold = 3 if 3 in fold_values else fold_values[-1]
        sample_pred = sample_pred.loc[sample_pred["fold"].astype(int) == target_fold].copy()
    else:
        target_fold = np.nan

    sample_pred["sample_idx"] = sample_pred["sample_idx"].astype(int)
    sample_pred["prediction_score"] = sample_pred["probability"].astype(float)
    sample_pred["predicted_label"] = (sample_pred["prediction_score"] >= 0.5).astype(int)
    sample_pred["correct"] = (sample_pred["predicted_label"] == sample_pred["true_label"]).astype(int)
    sample_pred["gene_group"] = sample_pred["true_label"].map({1: "essential", 0: "nonessential"})
    sample_pred["correctness"] = sample_pred["correct"].map({1: "correct", 0: "incorrect"})

    gene_summary = (
        sample_pred.groupby(["gene_id", "true_label", "gene_group"], as_index=False)
        .agg(
            mean_prediction_score=("prediction_score", "mean"),
            median_prediction_score=("prediction_score", "median"),
            min_prediction_score=("prediction_score", "min"),
            max_prediction_score=("prediction_score", "max"),
            score_std=("prediction_score", "std"),
            sample_count=("sample_idx", "nunique"),
            correct_fraction=("correct", "mean"),
            majority_predicted_label=("predicted_label", lambda s: int(round(float(pd.Series(s).mean())))),
        )
    )
    gene_summary["score_std"] = gene_summary["score_std"].fillna(0.0)
    gene_summary["score_spread"] = (
        gene_summary["max_prediction_score"] - gene_summary["min_prediction_score"]
    )
    gene_summary["majority_predicted_class"] = gene_summary["majority_predicted_label"].map(
        {1: "essential", 0: "nonessential"}
    )
    gene_summary["correctness"] = np.where(
        gene_summary["majority_predicted_label"] == gene_summary["true_label"],
        "correct",
        "incorrect",
    )
    gene_summary["all_samples_agree"] = gene_summary["correct_fraction"].isin([0.0, 1.0])

    gene_summary = gene_summary.sort_values(
        ["true_label", "correctness", "mean_prediction_score", "gene_id"],
        ascending=[False, True, False, True],
    ).reset_index(drop=True)
    gene_summary["sort_position"] = np.arange(1, len(gene_summary) + 1)
    gene_summary["gene_order"] = gene_summary["sort_position"]

    sample_pred = sample_pred.merge(
        gene_summary[
            [
                "gene_id",
                "mean_prediction_score",
                "median_prediction_score",
                "score_std",
                "score_spread",
                "sample_count",
                "majority_predicted_label",
                "majority_predicted_class",
                "correctness",
                "sort_position",
                "gene_order",
            ]
        ].rename(columns={"correctness": "gene_correctness"}),
        on="gene_id",
        how="left",
    )
    sample_pred["correctness"] = sample_pred["gene_correctness"]
    sample_pred = sample_pred.sort_values(["gene_order", "sample_idx"]).reset_index(drop=True)
    sample_pred["sample_rank"] = sample_pred.groupby("gene_id")["prediction_score"].rank(
        method="first", ascending=True
    ).astype(int)

    heatmap_export = sample_pred[
        [
            "fold",
            "gene_id",
            "gene_group",
            "true_label",
            "sample_idx",
            "sample_rank",
            "prediction_score",
            "predicted_label",
            "prediction",
            "correct",
            "correctness",
            "majority_predicted_class",
            "gene_order",
        ]
    ].copy()
    heatmap_export.to_csv(os.path.join(OUT_DIR, "panel_c_prediction_heatmap.csv"), index=False)

    gene_summary_export = gene_summary[
        [
            "gene_id",
            "gene_group",
            "true_label",
            "sample_count",
            "mean_prediction_score",
            "median_prediction_score",
            "min_prediction_score",
            "max_prediction_score",
            "score_std",
            "score_spread",
            "majority_predicted_label",
            "majority_predicted_class",
            "correctness",
            "correct_fraction",
            "all_samples_agree",
            "sort_position",
        ]
    ].copy()
    gene_summary_export.insert(0, "fold", target_fold)
    gene_summary_export.to_csv(os.path.join(OUT_DIR, "panel_c_gene_score_summary.csv"), index=False)

    bin_edges = np.linspace(0.0, 1.0, 21)
    bin_labels = [f"{left:.2f}-{right:.2f}" for left, right in zip(bin_edges[:-1], bin_edges[1:])]
    sample_pred["score_bin"] = pd.cut(
        sample_pred["prediction_score"],
        bins=bin_edges,
        labels=bin_labels,
        include_lowest=True,
        right=True,
    )
    distribution_bins = (
        sample_pred.groupby(
            ["gene_id", "gene_group", "correctness", "gene_order", "score_bin"],
            as_index=False,
            observed=True,
        )
        .size()
        .rename(columns={"size": "bin_count"})
    )
    distribution_bins["bin_count"] = distribution_bins["bin_count"].fillna(0).astype(int)
    distribution_bins["bin_left"] = distribution_bins["score_bin"].astype(str).str.split("-").str[0].astype(float)
    distribution_bins["bin_right"] = distribution_bins["score_bin"].astype(str).str.split("-").str[1].astype(float)
    distribution_bins["bin_center"] = (distribution_bins["bin_left"] + distribution_bins["bin_right"]) / 2.0
    distribution_bins = distribution_bins.merge(
        gene_summary[["gene_id", "sample_count", "majority_predicted_class", "correct_fraction"]],
        on="gene_id",
        how="left",
    )
    distribution_bins["bin_density"] = distribution_bins["bin_count"] / distribution_bins["sample_count"].clip(lower=1)
    distribution_bins.to_csv(os.path.join(OUT_DIR, "panel_c_distribution_bins.csv"), index=False)

    essential_count = int((gene_summary["gene_group"] == "essential").sum())
    nonessential_count = int((gene_summary["gene_group"] == "nonessential").sum())
    incorrect_count = int((gene_summary["correctness"] == "incorrect").sum())

    return {
        "summary": gene_summary_export,
        "heatmap": heatmap_export,
        "bins": distribution_bins,
        "meta": pd.DataFrame(
            [
                {
                    "fold": target_fold,
                    "n_genes": len(gene_summary),
                    "n_essential": essential_count,
                    "n_nonessential": nonessential_count,
                    "n_incorrect": incorrect_count,
                }
            ]
        ),
    }



def panel_d_sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    gnn = pd.read_csv(os.path.join(INTERP_DIR, "interpretability_gnn_global_importance.csv"))
    xgb = pd.read_csv(os.path.join(INTERP_DIR, "interpretability_xgb_shap_global.csv"))
    summary = pd.read_csv(os.path.join(INTERP_DIR, "interpretability_top_reactions_summary.csv"))
    xgb_per_gene = pd.read_csv(os.path.join(INTERP_DIR, "interpretability_xgb_shap_per_gene.csv"))
    pathway_map = pd.read_csv(os.path.join(INTERP_DIR, "figures/source_data/fig3c_shap_beeswarm.csv"))

    gnn_top = gnn.head(12).copy()
    xgb_top = xgb.head(20).copy()
    summary_top = summary.head(20).copy()

    xgb_ranked_curve = xgb[["rank", "reaction_id", "reaction_name", "mean_abs_shap", "std_abs_shap"]].copy()
    xgb_ranked_curve.to_csv(os.path.join(OUT_DIR, "panel_d_xgb_ranked_curve.csv"), index=False)

    pathway_map = pathway_map[["reaction_id", "pathway"]].drop_duplicates()
    xgb_per_gene = xgb_per_gene.copy()
    xgb_per_gene["abs_shap"] = xgb_per_gene["shap_value"].abs()
    xgb_per_gene = xgb_per_gene.merge(pathway_map, on="reaction_id", how="left")
    xgb_per_gene["pathway"] = xgb_per_gene["pathway"].fillna("Other")

    top20_ids = xgb_top["reaction_id"].tolist()
    xgb_top20_fold = (
        xgb_per_gene.loc[xgb_per_gene["reaction_id"].isin(top20_ids)]
        .groupby(["fold", "reaction_id", "reaction_name", "pathway"], as_index=False)["abs_shap"]
        .mean()
        .rename(columns={"abs_shap": "mean_abs_shap"})
    )
    rank_map = xgb_top.set_index("reaction_id")["rank"].to_dict()
    xgb_top20_fold["rank"] = xgb_top20_fold["reaction_id"].map(rank_map)
    xgb_top20_fold = xgb_top20_fold.sort_values(["rank", "fold"])

    category_order = (
        xgb_top20_fold.groupby("pathway", as_index=False)["mean_abs_shap"]
        .mean()
        .sort_values("mean_abs_shap", ascending=False)["pathway"].tolist()
    )
    xgb_top20_category = xgb_top20_fold.copy()
    xgb_top20_category["pathway"] = pd.Categorical(xgb_top20_category["pathway"], categories=category_order, ordered=True)
    xgb_top20_category = xgb_top20_category.sort_values(["pathway", "rank", "fold"])

    gnn_top.to_csv(os.path.join(OUT_DIR, "panel_d_gnn_global_importance_top12.csv"), index=False)
    xgb_top.to_csv(os.path.join(OUT_DIR, "panel_d_xgb_global_shap_top20.csv"), index=False)
    summary_top.to_csv(os.path.join(OUT_DIR, "panel_d_top_reactions_summary_top20.csv"), index=False)
    xgb_top20_fold.to_csv(os.path.join(OUT_DIR, "panel_d_xgb_top20_fold_boxplot.csv"), index=False)
    xgb_top20_category.to_csv(os.path.join(OUT_DIR, "panel_d_xgb_top20_category_boxplot.csv"), index=False)
    return gnn_top, xgb_top, summary_top, xgb_ranked_curve, xgb_top20_category



def panel_e_source() -> pd.DataFrame:
    bins = pd.read_csv(os.path.join(OUR_DIR, "our_model_uncertainty_confidence_bins.csv"))
    bins = bins.loc[bins["n"].fillna(0) > 0].copy()
    bins["bin_label"] = bins["confidence_bin"].astype(str)
    bins.to_csv(os.path.join(OUT_DIR, "panel_e_confidence_bin_accuracy.csv"), index=False)
    return bins



def plot_panel_a(ax, src: pd.DataFrame):
    methods = ["Naive", "FBA", "SVM", "CNN", "XGBoost", "GNN-MFG", "GNN-Fcorr", STACK_METHOD]
    roc_path = os.path.join(OUT_DIR, "panel_a_roc_curve_points.csv")
    curves = pd.read_csv(roc_path) if os.path.exists(roc_path) else pd.DataFrame()

    ax.plot([0, 1], [0, 1], linestyle="--", color="#B5B5B5", linewidth=1.0, zorder=1)
    for method in methods:
        sub = curves.loc[curves["method"] == method].copy()
        if sub.empty:
            continue

        if method == "FBA":
            mean_curve = sub[["fpr", "tpr"]].drop_duplicates().sort_values("fpr")
            mean_auc = src.loc[src["method"] == method, "mean_auc"].iloc[0]
            se_auc = src.loc[src["method"] == method, "se_auc"].iloc[0]
        else:
            grid = np.linspace(0, 1, 201)
            fold_curves = []
            for _, fold_sub in sub.groupby("fold"):
                fold_sub = fold_sub.sort_values(["fpr", "tpr"]).drop_duplicates(subset=["fpr"], keep="last")
                interp_tpr = np.interp(grid, fold_sub["fpr"].to_numpy(), fold_sub["tpr"].to_numpy())
                interp_tpr[0] = 0.0
                interp_tpr[-1] = 1.0
                fold_curves.append(interp_tpr)
            mean_curve = pd.DataFrame({"fpr": grid, "tpr": np.mean(fold_curves, axis=0)})
            mean_auc = src.loc[src["method"] == method, "mean_auc"].iloc[0]
            se_auc = src.loc[src["method"] == method, "se_auc"].iloc[0]

        label = f"{DISPLAY[method]} (AUC={mean_auc:.2f}"
        if pd.notna(se_auc) and se_auc > 0:
            label += f"±{se_auc:.2f}"
        label += ")"
        ax.plot(
            mean_curve["fpr"],
            mean_curve["tpr"],
            color=COLORS[method],
            linewidth=2.1 if method == STACK_METHOD else 1.8,
            alpha=1.0 if method in {"FBA", STACK_METHOD} else 0.95,
            label=label,
            zorder=3 if method == STACK_METHOD else 2,
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC performance across representative models", pad=6, loc="left")
    ax.legend(loc="lower right", framealpha=0.95, fontsize=7.1)
    ax.grid(True, linestyle="--", alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _panel_letter(ax, "a")



def plot_panel_b(ax, src: pd.DataFrame):
    methods = PANEL_B_ORDER
    x = np.arange(len(methods))
    width = 0.36
    ess = src.loc[src["class"] == "essential"].set_index("method").loc[methods].reset_index()
    non = src.loc[src["class"] == "nonessential"].set_index("method").loc[methods].reset_index()
    ax.bar(x - width / 2, ess["mean_accuracy"], width, yerr=ess["se_accuracy"], capsize=2.5,
           label="Essential", color="#D55E00", alpha=0.9)
    ax.bar(x + width / 2, non["mean_accuracy"], width, yerr=non["se_accuracy"], capsize=2.5,
           label="Nonessential", color="#4A90D9", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[m] for m in methods], rotation=24, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Accuracy")
    ax.set_title("Prediction accuracy by gene class", pad=6, loc="left")
    ax.legend(framealpha=0.95, loc="lower left")
    tidy_axes(ax)
    _panel_letter(ax, "b")



def plot_panel_c(axes: np.ndarray, panel_c_data: dict[str, pd.DataFrame]):
    axes = np.atleast_1d(axes)
    ax = axes[0]
    for extra_ax in axes[1:]:
        extra_ax.set_axis_off()

    gene_summary = panel_c_data["summary"].copy().sort_values(["mean_prediction_score", "gene_id"]).reset_index(drop=True)
    gene_summary["rank"] = np.arange(1, len(gene_summary) + 1)

    group_dark = {"essential": "#356D9D", "nonessential": "#7A1F2B"}
    group_fill = {"essential": "#4C78A8", "nonessential": "#8E2430"}
    marker_map = {"correct": "o", "incorrect": "D"}

    _panel_letter(ax, "c")
    ax.set_title("Sorted prediction-score curve reveals stable confidence plateaus and misclassified outliers", loc="left", pad=8)

    ax.axhspan(0.5, 1.0, color="#EAF2FB", alpha=0.95, zorder=0)
    ax.axhspan(0.0, 0.5, color="#FBECEE", alpha=0.92, zorder=0)
    ax.axhline(0.5, color="#7F7F7F", linestyle="--", linewidth=1.2, zorder=1)

    for _, row in gene_summary.iterrows():
        is_correct = row["correctness"] == "correct"
        x = float(row["rank"])
        y = float(row["mean_prediction_score"])
        ymin = float(row["min_prediction_score"])
        ymax = float(row["max_prediction_score"])

        ax.vlines(
            x,
            ymin,
            ymax,
            color="#9A9A9A",
            linewidth=0.9,
            alpha=0.9,
            zorder=2,
        )
        ax.hlines(
            [ymin, ymax],
            x - 0.12,
            x + 0.12,
            color="#9A9A9A",
            linewidth=0.9,
            alpha=0.9,
            zorder=2,
        )
        ax.scatter(
            x,
            y,
            s=34 if is_correct else 42,
            marker=marker_map[row["correctness"]],
            facecolor=group_fill[row["gene_group"]] if is_correct else "white",
            edgecolor=group_dark[row["gene_group"]] if is_correct else "#D04A36",
            linewidth=1.0,
            zorder=3,
        )

    incorrect_df = gene_summary.loc[gene_summary["correctness"] == "incorrect"].copy().reset_index(drop=True)
    for idx, (_, row) in enumerate(incorrect_df.iterrows()):
        x = float(row["rank"])
        y = float(row["mean_prediction_score"])
        is_top_half = y >= 0.5
        dy = 0.07 if is_top_half else -0.07
        dx = -1.2 if x > len(gene_summary) * 0.75 else (1.2 if x < len(gene_summary) * 0.25 else 0.0)
        tx = x + dx
        ty = y + dy + ((idx % 2) - 0.5) * 0.018

        ax.plot(
            [x, tx],
            [y, ty - (0.012 if is_top_half else -0.012)],
            color="#B0B0B0",
            linewidth=0.6,
            zorder=2,
        )
        ax.text(
            tx,
            ty,
            row["gene_id"],
            fontsize=7.0,
            color="#D04A36",
            ha="center",
            va="bottom" if is_top_half else "top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.22),
            zorder=4,
        )

    ax.text(1.0, 0.965, "Predicted essential", color="#4C78A8", fontsize=8.8, va="top", ha="left")
    ax.text(1.0, 0.035, "Predicted nonessential", color="#8E2430", fontsize=8.8, va="bottom", ha="left")

    ax.set_xlim(0.4, len(gene_summary) + 0.6)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Gene rank (sorted by prediction score)")
    ax.set_ylabel("Model prediction score")
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 33])
    ax.grid(axis="y", linestyle="--", alpha=0.16)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=group_fill["essential"], markeredgecolor=group_dark["essential"], markersize=6, label="True essential"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=group_fill["nonessential"], markeredgecolor=group_dark["nonessential"], markersize=6, label="True nonessential"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor="#D04A36", markersize=6, label="Misclassified gene"),
        plt.Line2D([0, 1], [0, 0], color="#9A9A9A", linewidth=0.9, label="Sample min-max range"),
        plt.Line2D([0, 1], [0, 0], color="#7F7F7F", linestyle="--", linewidth=1.2, label="0.5 threshold"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False, fontsize=7.1)
def plot_panel_d_top(ax, xgb_ranked_curve: pd.DataFrame):
    top = xgb_ranked_curve.head(40).copy()
    ax.plot(top["rank"], top["mean_abs_shap"], color="#0072B2", linewidth=2.0, zorder=3)
    ax.fill_between(top["rank"], top["mean_abs_shap"], color="#CFE8F7", alpha=0.8, zorder=2)

    top10 = top.head(10)
    ax.scatter(top10["rank"], top10["mean_abs_shap"], s=18, color="#D55E00", zorder=4)
    for _, row in top10.head(5).iterrows():
        ax.text(row["rank"] + 0.55, row["mean_abs_shap"] + 0.025, f"#{int(row['rank'])}", fontsize=7, color="#444444")

    ax.set_xlim(1, 40)
    ax.set_xticks([1, 5, 10, 20, 30, 40])
    ax.set_xlabel("Reaction rank")
    ax.set_ylabel("Mean |SHAP|")
    ax.set_title("Global XGBoost reaction importance", pad=6, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _panel_letter(ax, "d")



def plot_panel_d_bottom(ax, xgb_top20_category: pd.DataFrame):
    category_df = xgb_top20_category.copy()
    order = category_df["pathway"].dropna().astype(str).drop_duplicates().tolist()
    grouped = [category_df.loc[category_df["pathway"].astype(str) == cat, "mean_abs_shap"].values for cat in order]

    short_labels = {
        "Carbon fixation": "Carbon\nfixation",
        "Amino acid": "Amino\nacid",
        "Nucleotide": "Nucleotide",
        "Transport": "Transport",
        "Lipid": "Lipid",
        "Energy": "Energy",
        "Other": "Other",
        "Photosynthesis": "Photo-\nsynthesis",
    }
    labels = [short_labels.get(cat, cat.replace(" ", "\n")) for cat in order]
    palette = {
        "Lipid": "#8EC5E8",
        "Transport": "#A6D8A8",
        "Amino acid": "#F3C178",
        "Energy": "#D7B5E8",
        "Carbon fixation": "#F4A6A6",
        "Other": "#D9D9D9",
        "Nucleotide": "#C9D787",
        "Photosynthesis": "#9ED9C6",
    }

    bp = ax.boxplot(grouped, tick_labels=labels, patch_artist=True, showfliers=False, widths=0.62)
    for patch, cat in zip(bp["boxes"], order):
        patch.set_facecolor(palette.get(cat, "#DDDDDD"))
        patch.set_alpha(0.95)
        patch.set_edgecolor("#555555")
        patch.set_linewidth(0.8)
    for key in ["whiskers", "caps", "medians"]:
        for artist in bp[key]:
            artist.set_color("#555555")
            artist.set_linewidth(0.8)

    ax.set_ylabel("Mean |SHAP| across folds")
    ax.set_title("Top XGBoost reactions grouped by pathway", pad=6, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", rotation=0)



def plot_panel_e(ax, bins: pd.DataFrame):
    xpos = np.arange(len(bins))
    means = bins["accuracy"].astype(float)
    ax.bar(xpos, means, color="#B2182B", alpha=0.82, edgecolor="white", linewidth=0.6)
    ax.scatter(xpos, means, color="#B2182B", s=18, zorder=4)
    ax.set_xticks(xpos)
    ax.set_xticklabels(bins["bin_label"], rotation=28, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Confidence bin")
    ax.set_title("Confidence-stratified robustness proxy", pad=6, loc="left")
    tidy_axes(ax)
    _panel_letter(ax, "e")





def export_panel_a_prism_tables(panel_a: pd.DataFrame):
    prism_dir = os.path.join(OUT_DIR, "prism")
    os.makedirs(prism_dir, exist_ok=True)

    roc_path = os.path.join(OUT_DIR, "panel_a_roc_curve_points.csv")
    if not os.path.exists(roc_path):
        return

    methods = ["Naive", "FBA", "SVM", "CNN", "XGBoost", "GNN-MFG", "GNN-Fcorr", STACK_METHOD]
    roc = pd.read_csv(roc_path)
    display_order = [DISPLAY[m] for m in methods if m in set(roc["method"])]
    roc = roc.loc[roc["method"].isin(methods)].copy()

    long_rows = []
    wide_cols = {}
    max_len = 0
    summary_rows = []

    for method in methods:
        sub = roc.loc[roc["method"] == method].copy()
        if sub.empty:
            continue
        display = DISPLAY[method]
        auc_row = panel_a.loc[panel_a["method"] == method].iloc[0]

        if method == "FBA":
            mean_curve = sub[["fpr", "tpr"]].drop_duplicates().sort_values(["fpr", "tpr"]).reset_index(drop=True)
        else:
            grid = np.linspace(0, 1, 201)
            fold_curves = []
            for _, fold_sub in sub.groupby("fold"):
                fold_sub = fold_sub.sort_values(["fpr", "tpr"]).drop_duplicates(subset=["fpr"], keep="last")
                interp_tpr = np.interp(grid, fold_sub["fpr"].to_numpy(), fold_sub["tpr"].to_numpy())
                interp_tpr[0] = 0.0
                interp_tpr[-1] = 1.0
                fold_curves.append(interp_tpr)
            mean_curve = pd.DataFrame({"fpr": grid, "tpr": np.mean(fold_curves, axis=0)})

        mean_curve["method"] = method
        mean_curve["display"] = display
        mean_curve["mean_auc"] = float(auc_row["mean_auc"])
        mean_curve["se_auc"] = float(auc_row["se_auc"])
        long_rows.append(mean_curve[["method", "display", "fpr", "tpr", "mean_auc", "se_auc"]])

        wide_cols[f"{display}_fpr"] = mean_curve["fpr"].tolist()
        wide_cols[f"{display}_tpr"] = mean_curve["tpr"].tolist()
        max_len = max(max_len, len(mean_curve))

        summary_rows.append({
            "method": method,
            "display": display,
            "mean_auc": float(auc_row["mean_auc"]),
            "se_auc": float(auc_row["se_auc"]),
            "mean_accuracy": float(auc_row["mean_accuracy"]),
            "mean_precision": float(auc_row["mean_precision"]),
            "mean_recall": float(auc_row["mean_recall"]),
            "mean_f1": float(auc_row["mean_f1"]),
        })

    long_df = pd.concat(long_rows, ignore_index=True) if long_rows else pd.DataFrame()
    long_df.to_csv(os.path.join(prism_dir, "figure2a_roc_auc_long.csv"), index=False)

    wide_data = {}
    for col_name, values in wide_cols.items():
        padded = list(values) + [np.nan] * (max_len - len(values))
        wide_data[col_name] = padded
    wide_df = pd.DataFrame(wide_data)
    wide_df.to_csv(os.path.join(prism_dir, "figure2a_roc_auc_prism_xy_table.csv"), index=False)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(prism_dir, "figure2a_roc_auc_summary.csv"), index=False)

    readme = textwrap.dedent(
        f"""
        Figure 2a Prism ROC export files
        ===============================

        Files
        -----
        1. figure2a_roc_auc_long.csv
           - Long-format ROC table for Prism or manual QC.
           - Columns: method, display, fpr, tpr, mean_auc, se_auc.

        2. figure2a_roc_auc_prism_xy_table.csv
           - Wide XY-style ROC table for direct Prism import.
           - Each method has two columns: <method>_fpr and <method>_tpr.
           - Current exported methods: {', '.join(display_order)}.

        3. figure2a_roc_auc_summary.csv
           - One row per method with mean AUC, AUC s.e., and companion Accuracy / Precision / Recall / F1 values.

        Current panel-a logic
        ---------------------
        - Panel a is a paper-style ROC/AUC comparison.
        - Naive baseline is implemented as a deterministic class-prior baseline per fold.
        - FBA ROC uses essential_score = 1 - relative_biomass from baseline_ecfba_predictions.csv.
        - For non-FBA methods, the Prism ROC table exports the mean interpolated ROC curve across folds.
        """
    ).strip() + "\n"
    with open(os.path.join(prism_dir, "README_figure2a_prism.txt"), "w", encoding="utf-8") as f:
        f.write(readme)
def write_readme(panel_a, panel_b, panel_c, gnn_top, xgb_top, bins):
    txt = textwrap.dedent(
        f"""
        Figure 2 mapped reproduction assets
        ==================================

        Output figure:
        - figure2_paper_mapped.png
        - figure2_paper_mapped.pdf

        Implemented panels:
        - a: paper-style ROC/AUC comparison across representative baselines and final stack
        - b: essential vs nonessential class-specific accuracy
        - c: paper-style sample-level prediction score panel showing gene-wise score consistency and stable misclassification patterns
        - d: paper-style XGBoost interpretability with ranked-importance curve and top-feature boxplots across folds
        - e: confidence-stratified robustness proxy based on exported uncertainty bins

        Not implemented:
        - Figure 2f analogue was intentionally omitted per user request.
        - Panel e is a Synechocystis proxy, not a literal small-data / sparse-sampling sweep, because no finalized sweep results were exported under final/.

        Data provenance:
        - Final stack predictions: {os.path.join(OUR_DIR, 'our_model_predictions.csv')}
        - Final stack sample predictions: {os.path.join(OUR_DIR, 'our_model_sample_predictions.csv')}
        - Panel c heatmap source: {os.path.join(OUT_DIR, 'panel_c_prediction_heatmap.csv')}
        - Panel c gene score summary: {os.path.join(OUT_DIR, 'panel_c_gene_score_summary.csv')}
        - Panel c distribution bins: {os.path.join(OUT_DIR, 'panel_c_distribution_bins.csv')}
        - Naive baseline in this mapped figure is implemented as a deterministic class-prior baseline per fold: scores are evenly spaced across genes and thresholded to match the fold-specific positive-class prevalence.
        - GNN-MFG predictions: {os.path.join(BASELINES_DIR, 'baseline_gnn_mfg_predictions.csv')}
        - GNN-Fcorr predictions: {os.path.join(BASELINES_DIR, 'baseline_gnn_fcorr_predictions.csv')}
        - FBA summary: {os.path.join(BASELINES_DIR, 'baseline_fba_results.csv')}
        - Uncertainty bins: {os.path.join(OUR_DIR, 'our_model_uncertainty_confidence_bins.csv')}
        - GNN interpretability: {os.path.join(INTERP_DIR, 'interpretability_gnn_global_importance.csv')}
        - XGB interpretability: {os.path.join(INTERP_DIR, 'interpretability_xgb_shap_global.csv')}
        - XGB per-gene SHAP: {os.path.join(INTERP_DIR, 'interpretability_xgb_shap_per_gene.csv')}

        Summary counts:
        - Panel a methods: {len(panel_a)}
        - Panel b rows: {len(panel_b)}
        - Panel c genes: {len(panel_c)}
        - Panel d GNN top reactions CSV retained: {len(gnn_top)}
        - Panel d XGB top reactions: {len(xgb_top)}
        - Panel e populated confidence bins: {len(bins)}
        """
    ).strip() + "\n"
    with open(os.path.join(OUT_DIR, "README_figure2.txt"), "w", encoding="utf-8") as f:
        f.write(txt)



def main():
    ensure_out_dir()

    pred = load_predictions()
    _ = load_stack_sample_predictions()
    naive_pred = build_naive_predictions(pred)

    panel_a = panel_a_source(pred, naive_pred)
    panel_b = panel_b_source(pred, naive_pred)
    panel_c_data = panel_c_sources()
    panel_c = panel_c_data["summary"]
    gnn_top, xgb_top, _, xgb_ranked_curve, xgb_top20_category = panel_d_sources()
    bins = panel_e_source()

    fig = plt.figure(figsize=(12.6, 11.6))
    gs = fig.add_gridspec(
        nrows=4,
        ncols=2,
        height_ratios=[0.9, 1.18, 1.18, 1.0],
        width_ratios=[1.05, 0.95],
        hspace=0.52,
        wspace=0.34,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    cgrid = gs[1:3, :].subgridspec(1, 1)
    ax_c = np.array([fig.add_subplot(cgrid[0, 0])])

    dgrid = gs[3, 0].subgridspec(2, 1, height_ratios=[0.95, 1.05], hspace=0.38)
    ax_d1 = fig.add_subplot(dgrid[0, 0])
    ax_d2 = fig.add_subplot(dgrid[1, 0])
    ax_e = fig.add_subplot(gs[3, 1])

    plot_panel_a(ax_a, panel_a)
    plot_panel_b(ax_b, panel_b)
    plot_panel_c(ax_c, panel_c_data)
    plot_panel_d_top(ax_d1, xgb_ranked_curve)
    plot_panel_d_bottom(ax_d2, xgb_top20_category)
    plot_panel_e(ax_e, bins)

    fig.suptitle("Figure 2. Synechocystis model performance and sample-wise prediction inspection", y=0.995, fontsize=13)
    save_fig(fig, "figure2_paper_mapped")
    export_panel_a_prism_tables(panel_a)
    write_readme(panel_a, panel_b, panel_c, gnn_top, xgb_top, bins)


if __name__ == "__main__":
    main()
