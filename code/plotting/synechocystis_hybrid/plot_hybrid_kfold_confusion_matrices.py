#!/usr/bin/env python3
"""Plot Hybrid 4-class confusion matrices for direct rules and 5-fold OOF models."""
from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

BASE = Path("/home/huangjiesheng/flux_sampling")
SYN = BASE / "Synechocystis sp"
OUT = SYN / "4class" / "image"
BASELINE = SYN / "final" / "hybrid_baselines"
FLUXSTACK = SYN / "final" / "hybrid_fluxstack_gnn_xgb"

LABELS = SYN / "yao2020_crispri" / "hybrid_threshold_m1p5_fluxstack_labels.csv"
FBA_PRED = BASELINE / "hybrid_plain_fba_predictions.csv"
KD_FBA_CM = BASELINE / "hybrid_light_aware_kofba_direct_rule_confusion.csv"
KD_FBA_METRICS = BASELINE / "hybrid_baseline_fold_metrics.csv"
KD_FBA_FEATURES = SYN / "final" / "labelblind_la_kofba" / "la_kofba_labelblind_features.csv"
FCL_FEATURES = BASELINE / "hybrid_noec_fcl_features.npz"
FLUXSTACK_OOF = FLUXSTACK / "hybrid_fluxstack_gnn_xgb_seed42_5fold_predictions.csv"

SHORT = ["LIE", "LLE", "HLE", "LINE"]
CLASS_TO_ID = {c: i for i, c in enumerate(SHORT)}
ID_TO_CLASS = {i: c for c, i in CLASS_TO_ID.items()}
KD_FBA_CATEGORY_TO_CLASS = {
    "Constitutively essential": "LIE",
    "Low-light essential": "LLE",
    "High-light essential": "HLE",
    "Condition-neutral": "LINE",
}

SEED = 42
N_FOLDS = 5

OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.linewidth": 0.8,
})


def load_labels() -> pd.DataFrame:
    labels = pd.read_csv(LABELS)
    labels = labels[labels["threshold_class_short"].isin(SHORT)].copy()
    labels["true_label"] = labels["threshold_class_short"].map(CLASS_TO_ID).astype(int)
    return labels.drop_duplicates("gene_id").set_index("gene_id").sort_index()


def metric_row(method: str, eval_type: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "method": method,
        "eval_type": eval_type,
        "seed": SEED if "5-fold" in eval_type else -1,
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2, 3], zero_division=0),
    }


def class_vectors_from_table(df: pd.DataFrame, true_col: str, pred_col: str) -> tuple[np.ndarray, np.ndarray]:
    true = df[true_col].map(CLASS_TO_ID) if df[true_col].dtype == object else df[true_col]
    pred = df[pred_col].map(CLASS_TO_ID) if df[pred_col].dtype == object else df[pred_col]
    return true.to_numpy(int), pred.to_numpy(int)


def load_fba(labels: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(FBA_PRED)
    df = df[df["gene_id"].isin(labels.index)].copy()
    return pd.DataFrame({
        "method": "FBA direct",
        "eval_type": "direct rule, all Hybrid genes",
        "seed": -1,
        "fold": -1,
        "gene_id": df["gene_id"].astype(str),
        "true_class": df["true_class"].astype(str),
        "pred_class": df["pred_class"].astype(str),
    })


def load_kdfba_direct(labels: pd.DataFrame) -> pd.DataFrame:
    kdfba = pd.read_csv(KD_FBA_FEATURES)
    genes = sorted(set(labels.index) & set(kdfba["gene_id"].astype(str)))
    lookup = kdfba.drop_duplicates("gene_id").set_index("gene_id")
    pred = lookup.loc[genes, "la_predicted_category"].astype(str).map(KD_FBA_CATEGORY_TO_CLASS).fillna("LINE")
    return pd.DataFrame({
        "method": "light-aware kdFBA direct",
        "eval_type": "direct rule, all Hybrid genes",
        "seed": -1,
        "fold": -1,
        "gene_id": genes,
        "true_class": labels.loc[genes, "threshold_class_short"].astype(str).to_numpy(),
        "pred_class": pred.to_numpy(),
    })

def sample_weights(y_train: np.ndarray) -> np.ndarray:
    counts = np.bincount(y_train, minlength=4).astype(float)
    weights = counts.sum() / (4 * np.maximum(counts, 1.0))
    return weights[y_train]


def make_xgb(seed: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=4,
        n_estimators=220,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.7,
        reg_lambda=1.0,
        random_state=seed,
        eval_metric="mlogloss",
        n_jobs=4,
        tree_method="hist",
    )


def build_fcl_oof(labels: pd.DataFrame) -> pd.DataFrame:
    out_path = BASELINE / "hybrid_noec_fcl_xgb_seed42_5fold_predictions.csv"
    if out_path.exists():
        return pd.read_csv(out_path)

    data = np.load(FCL_FEATURES, allow_pickle=True)
    fcl_genes = [str(g) for g in data["gene_order"].tolist()]
    genes = sorted(set(labels.index) & set(fcl_genes))
    idx = {g: i for i, g in enumerate(fcl_genes)}
    X = np.vstack([data["X"][idx[g]] for g in genes]).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = labels.loc[genes, "true_label"].to_numpy(np.int64)

    rows = []
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (tr, te) in enumerate(cv.split(X, y), 1):
        model = make_xgb(SEED + fold)
        model.fit(X[tr], y[tr], sample_weight=sample_weights(y[tr]))
        proba = model.predict_proba(X[te])
        pred = proba.argmax(axis=1).astype(int)
        for row_i, local_i in enumerate(te):
            pred_i = int(pred[row_i])
            rows.append({
                "method": "FCL",
                "eval_type": "5-fold out-of-fold",
                "seed": SEED,
                "fold": fold,
                "gene_id": genes[int(local_i)],
                "true_class": ID_TO_CLASS[int(y[local_i])],
                "pred_class": ID_TO_CLASS[pred_i],
                "p_LIE": proba[row_i, 0],
                "p_LLE": proba[row_i, 1],
                "p_HLE": proba[row_i, 2],
                "p_LINE": proba[row_i, 3],
            })
    df = pd.DataFrame(rows).sort_values(["fold", "gene_id"]).reset_index(drop=True)
    df.to_csv(out_path, index=False)
    return df


def load_fluxstack_oof() -> pd.DataFrame:
    df = pd.read_csv(FLUXSTACK_OOF)
    return pd.DataFrame({
        "method": "FluxStack",
        "eval_type": "5-fold out-of-fold",
        "seed": df["seed"].astype(int),
        "fold": df["fold"].astype(int),
        "gene_id": df["gene_id"].astype(str),
        "true_class": df["true_class"].astype(str),
        "pred_class": df["pred_class"].astype(str),
    })


def confusion_for(df: pd.DataFrame) -> np.ndarray:
    y_true, y_pred = class_vectors_from_table(df, "true_class", "pred_class")
    return confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])


def export_tables(predictions: pd.DataFrame) -> pd.DataFrame:
    metrics = []
    cm_long = []
    for method, sub in predictions.groupby("method", sort=False):
        y_true, y_pred = class_vectors_from_table(sub, "true_class", "pred_class")
        eval_type = str(sub["eval_type"].iloc[0])
        metrics.append(metric_row(method, eval_type, y_true, y_pred))
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
        cm_df = pd.DataFrame(cm, index=SHORT, columns=SHORT)
        cm_df.index.name = "true_class"
        cm_df.to_csv(OUT / f"hybrid_kfold_confusion_{method.lower().replace(' ', '_').replace('-', '_')}.csv")
        for i, true_class in enumerate(SHORT):
            row_total = int(cm[i].sum())
            for j, pred_class in enumerate(SHORT):
                cm_long.append({
                    "method": method,
                    "eval_type": eval_type,
                    "true_class": true_class,
                    "pred_class": pred_class,
                    "count": int(cm[i, j]),
                    "row_percent": float(cm[i, j] / row_total * 100) if row_total else 0.0,
                })
    predictions.to_csv(OUT / "hybrid_kfold_confusion_predictions.csv", index=False)
    pd.DataFrame(cm_long).to_csv(OUT / "hybrid_kfold_confusion_long.csv", index=False)
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(OUT / "hybrid_kfold_confusion_metrics.csv", index=False)
    return metrics_df


def plot_matrices(predictions: pd.DataFrame, metrics: pd.DataFrame) -> None:
    method_order = ["FBA direct", "light-aware kdFBA direct", "FCL", "FluxStack"]
    titles = {
        "FBA direct": "FBA direct",
        "light-aware kdFBA direct": "light-aware kdFBA direct",
        "FCL": "FCL, 5-fold OOF",
        "FluxStack": "FluxStack, 5-fold OOF",
    }
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 6.6), constrained_layout=False)
    vmax = 0
    cms = {}
    for method in method_order:
        cm = confusion_for(predictions[predictions["method"] == method])
        cms[method] = cm
        vmax = max(vmax, int(cm.max()))

    for ax, method in zip(axes.flat, method_order):
        cm = cms[method]
        row_sums = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0) * 100.0
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax, aspect="equal")
        for i in range(len(SHORT)):
            for j in range(len(SHORT)):
                text_color = "white" if cm[i, j] > vmax * 0.55 else "#111827"
                ax.text(j, i - 0.10, f"{cm[i, j]}", ha="center", va="center",
                        fontsize=9, fontweight="bold", color=text_color)
                ax.text(j, i + 0.25, f"{pct[i, j]:.0f}%", ha="center", va="center",
                        fontsize=6.8, color=text_color)
        m = metrics.set_index("method").loc[method]
        ax.set_title(
            f"{titles[method]}\nAcc={m['accuracy']:.3f}, Macro F1={m['macro_f1']:.3f}",
            pad=7,
        )
        ax.set_xticks(np.arange(len(SHORT)), SHORT)
        ax.set_yticks(np.arange(len(SHORT)), SHORT)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Hybrid CRISPRi class")
        ax.set_xticks(np.arange(-0.5, len(SHORT), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(SHORT), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    cbar_ax = fig.add_axes([0.91, 0.20, 0.018, 0.58])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Gene count")
    fig.suptitle(
        "Hybrid CRISPRi 4-class confusion matrices",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.952,
        "FBA/kdFBA are direct full-gene rules; FCL/FluxStack are seed42 5-fold out-of-fold predictions.",
        ha="center",
        fontsize=8.2,
        color="#374151",
    )
    fig.subplots_adjust(left=0.08, right=0.88, top=0.89, bottom=0.08, hspace=0.38, wspace=0.32)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"hybrid_kfold_confusion_matrices.{ext}")
    plt.close(fig)


def main() -> None:
    labels = load_labels()
    frames = [
        load_fba(labels),
        load_kdfba_direct(labels),
        build_fcl_oof(labels),
        load_fluxstack_oof(),
    ]
    predictions = pd.concat(frames, ignore_index=True, sort=False)
    metrics = export_tables(predictions)
    plot_matrices(predictions, metrics)
    print(metrics.to_string(index=False))
    print(OUT / "hybrid_kfold_confusion_matrices.png")


if __name__ == "__main__":
    main()
