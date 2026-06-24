"""Quick 4-class XGBoost baseline on 322 CRISPRi-labeled genes.

Goal: establish a fast lower-bound benchmark for FluxStack 4-class
before investing in the full base-learner retrain.

Pipeline
--------
- Features  : per-gene mean + std flux profile (1568 rxns × 2 = 3136-dim)
              from data/synechocystis_crispri_full/syn_323_1x_*.npz
- Labels    : CRISPRi dynamic_category (4 classes: LIE/LLE/LINE/HLE)
- Model     : XGBoost multi:softprob, balanced subsample
- Eval      : stratified 5-fold gene-level CV
- Reports   : per-class precision/recall/F1, macro/weighted F1, confusion
              matrix, top-feature importance

Outputs:
- Synechocystis sp/final/our_model_4class/baseline_xgb_metrics_per_fold.csv
- Synechocystis sp/final/our_model_4class/baseline_xgb_predictions.csv
- Synechocystis sp/final/our_model_4class/baseline_xgb_confusion_matrices.csv
- Synechocystis sp/final/our_model_4class/baseline_xgb_summary.txt
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score,
)
from sklearn.model_selection import StratifiedKFold

import xgboost as xgb


CLASS_ORDER = [
    "Constitutively essential",   # 0  (LIE)
    "High-light essential",       # 1  (HLE)
    "Low-light essential",        # 2  (LLE)
    "Condition-neutral",          # 3  (LINE)
]
SHORT = {0: "LIE", 1: "HLE", 2: "LLE", 3: "LINE"}


def load_flux_per_gene(data_dir: str, prefix: str = "syn_323_1x") -> tuple[dict, list]:
    """Load per-gene flux array {gene_id -> (n_samples, n_rxns)}."""
    ess = np.load(os.path.join(data_dir, f"{prefix}_essential.npz"), allow_pickle=True)
    non = np.load(os.path.join(data_dir, f"{prefix}_nonessential.npz"), allow_pickle=True)
    meta_path = os.path.join(data_dir, f"{prefix}_metadata.npz")
    if not os.path.exists(meta_path):
        meta_path = os.path.join(data_dir, "syn_323_metadata.npz")
    meta = np.load(meta_path, allow_pickle=True)
    rxn_ids = meta["reaction_ids"].tolist() if "reaction_ids" in meta.files else None

    per_gene = {}
    for arr in (ess, non):
        z = arr["z"]
        x = arr["x"]
        for g in np.unique(z):
            mask = z == g
            per_gene[str(g)] = x[mask]
    return per_gene, rxn_ids


def build_feature_matrix(per_gene: dict, gene_order: list) -> np.ndarray:
    """For each gene: concat mean(|flux|) + std(flux) across samples -> 2*n_rxn dim."""
    rows = []
    for g in gene_order:
        X = per_gene[g]            # (n_samples, n_rxns)
        feat_mean = np.abs(X).mean(axis=0)
        feat_std  = X.std(axis=0)
        rows.append(np.concatenate([feat_mean, feat_std]))
    return np.asarray(rows, dtype=np.float32)


def load_alloc_features(alloc_csv: str, gene_order: list) -> np.ndarray:
    """Load the proteome-allocation ratio matrix (gene × photon × kd_frac).

    For each gene, flattens to an (n_photon × n_kd_frac) feature vector.
    Genes missing from the alloc CSV get a row of WT-equivalents (1.0).
    """
    raw = pd.read_csv(alloc_csv)
    photons = sorted(raw["photon"].unique())
    kd_fracs = sorted(raw["kd_frac"].unique())
    n_feat = len(photons) * len(kd_fracs)

    # gene -> {(photon, kd_frac): ratio}
    by_gene: dict = {}
    for _, row in raw.iterrows():
        by_gene.setdefault(row["gene_id"], {})[(row["photon"], row["kd_frac"])] = row["ratio"]

    out = np.ones((len(gene_order), n_feat), dtype=np.float32)
    feat_names = []
    for ph in photons:
        for f in kd_fracs:
            feat_names.append(f"alloc_ph{int(ph)}_f{f:.2f}")
    for i, g in enumerate(gene_order):
        if g in by_gene:
            for j, (ph, f) in enumerate([(p, kf) for p in photons for kf in kd_fracs]):
                out[i, j] = by_gene[g].get((ph, f), 1.0)
    print(f"[alloc] loaded {n_feat}-dim ratios for {sum(1 for g in gene_order if g in by_gene)}/{len(gene_order)} genes")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/synechocystis_crispri_full")
    parser.add_argument("--prefix", default="syn_323_1x",
                        help="Dataset prefix: syn_323_1x (single-condition) or syn_323_diel (multi-light diel)")
    parser.add_argument("--label_csv",
                        default="Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv")
    parser.add_argument("--out_dir", default="Synechocystis sp/final/our_model_4class")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_estimators", type=int, default=400)
    parser.add_argument("--max_depth", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--alloc_csv", default=None,
                        help="Path to proteome-allocation raw ratios CSV. "
                             "If given, alloc features are concatenated to the flux features.")
    parser.add_argument("--alloc_only", action="store_true",
                        help="Use ONLY alloc features (skip flux features)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[load] flux samples from {args.data_dir}  (prefix={args.prefix})")
    per_gene, _ = load_flux_per_gene(args.data_dir, prefix=args.prefix)
    flux_genes = sorted(per_gene.keys())
    print(f"[load] {len(flux_genes)} flux-sampled genes")

    print(f"[load] CRISPRi labels from {args.label_csv}")
    labels_df = pd.read_csv(args.label_csv)
    labels_df = labels_df[labels_df["gene_id"].isin(flux_genes)].copy()
    cat_to_idx = {c: i for i, c in enumerate(CLASS_ORDER)}
    labels_df["y"] = labels_df["dynamic_category"].map(cat_to_idx)
    if labels_df["y"].isna().any():
        bad = labels_df[labels_df["y"].isna()]["dynamic_category"].unique()
        raise ValueError(f"unknown CRISPRi categories: {bad}")
    print("[load] class distribution after intersect:")
    for c, n in labels_df["dynamic_category"].value_counts().items():
        print(f"        {c:<28} {n}")

    gene_order = labels_df["gene_id"].tolist()
    y = labels_df["y"].to_numpy(dtype=np.int32)

    if args.alloc_only:
        assert args.alloc_csv, "--alloc_only requires --alloc_csv"
        print(f"[feat] using ALLOC features only from {args.alloc_csv}")
        X = load_alloc_features(args.alloc_csv, gene_order)
    elif args.alloc_csv:
        print(f"[feat] building flux features ...")
        X_flux = build_feature_matrix(per_gene, gene_order)
        print(f"[feat] loading alloc features from {args.alloc_csv}")
        X_alloc = load_alloc_features(args.alloc_csv, gene_order)
        X = np.concatenate([X_flux, X_alloc], axis=1).astype(np.float32)
        print(f"[feat] flux={X_flux.shape}  alloc={X_alloc.shape}  combined={X.shape}")
    else:
        print(f"[feat] building flux features only ...")
        X = build_feature_matrix(per_gene, gene_order)
    print(f"[feat] X.shape = {X.shape}  ({X.dtype})")

    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    pred_rows = []
    metric_rows = []
    confusion_rows = []
    importances = np.zeros(X.shape[1], dtype=np.float64)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        Xtr, ytr = X[train_idx], y[train_idx]
        Xte, yte = X[test_idx], y[test_idx]

        clf = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=4,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.lr,
            subsample=0.85,
            colsample_bytree=0.6,
            reg_lambda=1.0,
            random_state=args.seed,
            eval_metric="mlogloss",
            n_jobs=-1,
            tree_method="hist",
        )
        clf.fit(Xtr, ytr)
        proba = clf.predict_proba(Xte)
        pred = proba.argmax(axis=1)

        importances += clf.feature_importances_

        acc = accuracy_score(yte, pred)
        bacc = balanced_accuracy_score(yte, pred)
        macro_f1 = f1_score(yte, pred, average="macro")
        weighted_f1 = f1_score(yte, pred, average="weighted")
        per_class_f1 = f1_score(yte, pred, average=None, labels=[0, 1, 2, 3])

        cm = confusion_matrix(yte, pred, labels=[0, 1, 2, 3])
        for i in range(4):
            for j in range(4):
                confusion_rows.append({
                    "fold": fold,
                    "true_class": SHORT[i],
                    "pred_class": SHORT[j],
                    "n": int(cm[i, j]),
                })

        metric_rows.append({
            "fold": fold,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "accuracy": acc,
            "balanced_accuracy": bacc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "f1_LIE": per_class_f1[0],
            "f1_HLE": per_class_f1[1],
            "f1_LLE": per_class_f1[2],
            "f1_LINE": per_class_f1[3],
        })

        for k, idx in enumerate(test_idx):
            pred_rows.append({
                "fold": fold,
                "gene_id": gene_order[idx],
                "true_label": int(y[idx]),
                "true_class": SHORT[int(y[idx])],
                "prediction": int(pred[k]),
                "pred_class": SHORT[int(pred[k])],
                "p_LIE": float(proba[k, 0]),
                "p_HLE": float(proba[k, 1]),
                "p_LLE": float(proba[k, 2]),
                "p_LINE": float(proba[k, 3]),
            })

        print(f"[fold {fold}] acc={acc:.4f}  macro_f1={macro_f1:.4f}  bacc={bacc:.4f}  "
              f"per-class F1: LIE={per_class_f1[0]:.3f}  HLE={per_class_f1[1]:.3f}  "
              f"LLE={per_class_f1[2]:.3f}  LINE={per_class_f1[3]:.3f}")

    importances /= args.n_folds

    metrics_df = pd.DataFrame(metric_rows)
    preds_df = pd.DataFrame(pred_rows)
    confusion_df = pd.DataFrame(confusion_rows)

    metrics_df.to_csv(os.path.join(args.out_dir, "baseline_xgb_metrics_per_fold.csv"), index=False)
    preds_df.to_csv(os.path.join(args.out_dir, "baseline_xgb_predictions.csv"), index=False)
    confusion_df.to_csv(os.path.join(args.out_dir, "baseline_xgb_confusion_matrices.csv"), index=False)

    pooled_cm = confusion_df.groupby(["true_class", "pred_class"])["n"].sum().unstack(fill_value=0)
    pooled_cm = pooled_cm.reindex(index=["LIE", "HLE", "LLE", "LINE"],
                                  columns=["LIE", "HLE", "LLE", "LINE"], fill_value=0)

    pooled_pred = preds_df["prediction"].to_numpy()
    pooled_true = preds_df["true_label"].to_numpy()
    overall_report = classification_report(
        pooled_true, pooled_pred,
        labels=[0, 1, 2, 3], target_names=["LIE", "HLE", "LLE", "LINE"], digits=3,
    )

    summary_lines = [
        "FluxStack 4-class QUICK BASELINE (XGBoost, 322 CRISPRi-labeled genes)",
        "=" * 70,
        f"Features        : per-gene mean(|flux|) + std(flux) across 100 samples → {X.shape[1]} dim",
        f"Folds           : stratified 5-fold gene-level CV",
        f"Random state    : {args.seed}",
        f"XGB params      : n_estimators={args.n_estimators}, max_depth={args.max_depth}, "
        f"lr={args.lr}, subsample=0.85, colsample_bytree=0.6",
        "",
        "Per-fold metrics:",
        metrics_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"),
        "",
        "Mean ± std:",
        f"  accuracy           : {metrics_df['accuracy'].mean():.4f} ± {metrics_df['accuracy'].std():.4f}",
        f"  balanced accuracy  : {metrics_df['balanced_accuracy'].mean():.4f} ± {metrics_df['balanced_accuracy'].std():.4f}",
        f"  macro F1           : {metrics_df['macro_f1'].mean():.4f} ± {metrics_df['macro_f1'].std():.4f}",
        f"  weighted F1        : {metrics_df['weighted_f1'].mean():.4f} ± {metrics_df['weighted_f1'].std():.4f}",
        f"  F1 LIE             : {metrics_df['f1_LIE'].mean():.4f} ± {metrics_df['f1_LIE'].std():.4f}",
        f"  F1 HLE             : {metrics_df['f1_HLE'].mean():.4f} ± {metrics_df['f1_HLE'].std():.4f}",
        f"  F1 LLE             : {metrics_df['f1_LLE'].mean():.4f} ± {metrics_df['f1_LLE'].std():.4f}",
        f"  F1 LINE            : {metrics_df['f1_LINE'].mean():.4f} ± {metrics_df['f1_LINE'].std():.4f}",
        "",
        "Pooled confusion matrix (rows=true, cols=pred):",
        pooled_cm.to_string(),
        "",
        "Pooled classification report:",
        overall_report,
    ]
    summary = "\n".join(summary_lines)
    with open(os.path.join(args.out_dir, "baseline_xgb_summary.txt"), "w") as f:
        f.write(summary + "\n")
    print("\n" + summary)


if __name__ == "__main__":
    main()
