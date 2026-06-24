#!/usr/bin/env python3
"""FluxStack four-class analysis using the hybrid threshold CRISPRi labels.

This runner deliberately expects GNN probability CSVs trained against the same
hybrid labels. Reusing GNN probabilities trained on the old 2023 dynamic labels
would leak a different target definition into the new analysis.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from synechocystis_stacking_4class import build_feature_matrix, load_alloc_features
from train_4class_gnn import load_per_gene_flux as load_alloc_flux


N_CLASSES = 4
SHORT_LIST = ["LIE", "LLE", "HLE", "LINE"]
CLASS_TO_ID = {c: i for i, c in enumerate(SHORT_LIST)}
BASE_NAMES = [
    "GNN_mfg",
    "GNN_fcorr",
    "XGB_flux",
    "XGB_alloc",
    "XGB_anno",
    "RF_anno",
    "GBM_anno",
]

XGB_N_ESTIMATORS = 600
XGB_MAX_DEPTH = 8
XGB_LEARNING_RATE = 0.04
RF_N_ESTIMATORS = 500
GBM_N_ESTIMATORS = 300


def make_xgb(seed: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=N_CLASSES,
        n_estimators=XGB_N_ESTIMATORS,
        max_depth=XGB_MAX_DEPTH,
        learning_rate=XGB_LEARNING_RATE,
        subsample=0.9,
        colsample_bytree=0.7,
        reg_lambda=1.0,
        random_state=seed,
        eval_metric="mlogloss",
        n_jobs=4,
        tree_method="hist",
    )


def make_rf(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=4,
    )


def make_gbm(seed: int) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        n_estimators=GBM_N_ESTIMATORS,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        random_state=seed,
    )


def fit_proba(model, X_train, y_train, X_val, X_test):
    model.fit(X_train, y_train)
    return model.predict_proba(X_val), model.predict_proba(X_test)


def score(name: str, y_true: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(axis=1)
    per = f1_score(
        y_true,
        pred,
        average=None,
        labels=[0, 1, 2, 3],
        zero_division=0,
    )
    return {
        "name": name,
        "acc": accuracy_score(y_true, pred),
        "bacc": balanced_accuracy_score(y_true, pred),
        "macro_f1": f1_score(
            y_true, pred, average="macro", labels=[0, 1, 2, 3], zero_division=0
        ),
        "weighted_f1": f1_score(
            y_true, pred, average="weighted", labels=[0, 1, 2, 3], zero_division=0
        ),
        "f1_LIE": per[0],
        "f1_LLE": per[1],
        "f1_HLE": per[2],
        "f1_LINE": per[3],
    }


def load_npz_features(path: Path, gene_order: list[str]) -> tuple[np.ndarray, int]:
    d = np.load(path, allow_pickle=True)
    lookup = {str(g): d["X"][i] for i, g in enumerate(list(d["gene_order"]))}
    X = np.zeros((len(gene_order), d["X"].shape[1]), dtype=np.float32)
    matched = 0
    for i, gene_id in enumerate(gene_order):
        if gene_id in lookup:
            X[i] = lookup[gene_id]
            matched += 1
    return X, matched




def _ratio_col_key(col: str) -> tuple[int, str]:
    try:
        return (int(col.replace("r_ph", "")), col)
    except ValueError:
        return (10**9, col)


def load_alloc_features_any(path: Path, gene_order: list[str]) -> tuple[np.ndarray, set[str], list[str]]:
    """Load either the legacy long allocation table or the hybrid wide ratio table."""
    raw = pd.read_csv(path)
    if {"photon", "kd_frac", "ratio"}.issubset(raw.columns):
        X = load_alloc_features(str(path), gene_order)
        return X, set(raw["gene_id"].astype(str).unique()), []

    ratio_cols = sorted([c for c in raw.columns if c.startswith("r_ph")], key=_ratio_col_key)
    feat_cols = []
    if "median_ratio" in raw.columns:
        feat_cols.append("median_ratio")
    feat_cols.extend(ratio_cols)
    if not feat_cols:
        raise ValueError(f"{path} is not a recognized allocation feature table")

    by_gene = raw.drop_duplicates("gene_id", keep="last").set_index("gene_id")
    X = np.ones((len(gene_order), len(feat_cols)), dtype=np.float32)
    for i, gene_id in enumerate(gene_order):
        if gene_id in by_gene.index:
            vals = by_gene.loc[gene_id, feat_cols].astype(float).to_numpy()
            X[i] = np.nan_to_num(vals, nan=1.0, posinf=1.0, neginf=0.0)
    print(
        f"[alloc] loaded {len(feat_cols)}-dim allocation ratios for "
        f"{sum(g in by_gene.index for g in gene_order)}/{len(gene_order)} genes"
    )
    return X, set(raw["gene_id"].astype(str).unique()), feat_cols


def load_gnn_probs(path: Path, gene_order: list[str]) -> np.ndarray:
    df = pd.read_csv(path)
    missing_cols = [f"p_{c}" for c in SHORT_LIST if f"p_{c}" not in df.columns]
    if missing_cols:
        raise ValueError(f"{path} is missing probability columns: {missing_cols}")
    by_gene = df.set_index("gene_id")
    missing = [g for g in gene_order if g not in by_gene.index]
    if missing:
        raise ValueError(
            f"{path} is missing {len(missing)} genes required by this label set; "
            f"first missing genes: {missing[:10]}"
        )
    out = np.zeros((len(gene_order), N_CLASSES), dtype=np.float32)
    for i, gene_id in enumerate(gene_order):
        row = by_gene.loc[gene_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        out[i] = [float(row[f"p_{short}"]) for short in SHORT_LIST]
    return out


def stratified_80_10_10(y: np.ndarray, seed: int):
    idx = np.arange(len(y))
    train_idx, rest_idx = train_test_split(
        idx, test_size=0.20, stratify=y, random_state=seed
    )
    val_idx, test_idx = train_test_split(
        rest_idx, test_size=0.50, stratify=y[rest_idx], random_state=seed
    )
    return train_idx, val_idx, test_idx


def write_coverage_report(
    out_dir: Path,
    labels_all: pd.DataFrame,
    labels_in_scope: pd.DataFrame,
    flux_genes: set[str],
    alloc_genes: set[str],
    anno_matched: int,
    gene_order: list[str],
) -> None:
    class_counts_all = (
        labels_all["threshold_class_short"].value_counts().reindex(SHORT_LIST).fillna(0).astype(int)
    )
    class_counts_scope = (
        labels_in_scope["threshold_class_short"]
        .value_counts()
        .reindex(SHORT_LIST)
        .fillna(0)
        .astype(int)
    )
    source_counts_scope = (
        labels_in_scope.groupby(["threshold_class_short", "threshold_label_source"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
    )
    source_counts_scope.to_csv(out_dir / "label_source_counts_in_scope.csv", index=False)

    report = {
        "n_hybrid_four_class_labels": int(labels_all.shape[0]),
        "n_alloc_flux_genes": int(len(flux_genes)),
        "n_genes_in_fluxstack_scope": int(len(gene_order)),
        "n_alloc_feature_genes": int(len(alloc_genes)),
        "n_annotation_matched_in_scope": int(anno_matched),
        "class_counts_all_hybrid": class_counts_all.to_dict(),
        "class_counts_fluxstack_scope": class_counts_scope.to_dict(),
    }
    (out_dir / "coverage_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    labels_in_scope.to_csv(out_dir / "labels_in_fluxstack_scope.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/synechocystis_crispri_full")
    parser.add_argument("--prefix", default="syn_hybrid_m1p5_alloc")
    parser.add_argument(
        "--label_csv",
        default="Synechocystis sp/yao2020_crispri/hybrid_threshold_m1p5_fluxstack_labels.csv",
    )
    parser.add_argument("--alloc_csv", default="data/synechocystis_crispri_full/syn_hybrid_m1p5_alloc_ratios.csv")
    parser.add_argument(
        "--anno_npz", default="data/synechocystis_crispri_full/syn_hybrid_m1p5_annotation.npz"
    )
    parser.add_argument(
        "--mfg_csv",
        default="Synechocystis sp/yao2020_crispri/hybrid_threshold_m1p5_full_gnn_mfg_predictions.csv",
    )
    parser.add_argument(
        "--fcorr_csv",
        default="Synechocystis sp/yao2020_crispri/hybrid_threshold_m1p5_full_gnn_fcorr_predictions.csv",
    )
    parser.add_argument("--seeds", default="42,7,2024,99,1234")
    parser.add_argument("--xgb_n_estimators", type=int, default=600)
    parser.add_argument("--xgb_max_depth", type=int, default=8)
    parser.add_argument("--xgb_learning_rate", type=float, default=0.04)
    parser.add_argument("--rf_n_estimators", type=int, default=500)
    parser.add_argument("--gbm_n_estimators", type=int, default=300)
    parser.add_argument(
        "--out_dir",
        default="Synechocystis sp/final/fluxstack_hybrid_threshold_m1p5_4class",
    )
    args = parser.parse_args()

    global XGB_N_ESTIMATORS, XGB_MAX_DEPTH, XGB_LEARNING_RATE, RF_N_ESTIMATORS, GBM_N_ESTIMATORS
    XGB_N_ESTIMATORS = args.xgb_n_estimators
    XGB_MAX_DEPTH = args.xgb_max_depth
    XGB_LEARNING_RATE = args.xgb_learning_rate
    RF_N_ESTIMATORS = args.rf_n_estimators
    GBM_N_ESTIMATORS = args.gbm_n_estimators

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    print(f"[cfg] seeds={seeds}")
    print(
        f"[cfg] xgb trees={XGB_N_ESTIMATORS} depth={XGB_MAX_DEPTH} lr={XGB_LEARNING_RATE}; "
        f"rf trees={RF_N_ESTIMATORS}; gbm trees={GBM_N_ESTIMATORS}"
    )

    labels_all = pd.read_csv(args.label_csv)
    labels_all = labels_all[labels_all["threshold_class_short"].isin(CLASS_TO_ID)].copy()
    labels_all["y"] = labels_all["threshold_class_short"].map(CLASS_TO_ID)

    per_gene = load_alloc_flux(args.data_dir, args.prefix)
    flux_genes = set(per_gene)
    labels = labels_all[labels_all["gene_id"].isin(flux_genes)].copy()
    gene_order = sorted(labels["gene_id"].tolist())
    label_by_gene = labels.set_index("gene_id")["y"]
    y = np.array([int(label_by_gene.loc[g]) for g in gene_order], dtype=np.int64)

    print(f"[label] all hybrid four-class genes: {len(labels_all)}")
    print(f"[load] alloc-overlay flux genes: {len(per_gene)}")
    print(f"[scope] genes with labels and FluxStack flux: {len(gene_order)}")
    print(f"[scope] class counts: {dict(zip(*np.unique(y, return_counts=True)))}")

    X_flux = build_feature_matrix(per_gene, gene_order)
    X_alloc, alloc_genes, alloc_feat_cols = load_alloc_features_any(Path(args.alloc_csv), gene_order)
    X_anno, anno_matched = load_npz_features(Path(args.anno_npz), gene_order)
    print(
        f"[feat] flux={X_flux.shape} alloc={X_alloc.shape} "
        f"anno={X_anno.shape} anno_matched={anno_matched}/{len(gene_order)}"
    )

    write_coverage_report(
        out_dir,
        labels_all,
        labels,
        flux_genes,
        alloc_genes,
        anno_matched,
        gene_order,
    )

    gnn_mfg = load_gnn_probs(Path(args.mfg_csv), gene_order)
    gnn_fcorr = load_gnn_probs(Path(args.fcorr_csv), gene_order)
    print(f"[gnn] loaded hybrid-label GNN probs: mfg={gnn_mfg.shape} fcorr={gnn_fcorr.shape}")

    rows = []
    pred_rows = []
    pooled_cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)

    for seed in seeds:
        train_idx, val_idx, test_idx = stratified_80_10_10(y, seed)
        print(
            f"\n[seed {seed}] split train={len(train_idx)} "
            f"val={len(val_idx)} test={len(test_idx)}"
        )
        for split_name, split_idx in [
            ("train", train_idx),
            ("val", val_idx),
            ("test", test_idx),
        ]:
            counts = dict(zip(*np.unique(y[split_idx], return_counts=True)))
            print(f"  {split_name:>5}: {counts}")

        val_flux, test_flux = fit_proba(
            make_xgb(seed),
            X_flux[train_idx],
            y[train_idx],
            X_flux[val_idx],
            X_flux[test_idx],
        )
        val_alloc, test_alloc = fit_proba(
            make_xgb(seed + 10),
            X_alloc[train_idx],
            y[train_idx],
            X_alloc[val_idx],
            X_alloc[test_idx],
        )
        val_anno_xgb, test_anno_xgb = fit_proba(
            make_xgb(seed + 20),
            X_anno[train_idx],
            y[train_idx],
            X_anno[val_idx],
            X_anno[test_idx],
        )
        val_anno_rf, test_anno_rf = fit_proba(
            make_rf(seed + 30),
            X_anno[train_idx],
            y[train_idx],
            X_anno[val_idx],
            X_anno[test_idx],
        )
        val_anno_gbm, test_anno_gbm = fit_proba(
            make_gbm(seed + 40),
            X_anno[train_idx],
            y[train_idx],
            X_anno[val_idx],
            X_anno[test_idx],
        )

        val_mfg = gnn_mfg[val_idx]
        test_mfg = gnn_mfg[test_idx]
        val_fcorr = gnn_fcorr[val_idx]
        test_fcorr = gnn_fcorr[test_idx]

        base_probs = {
            "GNN_mfg": (val_mfg, test_mfg),
            "GNN_fcorr": (val_fcorr, test_fcorr),
            "XGB_flux": (val_flux, test_flux),
            "XGB_alloc": (val_alloc, test_alloc),
            "XGB_anno": (val_anno_xgb, test_anno_xgb),
            "RF_anno": (val_anno_rf, test_anno_rf),
            "GBM_anno": (val_anno_gbm, test_anno_gbm),
        }
        seed_row = {"seed": seed}
        for name, (_, test_probs) in base_probs.items():
            metric = score(name, y[test_idx], test_probs)
            rows.append({"seed": seed, "model": name, **metric})
            seed_row[f"{name}_acc"] = metric["acc"]
            seed_row[f"{name}_macro_f1"] = metric["macro_f1"]

        stack_variants = {
            "FluxStack_7base": BASE_NAMES,
            "FluxStack_no_gnn": ["XGB_flux", "XGB_alloc", "XGB_anno", "RF_anno", "GBM_anno"],
            "FluxStack_flux_alloc": ["XGB_flux", "XGB_alloc"],
            "FluxStack_anno_only": ["XGB_anno", "RF_anno", "GBM_anno"],
        }
        for variant, names in stack_variants.items():
            X_val_meta = np.hstack([base_probs[name][0] for name in names])
            X_test_meta = np.hstack([base_probs[name][1] for name in names])
            meta = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
            meta.fit(X_val_meta, y[val_idx])
            probs = meta.predict_proba(X_test_meta)
            metric = score(variant, y[test_idx], probs)
            rows.append({"seed": seed, "model": variant, **metric})

            if variant == "FluxStack_7base":
                pred = probs.argmax(axis=1)
                pooled_cm += confusion_matrix(y[test_idx], pred, labels=[0, 1, 2, 3])
                for j, idx in enumerate(test_idx):
                    pred_rows.append(
                        {
                            "seed": seed,
                            "gene_id": gene_order[idx],
                            "true_label": int(y[idx]),
                            "true_class": SHORT_LIST[int(y[idx])],
                            "pred_label": int(pred[j]),
                            "pred_class": SHORT_LIST[int(pred[j])],
                            "p_LIE": float(probs[j, 0]),
                            "p_LLE": float(probs[j, 1]),
                            "p_HLE": float(probs[j, 2]),
                            "p_LINE": float(probs[j, 3]),
                        }
                    )
                seed_row.update(
                    {
                        "fluxstack_acc": metric["acc"],
                        "fluxstack_bacc": metric["bacc"],
                        "fluxstack_macro_f1": metric["macro_f1"],
                        "fluxstack_f1_LIE": metric["f1_LIE"],
                        "fluxstack_f1_LLE": metric["f1_LLE"],
                        "fluxstack_f1_HLE": metric["f1_HLE"],
                        "fluxstack_f1_LINE": metric["f1_LINE"],
                    }
                )

        print(
            "  FluxStack_7base "
            f"acc={seed_row['fluxstack_acc']:.4f} "
            f"macroF1={seed_row['fluxstack_macro_f1']:.4f} "
            f"F1=[LIE {seed_row['fluxstack_f1_LIE']:.3f}|"
            f"LLE {seed_row['fluxstack_f1_LLE']:.3f}|"
            f"HLE {seed_row['fluxstack_f1_HLE']:.3f}|"
            f"LINE {seed_row['fluxstack_f1_LINE']:.3f}]"
        )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "model_metrics_by_seed.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(out_dir / "fluxstack_7base_test_predictions.csv", index=False)

    summary = (
        metrics.groupby("model")[
            ["acc", "bacc", "macro_f1", "weighted_f1", "f1_LIE", "f1_LLE", "f1_HLE", "f1_LINE"]
        ]
        .agg(["mean", "std"])
        .sort_index()
    )
    summary.to_csv(out_dir / "model_metrics_summary.csv")

    cm_df = pd.DataFrame(
        pooled_cm,
        index=[f"true_{c}" for c in SHORT_LIST],
        columns=[f"pred_{c}" for c in SHORT_LIST],
    )
    cm_df.to_csv(out_dir / "fluxstack_7base_pooled_confusion.csv")

    fs = metrics[metrics["model"] == "FluxStack_7base"]
    report_lines = [
        "Hybrid threshold m1.5 FluxStack four-class analysis",
        "=" * 70,
        f"Label CSV       : {args.label_csv}",
        f"Flux prefix     : {args.prefix}",
        f"Seeds           : {','.join(map(str, seeds))}",
        f"All 4-class labels: {len(labels_all)}",
        f"FluxStack scope : {len(gene_order)} genes",
        "",
        "FluxStack_7base mean +- std:",
    ]
    for col in ["acc", "bacc", "macro_f1", "weighted_f1", "f1_LIE", "f1_LLE", "f1_HLE", "f1_LINE"]:
        report_lines.append(f"  {col:12s}: {fs[col].mean():.4f} +- {fs[col].std():.4f}")
    report_lines.extend(
        [
            "",
            "Pooled confusion matrix:",
            cm_df.to_string(),
            "",
            "Per-model summary:",
            summary.to_string(float_format=lambda v: f"{v:.4f}"),
        ]
    )
    (out_dir / "fluxstack_hybrid_threshold_m1p5_report.txt").write_text(
        "\n".join(report_lines) + "\n"
    )

    print("\n" + "\n".join(report_lines[:18]))
    print(f"\n[save] {out_dir / 'model_metrics_by_seed.csv'}")
    print(f"[save] {out_dir / 'model_metrics_summary.csv'}")
    print(f"[save] {out_dir / 'fluxstack_7base_test_predictions.csv'}")
    print(f"[save] {out_dir / 'fluxstack_hybrid_threshold_m1p5_report.txt'}")


if __name__ == "__main__":
    main()
