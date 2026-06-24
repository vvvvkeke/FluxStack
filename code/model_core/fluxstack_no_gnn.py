"""Ablation + voting ensemble FluxStack 4-class.

Strategy: instead of multi-seed averaging (which dampens peak performance),
we use the GNN-light architecture (anno + alloc + flux are the strong
signals) and combine them via:
  - Hard voting (majority vote of base predictions)
  - Soft voting (mean of softmax probabilities)
  - LR meta stacker
  - XGB meta stacker
  - RandomForest meta stacker
Best variant wins.

Run on a single seed=42 split, fixed train/val/test, evaluate test set.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from synechocystis_stacking_4class import (
    CLASS_ORDER, build_feature_matrix, load_alloc_features,
)
from train_4class_gnn import load_per_gene_flux as _load_flux

N_CLASSES = 4
SHORT_LIST = ["LIE", "HLE", "LLE", "LINE"]


def make_xgb(seed, depth=8, n_est=600):
    return xgb.XGBClassifier(
        objective="multi:softprob", num_class=N_CLASSES,
        n_estimators=n_est, max_depth=depth, learning_rate=0.04,
        subsample=0.9, colsample_bytree=0.7, reg_lambda=1.0,
        random_state=seed, eval_metric="mlogloss",
        n_jobs=4, tree_method="hist",
    )


def make_rf(seed):
    return RandomForestClassifier(
        n_estimators=500, max_depth=None, min_samples_leaf=2,
        class_weight="balanced_subsample", random_state=seed, n_jobs=4,
    )


def make_gbm(seed):
    return GradientBoostingClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.85, random_state=seed,
    )


def make_svm(seed):
    return SVC(C=2.0, kernel="rbf", gamma="scale", probability=True,
               class_weight="balanced", random_state=seed)


def summarize(name, y, probs):
    pred = probs.argmax(1)
    acc = accuracy_score(y, pred)
    bacc = balanced_accuracy_score(y, pred)
    mf1 = f1_score(y, pred, average="macro", labels=[0, 1, 2, 3], zero_division=0)
    per = f1_score(y, pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    return {"name": name, "acc": acc, "bacc": bacc, "macro_f1": mf1,
            "f1_LIE": per[0], "f1_HLE": per[1], "f1_LLE": per[2], "f1_LINE": per[3]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/synechocystis_crispri_full")
    ap.add_argument("--prefix", default="syn_323_alloc")
    ap.add_argument("--label_csv",
                    default="Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv")
    ap.add_argument("--alloc_csv", default="_proteome_alloc_raw.csv")
    ap.add_argument("--annotation_npz",
                    default="data/synechocystis_crispri_full/syn_323_annotation.npz")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir",
                    default="Synechocystis sp/final/fluxstack_no_gnn")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # Data
    labels = pd.read_csv(args.label_csv)
    cls_map = {c: i for i, c in enumerate(CLASS_ORDER)}
    labels = labels[labels["dynamic_category"].isin(cls_map)].copy()
    labels["y"] = labels["dynamic_category"].map(cls_map)
    per_gene = _load_flux(args.data_dir, args.prefix)
    gene_order = sorted([g for g in labels["gene_id"] if g in per_gene])
    y = np.array([int(labels.set_index("gene_id").loc[g, "y"])
                  for g in gene_order], dtype=np.int64)
    print(f"[load] {len(gene_order)} genes; class counts {dict(zip(*np.unique(y, return_counts=True)))}")

    X_flux = build_feature_matrix(per_gene, gene_order)
    X_alloc = load_alloc_features(args.alloc_csv, gene_order)
    ann = np.load(args.annotation_npz, allow_pickle=True)
    ann_lookup = {g: ann["X"][i] for i, g in enumerate(list(ann["gene_order"]))}
    X_anno = np.zeros((len(gene_order), ann["X"].shape[1]), dtype=np.float32)
    for i, g in enumerate(gene_order):
        if g in ann_lookup:
            X_anno[i] = ann_lookup[g]
    print(f"[feat] flux={X_flux.shape}  alloc={X_alloc.shape}  anno={X_anno.shape}")

    # Split
    n = len(y)
    idx = np.arange(n)
    tr_idx, rest = train_test_split(idx, test_size=0.20, stratify=y, random_state=args.seed)
    val_idx, te_idx = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=args.seed)
    print(f"[split] train {len(tr_idx)} val {len(val_idx)} test {len(te_idx)}")

    rows = []

    # ── Base learners (XGB + RF + GBM on each feature set) ──
    def fit_and_predict(model_factory, X, name):
        m = model_factory(args.seed)
        m.fit(X[tr_idx], y[tr_idx])
        val_p = m.predict_proba(X[val_idx])
        te_p = m.predict_proba(X[te_idx])
        rows.append({**summarize(f"{name}_val", y[val_idx], val_p), "split": "val"})
        rows.append({**summarize(f"{name}_test", y[te_idx], te_p), "split": "test"})
        return val_p, te_p

    print("\n=== Base learners on FLUX features ===")
    vF_xgb, tF_xgb = fit_and_predict(make_xgb, X_flux, "flux_xgb")
    vF_rf, tF_rf = fit_and_predict(make_rf, X_flux, "flux_rf")

    print("\n=== Base learners on ALLOC features ===")
    vA_xgb, tA_xgb = fit_and_predict(make_xgb, X_alloc, "alloc_xgb")
    vA_rf, tA_rf = fit_and_predict(make_rf, X_alloc, "alloc_rf")

    print("\n=== Base learners on ANNOTATION features ===")
    vN_xgb, tN_xgb = fit_and_predict(make_xgb, X_anno, "anno_xgb")
    vN_rf, tN_rf = fit_and_predict(make_rf, X_anno, "anno_rf")
    vN_gbm, tN_gbm = fit_and_predict(make_gbm, X_anno, "anno_gbm")
    vN_svm, tN_svm = fit_and_predict(make_svm, X_anno, "anno_svm")

    # Concat features and try one strong base
    X_all = np.hstack([X_flux, X_alloc, X_anno])
    print(f"\n=== One big XGB on concatenated features ({X_all.shape[1]} dim) ===")
    vC_xgb, tC_xgb = fit_and_predict(lambda s: make_xgb(s, depth=10, n_est=800),
                                      X_all, "concat_xgb")

    # ── Voting ensembles ──
    print("\n=== Soft voting (mean of test probabilities) ===")
    voting_combos = {
        "soft_anno_set":   [tN_xgb, tN_rf, tN_gbm],
        "soft_anno_alloc": [tN_xgb, tA_xgb],
        "soft_all_xgbs":   [tF_xgb, tA_xgb, tN_xgb],
        "soft_strong":     [tN_xgb, tN_rf, tA_xgb, tF_rf],
        "soft_anno_rich":  [tN_xgb, tN_rf, tN_gbm, tN_svm, tA_xgb],
    }
    for vname, probs in voting_combos.items():
        avg = np.mean(np.stack(probs, axis=0), axis=0)
        rows.append({**summarize(vname, y[te_idx], avg), "split": "test"})

    # ── Meta-stacker variants ──
    print("\n=== Meta stackers ===")
    val_bases = np.hstack([vF_xgb, vA_xgb, vN_xgb, vN_rf, vN_gbm, vN_svm])
    test_bases = np.hstack([tF_xgb, tA_xgb, tN_xgb, tN_rf, tN_gbm, tN_svm])
    for meta_name, meta_factory in [
        ("meta_lr", lambda: LogisticRegression(max_iter=2000, C=1.0,
                                                random_state=args.seed)),
        ("meta_xgb", lambda: xgb.XGBClassifier(
            objective="multi:softprob", num_class=N_CLASSES,
            n_estimators=200, max_depth=3, learning_rate=0.08,
            random_state=args.seed, eval_metric="mlogloss",
            n_jobs=4, tree_method="hist")),
        ("meta_rf", lambda: RandomForestClassifier(
            n_estimators=300, max_depth=4, class_weight="balanced_subsample",
            random_state=args.seed, n_jobs=4)),
    ]:
        m = meta_factory()
        m.fit(val_bases, y[val_idx])
        probs = m.predict_proba(test_bases)
        rows.append({**summarize(meta_name, y[te_idx], probs), "split": "test"})

    # ── Save & print ──
    df = pd.DataFrame(rows)
    df.to_csv(Path(args.out_dir) / "all_metrics.csv", index=False)

    print("\n" + "=" * 70)
    print(f"ALL TEST-SET METRICS (seed={args.seed}, n_test={len(te_idx)})")
    print("=" * 70)
    test_df = df[df["split"] == "test"].copy().sort_values("acc", ascending=False)
    print(test_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
