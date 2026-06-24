"""Two-base stacking: alloc-only + flux-only XGB → LR meta.

Why this instead of concat (synechocystis_stacking_4class.py --alloc_csv)?
  Concat (3136 flux + 18 alloc) lets XGB ignore the 18 alloc cols via
  colsample_bytree=0.6 → alloc signal washed out (we measured acc=0.444 vs
  baseline 0.460). Stacking forces each base to be evaluated on its OWN
  features, then a small meta model combines their probabilities.

Procedure (gene-level, no leakage):
  for each fold:
      train base_flux on flux of training genes
      train base_alloc on alloc of training genes
      predict probabilities on held-out genes
  → assemble OOF probabilities for all genes
  Train LogisticRegression(meta) on those probabilities, evaluated by 5-fold CV
  Also output the test-fold metrics from a single stacked CV pass.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score,
)
from sklearn.model_selection import StratifiedKFold

import xgboost as xgb

# Reuse existing loaders from the 4-class baseline
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synechocystis_stacking_4class import (
    CLASS_ORDER, SHORT, load_flux_per_gene, build_feature_matrix,
    load_alloc_features,
)


def make_xgb(seed=42):
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=4,
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.6,
        reg_lambda=1.0,
        random_state=seed,
        eval_metric="mlogloss",
        n_jobs=4,
        tree_method="hist",
    )


def make_meta(seed=42):
    return LogisticRegression(
        max_iter=2000, C=1.0, random_state=seed,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/synechocystis_crispri_full")
    ap.add_argument("--prefix", default="syn_323_1x")
    ap.add_argument("--alloc_csv", default="_proteome_alloc_raw.csv")
    ap.add_argument("--label_csv",
                    default="Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv")
    ap.add_argument("--out_dir", default="Synechocystis sp/final/our_model_4class_stack")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # ── Load flux features ──
    print(f"[load] flux samples from {args.data_dir} (prefix={args.prefix})")
    per_gene, _ = load_flux_per_gene(args.data_dir, prefix=args.prefix)

    # ── Load labels and intersect with flux-sampled genes ──
    labels_df = pd.read_csv(args.label_csv)
    flux_genes = set(per_gene.keys())
    labels_df = labels_df[labels_df["gene_id"].isin(flux_genes)].copy()
    cat_to_idx = {c: i for i, c in enumerate(CLASS_ORDER)}
    labels_df["y"] = labels_df["dynamic_category"].map(cat_to_idx)
    gene_order = labels_df["gene_id"].tolist()
    y = labels_df["y"].to_numpy(dtype=np.int32)

    # ── Build feature matrices ──
    X_flux = build_feature_matrix(per_gene, gene_order)
    X_alloc = load_alloc_features(args.alloc_csv, gene_order)
    print(f"[feat] X_flux={X_flux.shape}  X_alloc={X_alloc.shape}  n_genes={len(gene_order)}")
    print(f"[label] class counts: {labels_df['dynamic_category'].value_counts().to_dict()}")

    # ── OOF predictions per base learner ──
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    n = len(y)
    oof_flux = np.zeros((n, 4))
    oof_alloc = np.zeros((n, 4))

    for fold, (tr, te) in enumerate(skf.split(np.zeros(n), y), 1):
        # flux base
        m_flux = make_xgb(args.seed + fold)
        m_flux.fit(X_flux[tr], y[tr])
        oof_flux[te] = m_flux.predict_proba(X_flux[te])

        # alloc base
        m_alloc = make_xgb(args.seed + 100 + fold)
        m_alloc.fit(X_alloc[tr], y[tr])
        oof_alloc[te] = m_alloc.predict_proba(X_alloc[te])

        # Per-fold base-learner accuracies (sanity)
        acc_f = accuracy_score(y[te], oof_flux[te].argmax(1))
        acc_a = accuracy_score(y[te], oof_alloc[te].argmax(1))
        print(f"  fold {fold}: base_flux acc={acc_f:.3f}  base_alloc acc={acc_a:.3f}")

    # ── Base learner overall metrics ──
    def summarize(name, oof):
        pred = oof.argmax(1)
        acc = accuracy_score(y, pred)
        bacc = balanced_accuracy_score(y, pred)
        mf1 = f1_score(y, pred, average="macro")
        per = f1_score(y, pred, average=None, labels=[0, 1, 2, 3])
        print(f"\n[base/{name}] OOF acc={acc:.4f}  bacc={bacc:.4f}  macroF1={mf1:.4f}")
        print(f"    F1: LIE={per[0]:.3f} HLE={per[1]:.3f} LLE={per[2]:.3f} LINE={per[3]:.3f}")
        return {"name": name, "acc": acc, "bacc": bacc, "macro_f1": mf1,
                "f1_LIE": per[0], "f1_HLE": per[1], "f1_LLE": per[2], "f1_LINE": per[3]}

    base_metrics = [summarize("flux", oof_flux), summarize("alloc", oof_alloc)]

    # ── Meta stacking ──
    # Meta input: [4 probs from flux base, 4 probs from alloc base] = 8-d
    Xmeta = np.hstack([oof_flux, oof_alloc])

    # Evaluate meta via nested 5-fold (use the same outer folds for a fair compare)
    skf2 = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed + 1)
    oof_meta = np.zeros((n, 4))
    for fold, (tr, te) in enumerate(skf2.split(Xmeta, y), 1):
        meta = make_meta(args.seed + fold)
        meta.fit(Xmeta[tr], y[tr])
        oof_meta[te] = meta.predict_proba(Xmeta[te])

    meta_metrics = summarize("meta", oof_meta)

    # ── Single-base baselines for record ──
    print("\n" + "=" * 70)
    print("SUMMARY (5-fold OOF accuracy)")
    print("=" * 70)
    print(f"  flux-only base     : acc={base_metrics[0]['acc']:.4f}  macroF1={base_metrics[0]['macro_f1']:.4f}")
    print(f"  alloc-only base    : acc={base_metrics[1]['acc']:.4f}  macroF1={base_metrics[1]['macro_f1']:.4f}")
    print(f"  flux+alloc stacked : acc={meta_metrics['acc']:.4f}  macroF1={meta_metrics['macro_f1']:.4f}")
    delta = meta_metrics['acc'] - base_metrics[0]['acc']
    print(f"  Δ vs flux-only     : {delta:+.4f}")

    # ── Confusion matrix on stacked predictions ──
    pred_meta = oof_meta.argmax(1)
    cm = confusion_matrix(y, pred_meta, labels=[0, 1, 2, 3])
    cm_df = pd.DataFrame(
        cm, index=[f"true_{SHORT[i]}" for i in range(4)],
        columns=[f"pred_{SHORT[i]}" for i in range(4)],
    )
    print("\nStacked confusion matrix (rows=true, cols=pred):")
    print(cm_df.to_string())

    # ── Save predictions for follow-up analysis ──
    pred_df = pd.DataFrame({
        "gene_id": gene_order, "y_true": y,
        "true_class": [SHORT[int(v)] for v in y],
        **{f"p_flux_{SHORT[c]}": oof_flux[:, c] for c in range(4)},
        **{f"p_alloc_{SHORT[c]}": oof_alloc[:, c] for c in range(4)},
        **{f"p_meta_{SHORT[c]}": oof_meta[:, c] for c in range(4)},
        "pred_meta": [SHORT[int(v)] for v in pred_meta],
    })
    pred_df.to_csv(os.path.join(args.out_dir, "stack_predictions.csv"), index=False)
    cm_df.to_csv(os.path.join(args.out_dir, "stack_confusion.csv"))
    pd.DataFrame(base_metrics + [meta_metrics]).to_csv(
        os.path.join(args.out_dir, "stack_metrics.csv"), index=False,
    )

    print(f"\n[save] {args.out_dir}/stack_predictions.csv")
    print(f"[save] {args.out_dir}/stack_metrics.csv")

    # Classification report
    print("\nFinal classification report (stacked):")
    print(classification_report(
        y, pred_meta, labels=[0, 1, 2, 3],
        target_names=["LIE", "HLE", "LLE", "LINE"], digits=3,
    ))


if __name__ == "__main__":
    main()
