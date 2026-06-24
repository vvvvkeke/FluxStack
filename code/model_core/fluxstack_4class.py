"""4-class FluxStack: GNN_mfg + GNN_fcorr + XGB(flux) + LR meta.

Reads OOF predictions from:
  - GNN_mfg (lstm_gnn_4class_mfg_predictions.csv)
  - GNN_fcorr (lstm_gnn_4class_fcorr_predictions.csv)
  - XGB on flux (computed inline from syn_323_alloc data)
  - Optionally: alloc-only XGB

Trains LogisticRegression meta over the concatenated probabilities.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score,
)
from sklearn.model_selection import StratifiedKFold

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from synechocystis_stacking_4class import (
    CLASS_ORDER, SHORT, build_feature_matrix, load_alloc_features,
)

N_CLASSES = 4
SHORT_LIST = ["LIE", "HLE", "LLE", "LINE"]   # ordered class abbreviation list
                                             # (SHORT in stacking_4class is a dict)


def load_per_gene_flux(data_dir: str, prefix: str) -> dict:
    """Load per-gene flux array from the new alloc-overlay sampling."""
    per_gene = {}
    for cls in SHORT_LIST:
        d = Path(data_dir) / f"{prefix}_{cls}_checkpoint"
        if not d.exists():
            continue
        for npz_file in d.glob("*.npz"):
            data = np.load(npz_file)
            per_gene[str(data["z"][0])] = data["x"].astype(np.float32)
    return per_gene


def load_gnn_probs(csv_path: str, gene_order: list) -> np.ndarray:
    """Load OOF probabilities from a GNN prediction CSV; return (n_genes, 4)."""
    df = pd.read_csv(csv_path)
    out = np.zeros((len(gene_order), N_CLASSES), dtype=np.float32)
    by_gene = df.set_index("gene_id")
    for i, g in enumerate(gene_order):
        if g in by_gene.index:
            row = by_gene.loc[g]
            if isinstance(row, pd.DataFrame):   # duplicates
                row = row.iloc[0]
            for c, short in enumerate(SHORT_LIST):
                out[i, c] = float(row[f"p_{short}"])
    return out


def make_xgb(seed=42):
    return xgb.XGBClassifier(
        objective="multi:softprob", num_class=N_CLASSES,
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.6, reg_lambda=1.0,
        random_state=seed, eval_metric="mlogloss",
        n_jobs=4, tree_method="hist",
    )


def make_meta(seed=42):
    return LogisticRegression(max_iter=2000, C=1.0, random_state=seed)


def summarize(name, y, oof):
    pred = oof.argmax(1)
    acc = accuracy_score(y, pred)
    bacc = balanced_accuracy_score(y, pred)
    mf1 = f1_score(y, pred, average="macro")
    per = f1_score(y, pred, average=None, labels=[0, 1, 2, 3])
    print(f"\n[{name}] OOF acc={acc:.4f}  bacc={bacc:.4f}  macroF1={mf1:.4f}")
    print(f"    F1: LIE={per[0]:.3f} HLE={per[1]:.3f} LLE={per[2]:.3f} LINE={per[3]:.3f}")
    return dict(name=name, acc=acc, bacc=bacc, macro_f1=mf1,
                f1_LIE=per[0], f1_HLE=per[1], f1_LLE=per[2], f1_LINE=per[3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/synechocystis_crispri_full")
    ap.add_argument("--prefix", default="syn_323_alloc")
    ap.add_argument("--label_csv",
                    default="Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv")
    ap.add_argument("--mfg_csv",
                    default="Synechocystis sp/lstm_gnn_4class_mfg_predictions.csv")
    ap.add_argument("--fcorr_csv",
                    default="Synechocystis sp/lstm_gnn_4class_fcorr_predictions.csv")
    ap.add_argument("--alloc_csv", default="_proteome_alloc_raw.csv")
    ap.add_argument("--out_dir", default="Synechocystis sp/final/fluxstack_4class")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # ── Labels ──
    labels_df = pd.read_csv(args.label_csv)
    cls_map = {c: i for i, c in enumerate(CLASS_ORDER)}
    labels_df = labels_df[labels_df["dynamic_category"].isin(cls_map)].copy()
    labels_df["y"] = labels_df["dynamic_category"].map(cls_map)

    # ── Flux samples (gene → (n_samples, n_rxns)) ──
    per_gene = load_per_gene_flux(args.data_dir, args.prefix)
    print(f"[load] {len(per_gene)} genes sampled")

    gene_order = sorted([g for g in labels_df["gene_id"] if g in per_gene])
    y = np.array([int(labels_df.set_index("gene_id").loc[g, "y"])
                  for g in gene_order], dtype=np.int32)
    print(f"[load] {len(gene_order)} genes have both flux samples and labels")
    print(f"[load] class counts: {dict(zip(*np.unique(y, return_counts=True)))}")

    # ── Flux features ──
    X_flux = build_feature_matrix(per_gene, gene_order)
    print(f"[feat] flux feature matrix: {X_flux.shape}")

    # ── Alloc features ──
    X_alloc = load_alloc_features(args.alloc_csv, gene_order)
    print(f"[feat] alloc feature matrix: {X_alloc.shape}")

    # ── GNN OOF probabilities (precomputed) ──
    oof_mfg = load_gnn_probs(args.mfg_csv, gene_order)
    oof_fcorr = load_gnn_probs(args.fcorr_csv, gene_order)
    print(f"[load] GNN MFG probs: {oof_mfg.shape}  (sum check: {oof_mfg.sum(axis=1).mean():.3f})")
    print(f"[load] GNN fcorr probs: {oof_fcorr.shape}")

    # ── XGB OOF on flux & alloc ──
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    n = len(y)
    oof_flux = np.zeros((n, N_CLASSES), dtype=np.float32)
    oof_alloc = np.zeros((n, N_CLASSES), dtype=np.float32)

    print(f"\n[base] training XGB(flux) and XGB(alloc) base learners ({args.n_folds}-fold)...")
    for fold, (tr, te) in enumerate(skf.split(np.zeros(n), y), 1):
        m_flux = make_xgb(args.seed + fold)
        m_flux.fit(X_flux[tr], y[tr])
        oof_flux[te] = m_flux.predict_proba(X_flux[te])

        m_alloc = make_xgb(args.seed + 100 + fold)
        m_alloc.fit(X_alloc[tr], y[tr])
        oof_alloc[te] = m_alloc.predict_proba(X_alloc[te])

        print(f"  fold {fold}: flux acc={accuracy_score(y[te], oof_flux[te].argmax(1)):.3f}  "
              f"alloc acc={accuracy_score(y[te], oof_alloc[te].argmax(1)):.3f}")

    # ── Base learner summaries ──
    base_metrics = [
        summarize("GNN_mfg",   y, oof_mfg),
        summarize("GNN_fcorr", y, oof_fcorr),
        summarize("XGB_flux",  y, oof_flux),
        summarize("XGB_alloc", y, oof_alloc),
    ]

    # ── Meta stacking (LR over concatenated probs) ──
    bases = {
        "mfg+fcorr+xgb_flux": [oof_mfg, oof_fcorr, oof_flux],
        "mfg+fcorr+xgb_flux+xgb_alloc": [oof_mfg, oof_fcorr, oof_flux, oof_alloc],
    }
    for meta_name, base_list in bases.items():
        Xmeta = np.hstack(base_list)
        oof_meta = np.zeros((n, N_CLASSES), dtype=np.float32)
        skf2 = StratifiedKFold(n_splits=args.n_folds, shuffle=True,
                               random_state=args.seed + 1)
        for fold, (tr, te) in enumerate(skf2.split(Xmeta, y), 1):
            meta = make_meta(args.seed + fold)
            meta.fit(Xmeta[tr], y[tr])
            oof_meta[te] = meta.predict_proba(Xmeta[te])
        m = summarize(meta_name, y, oof_meta)
        base_metrics.append(m)
        # Save predictions for this combo
        out_pred = pd.DataFrame({
            "gene_id": gene_order, "y_true": y,
            "true_class": [SHORT[int(v)] for v in y],
            **{f"p_{SHORT[c]}": oof_meta[:, c] for c in range(N_CLASSES)},
            "pred": [SHORT[int(v)] for v in oof_meta.argmax(1)],
        })
        safe_name = meta_name.replace("+", "_")
        out_pred.to_csv(Path(args.out_dir) / f"stack_pred_{safe_name}.csv", index=False)

    # Confusion matrix on the richer combo
    Xmeta = np.hstack([oof_mfg, oof_fcorr, oof_flux, oof_alloc])
    oof_full = np.zeros((n, N_CLASSES), dtype=np.float32)
    skf2 = StratifiedKFold(n_splits=args.n_folds, shuffle=True,
                           random_state=args.seed + 1)
    for fold, (tr, te) in enumerate(skf2.split(Xmeta, y), 1):
        meta = make_meta(args.seed + fold)
        meta.fit(Xmeta[tr], y[tr])
        oof_full[te] = meta.predict_proba(Xmeta[te])
    pred = oof_full.argmax(1)

    cm = confusion_matrix(y, pred, labels=[0, 1, 2, 3])
    cm_df = pd.DataFrame(cm,
                         index=[f"true_{SHORT[i]}" for i in range(N_CLASSES)],
                         columns=[f"pred_{SHORT[i]}" for i in range(N_CLASSES)])

    print("\n" + "=" * 70)
    print("FINAL 4-CLASS FLUXSTACK SUMMARY")
    print("=" * 70)
    df_metrics = pd.DataFrame(base_metrics)
    print(df_metrics.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\nFull stack confusion (rows=true, cols=pred):")
    print(cm_df.to_string())

    print("\nFull stack classification report:")
    print(classification_report(y, pred, labels=[0, 1, 2, 3],
                                target_names=SHORT, digits=3))

    df_metrics.to_csv(Path(args.out_dir) / "all_metrics.csv", index=False)
    cm_df.to_csv(Path(args.out_dir) / "stack_full_confusion.csv")
    print(f"\n[save] {args.out_dir}/")


if __name__ == "__main__":
    main()
