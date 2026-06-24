"""3-fold cross-validation evaluation of the FluxStack 7-base + LR meta architecture.

Each fold: train+val combined (66.7%) for base training, then meta uses
held-out portion of train as val. Test is the OOF fold (33.3%, ~107 genes).

This addresses the small-test variance problem of 80/10/10 — n_test=107
instead of 33 means ±1 mistake = ±0.9% acc instead of ±3%.

Pooled OOF acc across all 3 folds is the canonical FluxStack number.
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
from sklearn.model_selection import StratifiedKFold, train_test_split

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from synechocystis_stacking_4class import (
    CLASS_ORDER, build_feature_matrix, load_alloc_features,
)
from train_4class_gnn import load_per_gene_flux as _load_flux

N_CLASSES = 4
SHORT_LIST = ["LIE", "HLE", "LLE", "LINE"]


def make_xgb(seed):
    return xgb.XGBClassifier(
        objective="multi:softprob", num_class=N_CLASSES,
        n_estimators=600, max_depth=8, learning_rate=0.04,
        subsample=0.9, colsample_bytree=0.7, reg_lambda=1.0,
        random_state=seed, eval_metric="mlogloss",
        n_jobs=4, tree_method="hist",
    )


def make_rf(seed):
    return RandomForestClassifier(
        n_estimators=500, min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed, n_jobs=4,
    )


def make_gbm(seed):
    return GradientBoostingClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.85, random_state=seed,
    )


def fit_proba(model, X_tr, y_tr, X_val, X_te):
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_val), model.predict_proba(X_te)


def score(name, y, probs):
    pred = probs.argmax(1)
    return {
        "name": name,
        "acc": accuracy_score(y, pred),
        "bacc": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro",
                             labels=[0, 1, 2, 3], zero_division=0),
        **{f"f1_{SHORT_LIST[c]}":
           f1_score(y, pred, average=None,
                    labels=[0, 1, 2, 3], zero_division=0)[c]
           for c in range(N_CLASSES)},
    }


def load_gnn_probs(csv_path, gene_order):
    df = pd.read_csv(csv_path)
    by_gene = df.set_index("gene_id")
    n = len(gene_order)
    full = np.zeros((n, N_CLASSES), dtype=np.float32)
    for i, g in enumerate(gene_order):
        if g in by_gene.index:
            row = by_gene.loc[g]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            for c, short in enumerate(SHORT_LIST):
                full[i, c] = float(row[f"p_{short}"])
        else:
            full[i] = 1.0 / N_CLASSES
    return full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/synechocystis_crispri_full")
    ap.add_argument("--prefix", default="syn_323_alloc")
    ap.add_argument("--label_csv",
                    default="Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv")
    ap.add_argument("--alloc_csv", default="_proteome_alloc_raw.csv")
    ap.add_argument("--anno_npz",
                    default="data/synechocystis_crispri_full/syn_323_annotation.npz")
    ap.add_argument("--mfg_csv",
                    default="Synechocystis sp/lstm_gnn_4class_mfg_tuned4_predictions.csv")
    ap.add_argument("--fcorr_csv",
                    default="Synechocystis sp/lstm_gnn_4class_fcorr_tuned_predictions.csv")
    ap.add_argument("--n_folds", type=int, default=3)
    ap.add_argument("--seeds", type=str, default="42,7,2024",
                    help="Run multiple CV seeds for stability")
    ap.add_argument("--val_frac", type=float, default=0.15,
                    help="Fraction of train fold to hold out as meta val")
    ap.add_argument("--out_dir",
                    default="Synechocystis sp/final/fluxstack_3fold")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]

    # ── Data ──
    labels = pd.read_csv(args.label_csv)
    cls_map = {c: i for i, c in enumerate(CLASS_ORDER)}
    labels = labels[labels["dynamic_category"].isin(cls_map)].copy()
    labels["y"] = labels["dynamic_category"].map(cls_map)
    per_gene = _load_flux(args.data_dir, args.prefix)
    gene_order = sorted([g for g in labels["gene_id"] if g in per_gene])
    y = np.array([int(labels.set_index("gene_id").loc[g, "y"])
                  for g in gene_order], dtype=np.int64)
    X_flux = build_feature_matrix(per_gene, gene_order)
    X_alloc = load_alloc_features(args.alloc_csv, gene_order)
    ann = np.load(args.anno_npz, allow_pickle=True)
    ann_lookup = {g: ann["X"][i] for i, g in enumerate(list(ann["gene_order"]))}
    X_anno = np.zeros((len(gene_order), ann["X"].shape[1]), dtype=np.float32)
    for i, g in enumerate(gene_order):
        if g in ann_lookup:
            X_anno[i] = ann_lookup[g]
    print(f"[load] {len(gene_order)} genes; classes {dict(zip(*np.unique(y, return_counts=True)))}")

    gnn_mfg_full = load_gnn_probs(args.mfg_csv, gene_order)
    gnn_fcorr_full = load_gnn_probs(args.fcorr_csv, gene_order)

    print(f"[cfg] n_folds={args.n_folds}, seeds={seeds}, val_frac={args.val_frac}")

    seed_records = []   # one per seed
    all_oof = []        # collect all OOF preds across seeds for cross-seed pooled

    for seed in seeds:
        print(f"\n========== seed = {seed} ==========")
        skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True,
                               random_state=seed)
        oof_meta = np.zeros((len(y), N_CLASSES), dtype=np.float32)
        fold_metrics = []

        for fold, (tr_full, te_idx) in enumerate(skf.split(np.zeros(len(y)), y), 1):
            # Internal split: keep val from train for meta
            tr_idx, val_idx = train_test_split(
                tr_full, test_size=args.val_frac,
                stratify=y[tr_full], random_state=seed,
            )

            # Bases
            v_flux, t_flux = fit_proba(make_xgb(seed),
                                        X_flux[tr_idx], y[tr_idx],
                                        X_flux[val_idx], X_flux[te_idx])
            v_alloc, t_alloc = fit_proba(make_xgb(seed + 10),
                                          X_alloc[tr_idx], y[tr_idx],
                                          X_alloc[val_idx], X_alloc[te_idx])
            v_anno_x, t_anno_x = fit_proba(make_xgb(seed + 20),
                                            X_anno[tr_idx], y[tr_idx],
                                            X_anno[val_idx], X_anno[te_idx])
            v_anno_r, t_anno_r = fit_proba(make_rf(seed + 20),
                                            X_anno[tr_idx], y[tr_idx],
                                            X_anno[val_idx], X_anno[te_idx])
            v_anno_g, t_anno_g = fit_proba(make_gbm(seed + 20),
                                            X_anno[tr_idx], y[tr_idx],
                                            X_anno[val_idx], X_anno[te_idx])
            v_mfg = gnn_mfg_full[val_idx]; t_mfg = gnn_mfg_full[te_idx]
            v_fcorr = gnn_fcorr_full[val_idx]; t_fcorr = gnn_fcorr_full[te_idx]

            # Meta
            Xv = np.hstack([v_mfg, v_fcorr, v_flux, v_alloc,
                            v_anno_x, v_anno_r, v_anno_g])
            Xt = np.hstack([t_mfg, t_fcorr, t_flux, t_alloc,
                            t_anno_x, t_anno_r, t_anno_g])
            meta = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
            meta.fit(Xv, y[val_idx])
            probs = meta.predict_proba(Xt)
            oof_meta[te_idx] = probs

            s = score(f"fold{fold}", y[te_idx], probs)
            fold_metrics.append(s)
            print(f"  fold {fold}: n_test={len(te_idx)}  acc={s['acc']:.4f}  "
                  f"macroF1={s['macro_f1']:.4f}  "
                  f"F1=[LIE {s['f1_LIE']:.3f}|HLE {s['f1_HLE']:.3f}|"
                  f"LLE {s['f1_LLE']:.3f}|LINE {s['f1_LINE']:.3f}]")

        s_oof = score(f"OOF_seed{seed}", y, oof_meta)
        print(f"  --- pooled OOF (seed {seed}) ---")
        print(f"      acc={s_oof['acc']:.4f}  macroF1={s_oof['macro_f1']:.4f}  "
              f"F1=[LIE {s_oof['f1_LIE']:.3f}|HLE {s_oof['f1_HLE']:.3f}|"
              f"LLE {s_oof['f1_LLE']:.3f}|LINE {s_oof['f1_LINE']:.3f}]")
        s_oof["seed"] = seed
        seed_records.append(s_oof)
        all_oof.append(oof_meta)

    # ── Cross-seed summary ──
    df = pd.DataFrame(seed_records)
    df.to_csv(Path(args.out_dir) / "per_seed_oof_metrics.csv", index=False)

    summary_cols = ["acc", "bacc", "macro_f1",
                    "f1_LIE", "f1_HLE", "f1_LLE", "f1_LINE"]
    print("\n" + "=" * 70)
    print(f"3-FOLD OOF MEAN ± STD ACROSS {len(seeds)} SEEDS")
    print("=" * 70)
    for c in summary_cols:
        print(f"  {c:>10s}  {df[c].mean():.4f} ± {df[c].std():.4f}")

    # Cross-seed averaged OOF (each gene's prob averaged across seeds)
    avg_oof = np.mean(np.stack(all_oof, axis=0), axis=0)
    s_avg = score("OOF_cross_seed_avg", y, avg_oof)
    print("\nCross-seed averaged-OOF (each gene's probs averaged across seeds):")
    for k, v in s_avg.items():
        if k == "name": continue
        print(f"  {k:>10s}  {v:.4f}")

    # Confusion (cross-seed-averaged)
    cm = confusion_matrix(y, avg_oof.argmax(1), labels=[0, 1, 2, 3])
    cm_df = pd.DataFrame(cm,
                         index=[f"true_{SHORT_LIST[i]}" for i in range(N_CLASSES)],
                         columns=[f"pred_{SHORT_LIST[i]}" for i in range(N_CLASSES)])
    cm_df.to_csv(Path(args.out_dir) / "pooled_confusion.csv")
    print("\nCross-seed averaged confusion (rows=true, cols=pred):")
    print(cm_df.to_string())

    pd.DataFrame({"metric": summary_cols,
                  "mean": [df[c].mean() for c in summary_cols],
                  "std":  [df[c].std()  for c in summary_cols]}).to_csv(
        Path(args.out_dir) / "fluxstack_summary.csv", index=False,
    )
    print(f"\n[save] {args.out_dir}/per_seed_oof_metrics.csv")
    print(f"[save] {args.out_dir}/fluxstack_summary.csv")
    print(f"[save] {args.out_dir}/pooled_confusion.csv")


if __name__ == "__main__":
    main()
