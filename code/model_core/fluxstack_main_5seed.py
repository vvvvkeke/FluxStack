"""5-seed evaluation of the chosen FluxStack architecture.

Architecture (frozen):
  6 base learners @ equal weight in meta input:
    - GNN_mfg  (4-class SAGE, pre-trained OOF)
    - GNN_fcorr (4-class SAGE, pre-trained OOF)
    - XGB_flux  (3136-dim flux mean+std)
    - XGB_alloc (36-dim proteome allocation ratios)
    - XGB_anno  (120-dim KEGG/EC/keyword)
    - RF_anno
    - GBM_anno
  → LR meta (l2, C=1.0)

GNN OOF predictions are loaded from existing CSVs (single 5-fold CV result,
robust enough to reuse across split seeds). XGB/RF/GBM bases are retrained
per seed on the seed-specific 80/10/10 split.

Reports:
  - Per-seed test acc, macro F1, per-class F1
  - Mean ± std across seeds
  - Per-base learner stats for context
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
    acc = accuracy_score(y, pred)
    bacc = balanced_accuracy_score(y, pred)
    mf1 = f1_score(y, pred, average="macro", labels=[0, 1, 2, 3], zero_division=0)
    per = f1_score(y, pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    return {"name": name, "acc": acc, "bacc": bacc, "macro_f1": mf1,
            "f1_LIE": per[0], "f1_HLE": per[1], "f1_LLE": per[2], "f1_LINE": per[3]}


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
    ap.add_argument("--seeds", type=str, default="42,7,2024,99,1234")
    ap.add_argument("--out_dir",
                    default="Synechocystis sp/final/fluxstack_main")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"[cfg] seeds = {seeds}")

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
    print(f"[feat] flux={X_flux.shape} alloc={X_alloc.shape} anno={X_anno.shape}")

    # ── GNN OOF (load once, project per split) ──
    gnn_mfg_full = load_gnn_probs(args.mfg_csv, gene_order)
    gnn_fcorr_full = load_gnn_probs(args.fcorr_csv, gene_order)

    # ── Per-seed evaluation ──
    per_seed = []   # list of dicts
    per_seed_cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)

    for seed in seeds:
        idx = np.arange(len(y))
        tr_idx, rest = train_test_split(idx, test_size=0.20, stratify=y,
                                         random_state=seed)
        val_idx, te_idx = train_test_split(rest, test_size=0.50,
                                            stratify=y[rest],
                                            random_state=seed)
        # Tabular bases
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
        # GNN OOF on val/test
        v_mfg = gnn_mfg_full[val_idx]; t_mfg = gnn_mfg_full[te_idx]
        v_fcorr = gnn_fcorr_full[val_idx]; t_fcorr = gnn_fcorr_full[te_idx]

        # Per-base test scores
        seed_record = {"seed": seed}
        for bname, t in [
            ("mfg", t_mfg), ("fcorr", t_fcorr),
            ("flux", t_flux), ("alloc", t_alloc),
            ("anno_xgb", t_anno_x), ("anno_rf", t_anno_r),
            ("anno_gbm", t_anno_g),
        ]:
            s = score(bname, y[te_idx], t)
            seed_record[f"{bname}_acc"] = s["acc"]
            seed_record[f"{bname}_macroF1"] = s["macro_f1"]

        # Stacked meta (all_eq + LR l2 C=1.0)
        Xv = np.hstack([v_mfg, v_fcorr, v_flux, v_alloc,
                        v_anno_x, v_anno_r, v_anno_g])
        Xt = np.hstack([t_mfg, t_fcorr, t_flux, t_alloc,
                        t_anno_x, t_anno_r, t_anno_g])
        meta = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
        meta.fit(Xv, y[val_idx])
        probs = meta.predict_proba(Xt)
        s = score("FluxStack_all_eq_LR", y[te_idx], probs)
        seed_record.update({
            "fluxstack_acc": s["acc"],
            "fluxstack_bacc": s["bacc"],
            "fluxstack_macroF1": s["macro_f1"],
            "fluxstack_F1_LIE": s["f1_LIE"],
            "fluxstack_F1_HLE": s["f1_HLE"],
            "fluxstack_F1_LLE": s["f1_LLE"],
            "fluxstack_F1_LINE": s["f1_LINE"],
        })

        # Pooled CM update
        per_seed_cm += confusion_matrix(y[te_idx], probs.argmax(1),
                                         labels=[0, 1, 2, 3])
        per_seed.append(seed_record)
        print(f"  seed={seed}: FluxStack acc={s['acc']:.4f}  macroF1={s['macro_f1']:.4f}  "
              f"F1=[LIE {s['f1_LIE']:.3f}|HLE {s['f1_HLE']:.3f}|"
              f"LLE {s['f1_LLE']:.3f}|LINE {s['f1_LINE']:.3f}]")

    # ── Summarize ──
    df = pd.DataFrame(per_seed)
    df.to_csv(Path(args.out_dir) / "per_seed_metrics.csv", index=False)

    summary_cols = ["fluxstack_acc", "fluxstack_bacc", "fluxstack_macroF1",
                    "fluxstack_F1_LIE", "fluxstack_F1_HLE",
                    "fluxstack_F1_LLE", "fluxstack_F1_LINE"]
    means = df[summary_cols].mean()
    stds = df[summary_cols].std()
    print("\n" + "=" * 70)
    print(f"5-SEED MEAN ± STD (FluxStack: 7-base + LR meta @ C=1.0)")
    print("=" * 70)
    for c in summary_cols:
        nice = c.replace("fluxstack_", "")
        print(f"  {nice:12s}  {means[c]:.4f} ± {stds[c]:.4f}")

    # Per-base context
    print("\nBase-learner mean acc/macroF1 across seeds:")
    for b in ["mfg", "fcorr", "flux", "alloc", "anno_xgb", "anno_rf", "anno_gbm"]:
        a_col, m_col = f"{b}_acc", f"{b}_macroF1"
        print(f"  {b:>10s}  acc={df[a_col].mean():.3f}±{df[a_col].std():.3f}  "
              f"mF1={df[m_col].mean():.3f}±{df[m_col].std():.3f}")

    # Pooled confusion across all seeds
    pooled_cm = pd.DataFrame(per_seed_cm,
                             index=[f"true_{SHORT_LIST[i]}" for i in range(N_CLASSES)],
                             columns=[f"pred_{SHORT_LIST[i]}" for i in range(N_CLASSES)])
    pooled_cm.to_csv(Path(args.out_dir) / "pooled_confusion.csv")
    print("\nPooled confusion (sum across seeds):")
    print(pooled_cm.to_string())

    # Save summary
    pd.DataFrame({
        "metric": summary_cols,
        "mean": [means[c] for c in summary_cols],
        "std": [stds[c] for c in summary_cols],
    }).to_csv(Path(args.out_dir) / "fluxstack_summary.csv", index=False)
    print(f"\n[save] {args.out_dir}/per_seed_metrics.csv")
    print(f"[save] {args.out_dir}/fluxstack_summary.csv")
    print(f"[save] {args.out_dir}/pooled_confusion.csv")


if __name__ == "__main__":
    main()
