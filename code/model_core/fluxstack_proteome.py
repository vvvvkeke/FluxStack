"""FluxStack with sgRNA + proteome features added.

9 base learners @ equal weight + LR meta:
  1. GNN_mfg
  2. GNN_fcorr
  3. XGB_flux
  4. XGB_alloc
  5. XGB_anno
  6. RF_anno
  7. GBM_anno
  8. XGB_sgrna   (Miao 2023 23-dim)
  9. XGB_proteome   (Jahn 2018 41-dim)  ← NEW

Fixed seed=42, 80/10/10 stratified split (same as fluxstack_final.py).
"""
from __future__ import annotations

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
SEED = 42

DATA_DIR = "data/synechocystis_crispri_full"
PREFIX = "syn_323_alloc"
LABEL_CSV = "Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv"
ALLOC_CSV = "_proteome_alloc_raw.csv"
ANNO_NPZ = "data/synechocystis_crispri_full/syn_323_annotation.npz"
SGRNA_NPZ = "data/synechocystis_crispri_full/syn_323_sgrna.npz"
PROTEOME_NPZ = "data/synechocystis_crispri_full/syn_323_proteome.npz"
MFG_CSV = "Synechocystis sp/lstm_gnn_4class_mfg_tuned4_predictions.csv"
FCORR_CSV = "Synechocystis sp/lstm_gnn_4class_fcorr_tuned_predictions.csv"
OUT_DIR = Path("Synechocystis sp/final/fluxstack_proteome")


def make_xgb(s):
    return xgb.XGBClassifier(
        objective="multi:softprob", num_class=N_CLASSES,
        n_estimators=600, max_depth=8, learning_rate=0.04,
        subsample=0.9, colsample_bytree=0.7, reg_lambda=1.0,
        random_state=s, eval_metric="mlogloss",
        n_jobs=4, tree_method="hist",
    )


def make_rf(s):
    return RandomForestClassifier(
        n_estimators=500, min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=s, n_jobs=4,
    )


def make_gbm(s):
    return GradientBoostingClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.85, random_state=s,
    )


def fit_proba(model, X_tr, y_tr, X_val, X_te):
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_val), model.predict_proba(X_te)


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


def load_npz_features(path, gene_order):
    d = np.load(path, allow_pickle=True)
    lookup = {g: d["X"][i] for i, g in enumerate(list(d["gene_order"]))}
    n_feat = d["X"].shape[1]
    X = np.zeros((len(gene_order), n_feat), dtype=np.float32)
    for i, g in enumerate(gene_order):
        if g in lookup:
            X[i] = lookup[g]
    return X


def per_class_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average=None,
                    labels=[0, 1, 2, 3], zero_division=0)


def evaluate(name, y_true, probs):
    pred = probs.argmax(1)
    per = per_class_f1(y_true, pred)
    return {
        "name": name,
        "acc": accuracy_score(y_true, pred),
        "bacc": balanced_accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro",
                              labels=[0, 1, 2, 3], zero_division=0),
        "weighted_f1": f1_score(y_true, pred, average="weighted",
                                 labels=[0, 1, 2, 3], zero_division=0),
        "f1_LIE": per[0], "f1_HLE": per[1],
        "f1_LLE": per[2], "f1_LINE": per[3],
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Data ──
    labels = pd.read_csv(LABEL_CSV)
    cls_map = {c: i for i, c in enumerate(CLASS_ORDER)}
    labels = labels[labels["dynamic_category"].isin(cls_map)].copy()
    labels["y"] = labels["dynamic_category"].map(cls_map)
    per_gene = _load_flux(DATA_DIR, PREFIX)
    gene_order = sorted([g for g in labels["gene_id"] if g in per_gene])
    y = np.array([int(labels.set_index("gene_id").loc[g, "y"])
                  for g in gene_order], dtype=np.int64)
    X_flux = build_feature_matrix(per_gene, gene_order)
    X_alloc = load_alloc_features(ALLOC_CSV, gene_order)
    X_anno = load_npz_features(ANNO_NPZ, gene_order)
    X_sgrna = load_npz_features(SGRNA_NPZ, gene_order)
    X_proteome = load_npz_features(PROTEOME_NPZ, gene_order)
    print(f"[load] {len(gene_order)} genes; classes "
          f"{dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"[feat] flux={X_flux.shape} alloc={X_alloc.shape} "
          f"anno={X_anno.shape} sgrna={X_sgrna.shape} proteome={X_proteome.shape}")

    gnn_mfg_full = load_gnn_probs(MFG_CSV, gene_order)
    gnn_fcorr_full = load_gnn_probs(FCORR_CSV, gene_order)

    # ── 80/10/10 split ──
    idx = np.arange(len(y))
    tr_idx, rest = train_test_split(idx, test_size=0.20, stratify=y,
                                     random_state=SEED)
    val_idx, te_idx = train_test_split(rest, test_size=0.50,
                                        stratify=y[rest], random_state=SEED)
    print(f"[split] train {len(tr_idx)} val {len(val_idx)} test {len(te_idx)}")

    # ── Base learners ──
    v_flux, t_flux = fit_proba(make_xgb(SEED),
                                X_flux[tr_idx], y[tr_idx],
                                X_flux[val_idx], X_flux[te_idx])
    v_alloc, t_alloc = fit_proba(make_xgb(SEED + 10),
                                  X_alloc[tr_idx], y[tr_idx],
                                  X_alloc[val_idx], X_alloc[te_idx])
    v_anno_x, t_anno_x = fit_proba(make_xgb(SEED + 20),
                                    X_anno[tr_idx], y[tr_idx],
                                    X_anno[val_idx], X_anno[te_idx])
    v_anno_r, t_anno_r = fit_proba(make_rf(SEED + 20),
                                    X_anno[tr_idx], y[tr_idx],
                                    X_anno[val_idx], X_anno[te_idx])
    v_anno_g, t_anno_g = fit_proba(make_gbm(SEED + 20),
                                    X_anno[tr_idx], y[tr_idx],
                                    X_anno[val_idx], X_anno[te_idx])
    v_sg, t_sg = fit_proba(make_xgb(SEED + 30),
                            X_sgrna[tr_idx], y[tr_idx],
                            X_sgrna[val_idx], X_sgrna[te_idx])
    v_pr, t_pr = fit_proba(make_xgb(SEED + 40),
                            X_proteome[tr_idx], y[tr_idx],
                            X_proteome[val_idx], X_proteome[te_idx])
    v_mfg = gnn_mfg_full[val_idx]; t_mfg = gnn_mfg_full[te_idx]
    v_fcorr = gnn_fcorr_full[val_idx]; t_fcorr = gnn_fcorr_full[te_idx]

    base_records = []
    for bname, t in [
        ("GNN_mfg", t_mfg), ("GNN_fcorr", t_fcorr),
        ("XGB_flux", t_flux), ("XGB_alloc", t_alloc),
        ("XGB_anno", t_anno_x), ("RF_anno", t_anno_r), ("GBM_anno", t_anno_g),
        ("XGB_sgrna", t_sg), ("XGB_proteome", t_pr),
    ]:
        base_records.append(evaluate(bname, y[te_idx], t))

    # ── Stacked variants ──
    stack_variants = {
        "FluxStack_7base_orig":            ([v_mfg,v_fcorr,v_flux,v_alloc,v_anno_x,v_anno_r,v_anno_g],
                                             [t_mfg,t_fcorr,t_flux,t_alloc,t_anno_x,t_anno_r,t_anno_g]),
        "FluxStack_8base_with_proteome":   ([v_mfg,v_fcorr,v_flux,v_alloc,v_anno_x,v_anno_r,v_anno_g,v_pr],
                                             [t_mfg,t_fcorr,t_flux,t_alloc,t_anno_x,t_anno_r,t_anno_g,t_pr]),
        "FluxStack_9base_full":            ([v_mfg,v_fcorr,v_flux,v_alloc,v_anno_x,v_anno_r,v_anno_g,v_sg,v_pr],
                                             [t_mfg,t_fcorr,t_flux,t_alloc,t_anno_x,t_anno_r,t_anno_g,t_sg,t_pr]),
        "FluxStack_anno+alloc+proteome":   ([v_alloc,v_anno_x,v_anno_r,v_anno_g,v_pr],
                                             [t_alloc,t_anno_x,t_anno_r,t_anno_g,t_pr]),
        "FluxStack_proteome+alloc":        ([v_alloc,v_pr],
                                             [t_alloc,t_pr]),
    }

    stack_records = []
    for sv_name, (vs, ts) in stack_variants.items():
        Xv = np.hstack(vs); Xt = np.hstack(ts)
        meta = LogisticRegression(max_iter=3000, C=1.0, random_state=SEED)
        meta.fit(Xv, y[val_idx])
        probs = meta.predict_proba(Xt)
        stack_records.append(evaluate(sv_name, y[te_idx], probs))

    # ── Save & print ──
    df = pd.DataFrame(base_records + stack_records)
    df.to_csv(OUT_DIR / "all_metrics.csv", index=False)

    print("\n" + "=" * 70)
    print("BASE LEARNER TEST METRICS")
    print("=" * 70)
    for m in base_records:
        print(f"  {m['name']:>12s}  acc={m['acc']:.4f}  macroF1={m['macro_f1']:.4f}  "
              f"F1=[LIE {m['f1_LIE']:.3f}|HLE {m['f1_HLE']:.3f}|"
              f"LLE {m['f1_LLE']:.3f}|LINE {m['f1_LINE']:.3f}]")

    print("\n" + "=" * 70)
    print("STACKED VARIANTS")
    print("=" * 70)
    for m in stack_records:
        print(f"  {m['name']:>34s}  acc={m['acc']:.4f}  macroF1={m['macro_f1']:.4f}  "
              f"F1=[LIE {m['f1_LIE']:.3f}|HLE {m['f1_HLE']:.3f}|"
              f"LLE {m['f1_LLE']:.3f}|LINE {m['f1_LINE']:.3f}]")

    # Pick the highest-acc stack and save its confusion
    best = max(stack_records, key=lambda r: r["acc"])
    best_name = best["name"]
    Xv = np.hstack(stack_variants[best_name][0])
    Xt = np.hstack(stack_variants[best_name][1])
    meta = LogisticRegression(max_iter=3000, C=1.0, random_state=SEED)
    meta.fit(Xv, y[val_idx])
    pred = meta.predict_proba(Xt).argmax(1)
    cm = confusion_matrix(y[te_idx], pred, labels=[0, 1, 2, 3])
    cm_df = pd.DataFrame(cm,
                         index=[f"true_{SHORT_LIST[i]}" for i in range(N_CLASSES)],
                         columns=[f"pred_{SHORT_LIST[i]}" for i in range(N_CLASSES)])
    cm_df.to_csv(OUT_DIR / f"confusion_{best_name}.csv")
    print(f"\nBest stack: {best_name}  acc={best['acc']:.4f}")
    print(cm_df.to_string())
    print(f"\n[save] {OUT_DIR}/all_metrics.csv")


if __name__ == "__main__":
    main()
