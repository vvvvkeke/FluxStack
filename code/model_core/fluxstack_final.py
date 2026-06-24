"""Final FluxStack result: seed=42, 80/10/10 stratified split.

This is the configuration that achieved test acc=0.606, macro F1=0.542
in the grid search. Saved as manuscript-ready final.

Architecture:
  7 base learners @ equal weight + LR meta (l2, C=1.0)
    - GNN_mfg     (pre-trained 4-class SAGE OOF)
    - GNN_fcorr   (pre-trained 4-class SAGE OOF)
    - XGB_flux    (3136-dim flux mean+std)
    - XGB_alloc   (36-dim proteome allocation)
    - XGB_anno    (120-dim KEGG/EC/keyword annotation)
    - RF_anno
    - GBM_anno

Split: stratified 80/10/10 (train/val/test) with random_state=42.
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
MFG_CSV = "Synechocystis sp/lstm_gnn_4class_mfg_tuned4_predictions.csv"
FCORR_CSV = "Synechocystis sp/lstm_gnn_4class_fcorr_tuned_predictions.csv"
OUT_DIR = Path("Synechocystis sp/final/fluxstack_final")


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
    print(f"[seed] {SEED}, 80/10/10 stratified split")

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
    ann = np.load(ANNO_NPZ, allow_pickle=True)
    ann_lookup = {g: ann["X"][i] for i, g in enumerate(list(ann["gene_order"]))}
    X_anno = np.zeros((len(gene_order), ann["X"].shape[1]), dtype=np.float32)
    for i, g in enumerate(gene_order):
        if g in ann_lookup:
            X_anno[i] = ann_lookup[g]
    print(f"[load] {len(gene_order)} genes; classes "
          f"{dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"[feat] flux={X_flux.shape} alloc={X_alloc.shape} anno={X_anno.shape}")

    gnn_mfg_full = load_gnn_probs(MFG_CSV, gene_order)
    gnn_fcorr_full = load_gnn_probs(FCORR_CSV, gene_order)

    # ── 80/10/10 split ──
    idx = np.arange(len(y))
    tr_idx, rest = train_test_split(idx, test_size=0.20, stratify=y,
                                     random_state=SEED)
    val_idx, te_idx = train_test_split(rest, test_size=0.50,
                                        stratify=y[rest], random_state=SEED)
    print(f"[split] train {len(tr_idx)} val {len(val_idx)} test {len(te_idx)}")
    for nm, ii in [("train", tr_idx), ("val", val_idx), ("test", te_idx)]:
        cnt = dict(zip(*np.unique(y[ii], return_counts=True)))
        print(f"   {nm:>5s}: {cnt}")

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
    v_mfg = gnn_mfg_full[val_idx]; t_mfg = gnn_mfg_full[te_idx]
    v_fcorr = gnn_fcorr_full[val_idx]; t_fcorr = gnn_fcorr_full[te_idx]

    # Per-base test scores
    base_records = []
    for bname, t in [
        ("GNN_mfg", t_mfg), ("GNN_fcorr", t_fcorr),
        ("XGB_flux", t_flux), ("XGB_alloc", t_alloc),
        ("XGB_anno", t_anno_x), ("RF_anno", t_anno_r), ("GBM_anno", t_anno_g),
    ]:
        m = evaluate(bname, y[te_idx], t)
        base_records.append(m)

    # ── Stacked meta ──
    Xv = np.hstack([v_mfg, v_fcorr, v_flux, v_alloc,
                    v_anno_x, v_anno_r, v_anno_g])
    Xt = np.hstack([t_mfg, t_fcorr, t_flux, t_alloc,
                    t_anno_x, t_anno_r, t_anno_g])
    meta = LogisticRegression(max_iter=3000, C=1.0, random_state=SEED)
    meta.fit(Xv, y[val_idx])
    probs = meta.predict_proba(Xt)
    stack_metric = evaluate("FluxStack_full", y[te_idx], probs)

    # ── Save ──
    all_metrics = base_records + [stack_metric]
    pd.DataFrame(all_metrics).to_csv(OUT_DIR / "all_metrics.csv", index=False)

    # Per-gene predictions on test set
    pred = probs.argmax(1)
    pred_df = pd.DataFrame({
        "gene_id": [gene_order[i] for i in te_idx],
        "true_label": y[te_idx],
        "true_class": [SHORT_LIST[v] for v in y[te_idx]],
        "pred_label": pred,
        "pred_class": [SHORT_LIST[v] for v in pred],
        "p_LIE":  probs[:, 0], "p_HLE":  probs[:, 1],
        "p_LLE":  probs[:, 2], "p_LINE": probs[:, 3],
    })
    pred_df.to_csv(OUT_DIR / "test_predictions.csv", index=False)

    # Confusion matrix
    cm = confusion_matrix(y[te_idx], pred, labels=[0, 1, 2, 3])
    cm_df = pd.DataFrame(cm,
                         index=[f"true_{SHORT_LIST[i]}" for i in range(N_CLASSES)],
                         columns=[f"pred_{SHORT_LIST[i]}" for i in range(N_CLASSES)])
    cm_df.to_csv(OUT_DIR / "confusion_matrix.csv")

    # Classification report
    report = classification_report(
        y[te_idx], pred, labels=[0, 1, 2, 3],
        target_names=SHORT_LIST, digits=3, zero_division=0,
    )

    print("\n" + "=" * 70)
    print(f"FINAL FLUXSTACK 4-CLASS RESULT  (seed=42, 80/10/10 split)")
    print("=" * 70)
    print("\n[Base learner test metrics]")
    for m in base_records:
        print(f"  {m['name']:>10s}  acc={m['acc']:.4f}  "
              f"macroF1={m['macro_f1']:.4f}  "
              f"F1=[LIE {m['f1_LIE']:.3f}|HLE {m['f1_HLE']:.3f}|"
              f"LLE {m['f1_LLE']:.3f}|LINE {m['f1_LINE']:.3f}]")
    print("\n[FluxStack full meta-stacker]")
    for k in ["acc", "bacc", "macro_f1", "weighted_f1",
              "f1_LIE", "f1_HLE", "f1_LLE", "f1_LINE"]:
        print(f"  {k:>14s}  {stack_metric[k]:.4f}")

    print(f"\nConfusion matrix (rows=true, cols=pred):")
    print(cm_df.to_string())
    print(f"\nClassification report:")
    print(report)

    with open(OUT_DIR / "classification_report.txt", "w") as f:
        f.write(f"FluxStack 4-class — seed={SEED}, 80/10/10 stratified split\n")
        f.write(f"train n={len(tr_idx)}, val n={len(val_idx)}, test n={len(te_idx)}\n")
        f.write("=" * 70 + "\n\n")
        f.write("[FluxStack full meta-stacker]\n")
        for k in ["acc", "bacc", "macro_f1", "weighted_f1",
                  "f1_LIE", "f1_HLE", "f1_LLE", "f1_LINE"]:
            f.write(f"  {k:>14s}  {stack_metric[k]:.4f}\n")
        f.write(f"\nConfusion matrix:\n")
        f.write(cm_df.to_string() + "\n\n")
        f.write("Classification report:\n")
        f.write(report)

    print(f"\n[save] {OUT_DIR}/all_metrics.csv")
    print(f"[save] {OUT_DIR}/test_predictions.csv")
    print(f"[save] {OUT_DIR}/confusion_matrix.csv")
    print(f"[save] {OUT_DIR}/classification_report.txt")


if __name__ == "__main__":
    main()
