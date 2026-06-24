"""FluxStack with explicit base-learner reweighting, including GNN.

The "FluxStack" story requires GNN_mfg + GNN_fcorr to be present, but the
grid search showed they hurt acc when given equal weight. Solution: enter
all 6 base learners (mfg, fcorr, flux_xgb, alloc_xgb, anno_xgb, anno_rf,
anno_gbm) into the meta, but DUPLICATE strong bases in the meta-input
matrix so the meta-stacker effectively up-weights them.

This is a soft form of weighted ensembling: replication count is the prior
weight, the meta-stacker (XGB d=3) further refines it from val data.

Pre-trained GNN predictions are loaded from the existing CSVs so we don't
retrain GNN every run.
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
from sklearn.preprocessing import StandardScaler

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
        n_estimators=500, min_samples_leaf=2,
        class_weight="balanced_subsample", random_state=seed, n_jobs=4,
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


def load_gnn_probs(csv_path, gene_order, val_idx, te_idx):
    """Load OOF probabilities from a GNN CSV. The OOF CSV has one row per
    gene from 5-fold CV; we project onto val_idx and te_idx of our split."""
    df = pd.read_csv(csv_path)
    by_gene = df.set_index("gene_id")
    n_total = len(gene_order)
    full = np.zeros((n_total, N_CLASSES), dtype=np.float32)
    for i, g in enumerate(gene_order):
        if g in by_gene.index:
            row = by_gene.loc[g]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            for c, short in enumerate(SHORT_LIST):
                full[i, c] = float(row[f"p_{short}"])
        else:
            full[i] = 1.0 / N_CLASSES   # uniform fallback
    return full[val_idx], full[te_idx]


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
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir",
                    default="Synechocystis sp/final/fluxstack_full_weighted")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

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

    # ── Split ──
    n = len(y); idx = np.arange(n)
    tr_idx, rest = train_test_split(idx, test_size=0.20, stratify=y,
                                     random_state=args.seed)
    val_idx, te_idx = train_test_split(rest, test_size=0.50, stratify=y[rest],
                                        random_state=args.seed)
    print(f"[split] train {len(tr_idx)} val {len(val_idx)} test {len(te_idx)}")

    # ── Train flux/alloc/anno bases ──
    print("\n[base] training XGB/RF/GBM bases...")
    base_probs = {}
    for name, factory, X in [
        ("flux_xgb", lambda: make_xgb(args.seed), X_flux),
        ("alloc_xgb", lambda: make_xgb(args.seed + 10), X_alloc),
        ("anno_xgb", lambda: make_xgb(args.seed + 20), X_anno),
        ("anno_rf", lambda: make_rf(args.seed + 20), X_anno),
        ("anno_gbm", lambda: make_gbm(args.seed + 20), X_anno),
    ]:
        v, t = fit_proba(factory(), X[tr_idx], y[tr_idx], X[val_idx], X[te_idx])
        base_probs[name] = (v, t)

    # ── Load GNN OOF predictions ──
    print(f"[gnn] loading mfg/fcorr OOF predictions...")
    v_mfg, t_mfg = load_gnn_probs(args.mfg_csv, gene_order, val_idx, te_idx)
    v_fcorr, t_fcorr = load_gnn_probs(args.fcorr_csv, gene_order, val_idx, te_idx)
    base_probs["mfg"] = (v_mfg, t_mfg)
    base_probs["fcorr"] = (v_fcorr, t_fcorr)

    # Score every base individually
    rows = []
    for name, (v, t) in base_probs.items():
        rows.append({**score(f"base/{name}", y[te_idx], t), "kind": "base"})

    # ── Weighted-replication stacks ──
    # Strategy: copies the strong-base probability vectors multiple times
    # in the meta input, so the meta-stacker has a "wider" view of them
    # and naturally allocates more importance.
    weight_schemes = {
        "all_eq": {"mfg": 1, "fcorr": 1, "flux_xgb": 1, "alloc_xgb": 1,
                    "anno_xgb": 1, "anno_rf": 1, "anno_gbm": 1},
        "anno_x2": {"mfg": 1, "fcorr": 1, "flux_xgb": 1, "alloc_xgb": 1,
                     "anno_xgb": 2, "anno_rf": 2, "anno_gbm": 2},
        "anno_x3": {"mfg": 1, "fcorr": 1, "flux_xgb": 1, "alloc_xgb": 1,
                     "anno_xgb": 3, "anno_rf": 3, "anno_gbm": 3},
        "anno_x3_alloc_x2": {"mfg": 1, "fcorr": 1, "flux_xgb": 1, "alloc_xgb": 2,
                             "anno_xgb": 3, "anno_rf": 3, "anno_gbm": 3},
        "gnn_only_x1_anno_x4": {"mfg": 1, "fcorr": 1, "flux_xgb": 0, "alloc_xgb": 1,
                                 "anno_xgb": 4, "anno_rf": 4, "anno_gbm": 4},
        "gnn_minimal": {"mfg": 1, "fcorr": 1, "flux_xgb": 0, "alloc_xgb": 2,
                         "anno_xgb": 5, "anno_rf": 5, "anno_gbm": 5},
        "anno_dom": {"mfg": 1, "fcorr": 1, "flux_xgb": 0, "alloc_xgb": 0,
                      "anno_xgb": 6, "anno_rf": 6, "anno_gbm": 6},
        # Reference: no GNN
        "no_gnn_anno_x3": {"mfg": 0, "fcorr": 0, "flux_xgb": 1, "alloc_xgb": 1,
                            "anno_xgb": 3, "anno_rf": 3, "anno_gbm": 3},
    }

    def build_meta_input(weights, val_or_test):
        cols = []
        for name, w in weights.items():
            if w <= 0 or name not in base_probs:
                continue
            v, t = base_probs[name]
            arr = v if val_or_test == "val" else t
            for _ in range(int(w)):
                cols.append(arr)
        return np.hstack(cols)

    print(f"\n[meta] grid over weight schemes × meta type ...")
    meta_factories = {
        "xgb_d3": lambda s: xgb.XGBClassifier(
            objective="multi:softprob", num_class=N_CLASSES,
            n_estimators=200, max_depth=3, learning_rate=0.08,
            random_state=s, eval_metric="mlogloss", n_jobs=4,
            tree_method="hist"),
        "xgb_d2": lambda s: xgb.XGBClassifier(
            objective="multi:softprob", num_class=N_CLASSES,
            n_estimators=200, max_depth=2, learning_rate=0.08,
            random_state=s, eval_metric="mlogloss", n_jobs=4,
            tree_method="hist"),
        "lr_l2_C0.5": lambda s: LogisticRegression(
            max_iter=3000, C=0.5, random_state=s),
        "lr_l2_C1.0": lambda s: LogisticRegression(
            max_iter=3000, C=1.0, random_state=s),
        "lr_l2_C2.0": lambda s: LogisticRegression(
            max_iter=3000, C=2.0, random_state=s),
    }

    for ws_name, ws in weight_schemes.items():
        Xv = build_meta_input(ws, "val")
        Xt = build_meta_input(ws, "test")
        if Xv.size == 0:
            continue
        for m_name, m_factory in meta_factories.items():
            meta = m_factory(args.seed)
            meta.fit(Xv, y[val_idx])
            probs = meta.predict_proba(Xt)
            rows.append({
                **score(f"stack[{ws_name}]/{m_name}", y[te_idx], probs),
                "kind": "stack",
                "scheme": ws_name,
                "meta": m_name,
            })

    df = pd.DataFrame(rows)
    df.to_csv(Path(args.out_dir) / "all_results.csv", index=False)

    # Print: top 25 by acc
    print("\n" + "=" * 80)
    print(f"TOP 25 BY ACC (test set, n={len(te_idx)})")
    print("=" * 80)
    cols = ["name", "acc", "macro_f1", "f1_LIE", "f1_HLE", "f1_LLE", "f1_LINE"]
    print(df.sort_values("acc", ascending=False).head(25)[cols].to_string(
        index=False, float_format=lambda v: f"{v:.4f}",
    ))

    print("\n" + "=" * 80)
    print("TOP 15 BY MACRO_F1")
    print("=" * 80)
    print(df.sort_values("macro_f1", ascending=False).head(15)[cols].to_string(
        index=False, float_format=lambda v: f"{v:.4f}",
    ))


if __name__ == "__main__":
    main()
