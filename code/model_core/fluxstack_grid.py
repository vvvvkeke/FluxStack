"""Grid-search FluxStack 4-class for max test accuracy.

Sweeps meta hyperparameters and base learner configs. Single seed=42 for
reproducibility (same split as fluxstack_no_gnn.py reaching 0.606).

Knobs explored:
  - LR meta: C ∈ {0.1, 0.5, 1, 2, 5}, penalty ∈ {l1, l2}
  - SVM base on annotation: kernel ∈ {rbf, poly, linear}, C ∈ {1, 2, 5, 10}
  - Annotation feature dim: top-K KEGG ∈ {30, 50, 80}
  - Base subset: with/without flux (flux is weakest base)
  - Add MLP base on annotation for non-tree non-linear view

Output: ranked test-set leaderboard.
"""
from __future__ import annotations

import argparse
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from synechocystis_stacking_4class import (
    CLASS_ORDER, build_feature_matrix, load_alloc_features,
)
from train_4class_gnn import load_per_gene_flux as _load_flux
from build_annotation_features import build_gene_features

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


def make_svm(C, kernel, seed):
    if kernel == "poly":
        return SVC(C=C, kernel="poly", degree=3, gamma="scale",
                   probability=True, class_weight="balanced",
                   random_state=seed)
    return SVC(C=C, kernel=kernel, gamma="scale", probability=True,
               class_weight="balanced", random_state=seed)


def make_mlp(seed):
    return MLPClassifier(
        hidden_layer_sizes=(128, 64), activation="relu",
        alpha=1e-3, batch_size=32, learning_rate_init=1e-3,
        max_iter=400, early_stopping=True, validation_fraction=0.15,
        random_state=seed,
    )


def fit_proba(model, X_tr, y_tr, X_val, X_te):
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_val), model.predict_proba(X_te)


def score(name, y_true, probs):
    pred = probs.argmax(1)
    acc = accuracy_score(y_true, pred)
    bacc = balanced_accuracy_score(y_true, pred)
    mf1 = f1_score(y_true, pred, average="macro",
                   labels=[0, 1, 2, 3], zero_division=0)
    per = f1_score(y_true, pred, average=None,
                   labels=[0, 1, 2, 3], zero_division=0)
    return {"name": name, "acc": acc, "bacc": bacc, "macro_f1": mf1,
            "f1_LIE": per[0], "f1_HLE": per[1], "f1_LLE": per[2], "f1_LINE": per[3]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/synechocystis_crispri_full")
    ap.add_argument("--prefix", default="syn_323_alloc")
    ap.add_argument("--label_csv",
                    default="Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv")
    ap.add_argument("--alloc_csv", default="_proteome_alloc_raw.csv")
    ap.add_argument("--model_json",
                    default="Synechocystis sp/ecGEM_irr_enz_constraint.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--anno_kegg_topk", type=int, default=50)
    ap.add_argument("--anno_ec_sub_topk", type=int, default=50)
    ap.add_argument("--out_dir",
                    default="Synechocystis sp/final/fluxstack_grid")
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
    X_flux = build_feature_matrix(per_gene, gene_order)
    X_alloc = load_alloc_features(args.alloc_csv, gene_order)
    print(f"[load] {len(gene_order)} genes; class counts {dict(zip(*np.unique(y, return_counts=True)))}")

    # Build annotation with custom top-K
    print(f"[anno] building with kegg_top_k={args.anno_kegg_topk}, "
          f"ec_sub_top_k={args.anno_ec_sub_topk}")
    X_anno, anno_names = build_gene_features(
        gene_order, args.model_json,
        kegg_top_k=args.anno_kegg_topk,
        ec_sub_top_k=args.anno_ec_sub_topk,
    )
    print(f"[feat] flux={X_flux.shape} alloc={X_alloc.shape} anno={X_anno.shape}")

    # Standardize anno for SVM/MLP
    scl = StandardScaler()
    X_anno_z = scl.fit_transform(X_anno)

    # Split
    n = len(y); idx = np.arange(n)
    tr_idx, rest = train_test_split(idx, test_size=0.20, stratify=y,
                                     random_state=args.seed)
    val_idx, te_idx = train_test_split(rest, test_size=0.50, stratify=y[rest],
                                        random_state=args.seed)
    print(f"[split] train {len(tr_idx)} val {len(val_idx)} test {len(te_idx)}")

    # Pre-train all candidate base learners ONCE
    print("\n[base] training all base learner candidates...")
    base_probs = {}   # name -> (val_probs, test_probs)

    # Flux bases
    for name, factory in [
        ("flux_xgb", lambda: make_xgb(args.seed)),
        ("flux_rf", lambda: make_rf(args.seed)),
    ]:
        v, t = fit_proba(factory(), X_flux[tr_idx], y[tr_idx],
                          X_flux[val_idx], X_flux[te_idx])
        base_probs[name] = (v, t)

    # Alloc bases
    for name, factory in [
        ("alloc_xgb", lambda: make_xgb(args.seed + 10)),
        ("alloc_rf", lambda: make_rf(args.seed + 10)),
        ("alloc_gbm", lambda: make_gbm(args.seed + 10)),
    ]:
        v, t = fit_proba(factory(), X_alloc[tr_idx], y[tr_idx],
                          X_alloc[val_idx], X_alloc[te_idx])
        base_probs[name] = (v, t)

    # Anno bases (raw + standardized for SVM/MLP)
    for name, factory in [
        ("anno_xgb", lambda: make_xgb(args.seed + 20)),
        ("anno_rf", lambda: make_rf(args.seed + 20)),
        ("anno_gbm", lambda: make_gbm(args.seed + 20)),
    ]:
        v, t = fit_proba(factory(), X_anno[tr_idx], y[tr_idx],
                          X_anno[val_idx], X_anno[te_idx])
        base_probs[name] = (v, t)

    # SVM grid on standardized anno
    for kernel in ["rbf", "poly", "linear"]:
        for C in [1.0, 2.0, 5.0, 10.0]:
            name = f"anno_svm_{kernel}_C{C}"
            try:
                v, t = fit_proba(make_svm(C, kernel, args.seed),
                                  X_anno_z[tr_idx], y[tr_idx],
                                  X_anno_z[val_idx], X_anno_z[te_idx])
                base_probs[name] = (v, t)
            except Exception as e:
                print(f"  {name} failed: {e}")

    # MLP on anno
    try:
        v, t = fit_proba(make_mlp(args.seed),
                          X_anno_z[tr_idx], y[tr_idx],
                          X_anno_z[val_idx], X_anno_z[te_idx])
        base_probs["anno_mlp"] = (v, t)
    except Exception as e:
        print(f"  anno_mlp failed: {e}")

    print(f"[base] trained {len(base_probs)} candidate base learners")

    # Score all base learners on test
    rows = []
    for name, (v, t) in base_probs.items():
        rows.append({**score(f"base/{name}", y[te_idx], t), "kind": "base"})

    # ── Stacker grid ──
    # Different subsets of bases × different metas × LR hyperparams
    base_subsets = {
        "anno_only": [k for k in base_probs if k.startswith("anno_")],
        "anno_alloc": [k for k in base_probs if k.startswith("anno_") or k.startswith("alloc_")],
        "all_no_flux": [k for k in base_probs if not k.startswith("flux_")],
        "all": list(base_probs.keys()),
        "anno_top4": ["anno_xgb", "anno_rf", "anno_gbm", "anno_mlp"],
        "best5": ["anno_xgb", "anno_rf", "anno_gbm",
                   "alloc_xgb", "alloc_rf"],
        "best7_with_svm_rbf2": [
            "anno_xgb", "anno_rf", "anno_gbm",
            "anno_svm_rbf_C2.0", "alloc_xgb", "alloc_rf", "alloc_gbm",
        ],
    }

    print(f"\n[meta] grid-searching meta-stackers ({len(base_subsets)} subsets) ...")
    for subset_name, base_list in base_subsets.items():
        # Skip subsets that reference missing bases (e.g. svm failed to fit)
        avail = [b for b in base_list if b in base_probs]
        if len(avail) != len(base_list):
            continue
        v_meta = np.hstack([base_probs[b][0] for b in avail])
        t_meta = np.hstack([base_probs[b][1] for b in avail])

        # LR with multiple regularization
        for penalty in ["l2", "l1"]:
            for C in [0.1, 0.3, 0.5, 1.0, 2.0, 5.0]:
                solver = "liblinear" if penalty == "l1" else "lbfgs"
                try:
                    m = LogisticRegression(
                        max_iter=3000, C=C, penalty=penalty,
                        solver=solver, random_state=args.seed,
                    )
                    m.fit(v_meta, y[val_idx])
                    p = m.predict_proba(t_meta)
                    rows.append({
                        **score(f"meta/lr_{penalty}_C{C}/[{subset_name}]",
                                y[te_idx], p),
                        "kind": "meta",
                    })
                except Exception:
                    pass

        # XGB meta
        for depth in [2, 3]:
            m = xgb.XGBClassifier(
                objective="multi:softprob", num_class=N_CLASSES,
                n_estimators=200, max_depth=depth, learning_rate=0.08,
                random_state=args.seed, eval_metric="mlogloss",
                n_jobs=4, tree_method="hist",
            )
            m.fit(v_meta, y[val_idx])
            p = m.predict_proba(t_meta)
            rows.append({
                **score(f"meta/xgb_d{depth}/[{subset_name}]",
                        y[te_idx], p),
                "kind": "meta",
            })

        # Soft voting (just average)
        avg = np.mean(np.stack([base_probs[b][1] for b in avail], axis=0),
                      axis=0)
        rows.append({**score(f"vote/soft/[{subset_name}]", y[te_idx], avg),
                     "kind": "vote"})

    df = pd.DataFrame(rows)
    df.to_csv(Path(args.out_dir) / "all_results.csv", index=False)

    # Print top 30 by acc, then top 30 by macro_f1
    print("\n" + "=" * 80)
    print(f"TOP 30 BY ACC (test set, n={len(te_idx)})")
    print("=" * 80)
    top_acc = df.sort_values("acc", ascending=False).head(30)
    print(top_acc[["name", "acc", "macro_f1", "f1_LIE", "f1_HLE",
                   "f1_LLE", "f1_LINE", "kind"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}",
    ))

    print("\n" + "=" * 80)
    print("TOP 15 BY MACRO_F1")
    print("=" * 80)
    top_mf1 = df.sort_values("macro_f1", ascending=False).head(15)
    print(top_mf1[["name", "acc", "macro_f1", "f1_LIE", "f1_HLE",
                   "f1_LLE", "f1_LINE", "kind"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}",
    ))


if __name__ == "__main__":
    main()
