"""Multi-seed ensemble FluxStack with XGBoost meta-stacker.

Key additions over fluxstack_4class_split.py:
  - Run multiple random seeds (different 80/10/10 splits) and average
    test-set probabilities → reduces variance from single-split noise.
  - XGBoost meta (vs LR) for non-linear fusion of base probabilities.
  - Stronger base XGBs (more trees, deeper).
  - Reuse pre-trained GNN predictions if available (skip retraining for
    every seed; GNN OOF is robust enough).

Goal: push 4-class test acc from 0.55 → 0.60+.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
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
from train_4class_gnn import (
    load_per_gene_flux as load_per_gene_flux_diel,
    load_model_for_graphs, align_flux_to_ecgem_rxns, build_gene_graph,
)
from fluxstack_4class_split import train_gnn_on_split, summarize

N_CLASSES = 4
SHORT_LIST = ["LIE", "HLE", "LLE", "LINE"]


def make_xgb_strong(seed=42):
    """Stronger XGB: more trees, deeper, less subsampling for stability."""
    return xgb.XGBClassifier(
        objective="multi:softprob", num_class=N_CLASSES,
        n_estimators=600, max_depth=8, learning_rate=0.04,
        subsample=0.9, colsample_bytree=0.7, reg_lambda=1.0,
        random_state=seed, eval_metric="mlogloss",
        n_jobs=4, tree_method="hist",
    )


def make_meta(meta_type="xgb", seed=42):
    if meta_type == "xgb":
        return xgb.XGBClassifier(
            objective="multi:softprob", num_class=N_CLASSES,
            n_estimators=200, max_depth=3, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=2.0,
            random_state=seed, eval_metric="mlogloss",
            n_jobs=4, tree_method="hist",
        )
    return LogisticRegression(max_iter=2000, C=1.0, random_state=seed)


def stratified_80_10_10(y, seed=42):
    n = len(y)
    idx = np.arange(n)
    tr, rest = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    val, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
    return tr, val, te


def run_one_seed(seed, X_flux, X_alloc, X_anno, y,
                 graphs_mfg, graphs_fcorr, in_dim, args):
    """Train all base learners + meta on one split. Return test metrics + predictions."""
    tr_idx, val_idx, te_idx = stratified_80_10_10(y, seed=seed)
    print(f"\n[seed {seed}] train {len(tr_idx)} val {len(val_idx)} test {len(te_idx)}",
          flush=True)

    # Base XGB models
    mf = make_xgb_strong(seed)
    mf.fit(X_flux[tr_idx], y[tr_idx])
    val_flux = mf.predict_proba(X_flux[val_idx])
    te_flux = mf.predict_proba(X_flux[te_idx])

    ma = make_xgb_strong(seed + 100)
    ma.fit(X_alloc[tr_idx], y[tr_idx])
    val_alloc = ma.predict_proba(X_alloc[val_idx])
    te_alloc = ma.predict_proba(X_alloc[te_idx])

    man = make_xgb_strong(seed + 200)
    man.fit(X_anno[tr_idx], y[tr_idx])
    val_anno = man.predict_proba(X_anno[val_idx])
    te_anno = man.predict_proba(X_anno[te_idx])

    # GNN base (heavy)
    val_mfg, te_mfg = train_gnn_on_split(
        graphs_mfg, y, tr_idx, val_idx, te_idx,
        in_dim=in_dim, epochs=args.epochs,
        n_ensemble=args.n_ensemble, seed=seed + 300,
        device=args.device,
    )
    val_fcorr, te_fcorr = train_gnn_on_split(
        graphs_fcorr, y, tr_idx, val_idx, te_idx,
        in_dim=in_dim, epochs=args.epochs,
        n_ensemble=args.n_ensemble, seed=seed + 400,
        device=args.device,
    )

    # Meta
    Xv = np.hstack([val_mfg, val_fcorr, val_flux, val_alloc, val_anno])
    Xt = np.hstack([te_mfg, te_fcorr, te_flux, te_alloc, te_anno])
    meta_xgb = make_meta("xgb", seed)
    meta_xgb.fit(Xv, y[val_idx])
    te_meta_xgb = meta_xgb.predict_proba(Xt)
    meta_lr = make_meta("lr", seed)
    meta_lr.fit(Xv, y[val_idx])
    te_meta_lr = meta_lr.predict_proba(Xt)

    # Also try flux+alloc+anno (no GNN)
    Xv_fa = np.hstack([val_flux, val_alloc, val_anno])
    Xt_fa = np.hstack([te_flux, te_alloc, te_anno])
    meta_xgb_fa = make_meta("xgb", seed)
    meta_xgb_fa.fit(Xv_fa, y[val_idx])
    te_meta_xgb_fa = meta_xgb_fa.predict_proba(Xt_fa)

    return {
        "te_idx": te_idx,
        "y_te": y[te_idx],
        "flux": te_flux, "alloc": te_alloc, "anno": te_anno,
        "mfg": te_mfg, "fcorr": te_fcorr,
        "meta_lr_all5": te_meta_lr,
        "meta_xgb_all5": te_meta_xgb,
        "meta_xgb_fa": te_meta_xgb_fa,
    }


def aggregate_and_eval(results, gene_order, y, label_name, key):
    """Average per-gene probabilities across seeds (for genes that appeared in
    test set in any seed) and report metrics."""
    n = len(gene_order)
    sum_probs = np.zeros((n, N_CLASSES), dtype=np.float64)
    count = np.zeros(n, dtype=np.int32)
    for r in results:
        for k, gi in enumerate(r["te_idx"]):
            sum_probs[gi] += r[key][k]
            count[gi] += 1
    mask = count > 0
    avg = sum_probs[mask] / count[mask, None]
    pred = avg.argmax(1)
    y_eval = y[mask]
    return summarize(label_name, y_eval, avg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/synechocystis_crispri_full")
    ap.add_argument("--prefix", default="syn_323_alloc")
    ap.add_argument("--model_json",
                    default="Synechocystis sp/ecGEM_irr_enz_constraint.json")
    ap.add_argument("--metadata_npz",
                    default="data/synechocystis_crispri_full/syn_323_alloc_metadata.npz")
    ap.add_argument("--label_csv",
                    default="Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv")
    ap.add_argument("--alloc_csv", default="_proteome_alloc_raw.csv")
    ap.add_argument("--annotation_npz",
                    default="data/synechocystis_crispri_full/syn_323_annotation.npz")
    ap.add_argument("--out_dir",
                    default="Synechocystis sp/final/fluxstack_4class_multiseed")
    ap.add_argument("--seeds", type=str, default="42,7,2024,99,1234")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--n_ensemble", type=int, default=3)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"[cfg] seeds = {seeds}, epochs={args.epochs}, n_ens={args.n_ensemble}")

    # Load everything once
    labels_df = pd.read_csv(args.label_csv)
    cls_map = {c: i for i, c in enumerate(CLASS_ORDER)}
    labels_df = labels_df[labels_df["dynamic_category"].isin(cls_map)].copy()
    labels_df["y"] = labels_df["dynamic_category"].map(cls_map)

    per_gene_diel = load_per_gene_flux_diel(args.data_dir, args.prefix)
    gene_order = sorted([g for g in labels_df["gene_id"] if g in per_gene_diel])
    y = np.array([int(labels_df.set_index("gene_id").loc[g, "y"])
                  for g in gene_order], dtype=np.int64)
    print(f"[load] {len(gene_order)} genes; class counts {dict(zip(*np.unique(y, return_counts=True)))}")

    X_flux = build_feature_matrix(per_gene_diel, gene_order)
    X_alloc = load_alloc_features(args.alloc_csv, gene_order)
    ann = np.load(args.annotation_npz, allow_pickle=True)
    ann_genes = list(ann["gene_order"])
    X_anno_full = ann["X"]
    ann_lookup = {g: X_anno_full[i] for i, g in enumerate(ann_genes)}
    n_ann = X_anno_full.shape[1]
    X_anno = np.zeros((len(gene_order), n_ann), dtype=np.float32)
    for i, g in enumerate(gene_order):
        if g in ann_lookup:
            X_anno[i] = ann_lookup[g]
    print(f"[feat] flux={X_flux.shape}  alloc={X_alloc.shape}  anno={X_anno.shape}")

    # Build graphs once
    print("[graph] building per-gene graphs (once)...")
    meta = np.load(args.metadata_npz, allow_pickle=True)
    sample_rxn_ids = list(meta["reaction_ids"])
    S, r, lb, ub, ecgem_rxn_ids = load_model_for_graphs(args.model_json)
    per_gene_aligned = align_flux_to_ecgem_rxns(per_gene_diel, sample_rxn_ids,
                                                ecgem_rxn_ids)

    def _build(edge_source):
        gg = []
        for i, g in enumerate(gene_order):
            data = build_gene_graph(g, per_gene_aligned[g], S, r, lb, ub,
                                    edge_source=edge_source, topk=50,
                                    node_features="extended")
            data.y = torch.tensor(int(y[i]), dtype=torch.long)
            data.gene_id = g
            gg.append(data)
        return gg

    graphs_mfg = _build("mfg")
    graphs_fcorr = _build("flux_corr")
    in_dim = graphs_mfg[0].x.shape[1]

    # Run all seeds
    all_results = []
    for seed in seeds:
        res = run_one_seed(seed, X_flux, X_alloc, X_anno, y,
                           graphs_mfg, graphs_fcorr, in_dim, args)
        all_results.append(res)

    # Per-seed quick metrics
    per_seed_metrics = []
    for i, r in enumerate(all_results):
        seed = seeds[i]
        for key in ["flux", "alloc", "anno", "mfg", "fcorr",
                    "meta_lr_all5", "meta_xgb_all5", "meta_xgb_fa"]:
            pred = r[key].argmax(1)
            acc = (pred == r["y_te"]).mean()
            mf1 = f1_score(r["y_te"], pred, average="macro",
                          labels=[0, 1, 2, 3], zero_division=0)
            per_seed_metrics.append({
                "seed": seed, "model": key, "acc": acc, "macro_f1": mf1,
            })
    df_seeds = pd.DataFrame(per_seed_metrics)
    print("\n=== Per-seed test metrics ===")
    pivot = df_seeds.pivot_table(index="model", columns="seed",
                                  values="acc", aggfunc="mean")
    print("acc:")
    print(pivot.to_string(float_format=lambda v: f"{v:.3f}"))
    pivot = df_seeds.pivot_table(index="model", columns="seed",
                                  values="macro_f1", aggfunc="mean")
    print("\nmacro_f1:")
    print(pivot.to_string(float_format=lambda v: f"{v:.3f}"))

    # Average metrics across seeds
    df_seeds.to_csv(Path(args.out_dir) / "per_seed_metrics.csv", index=False)
    print("\n=== Average across seeds (mean ± std) ===")
    for key in ["flux", "alloc", "anno", "mfg", "fcorr",
                "meta_lr_all5", "meta_xgb_all5", "meta_xgb_fa"]:
        sub = df_seeds[df_seeds["model"] == key]
        print(f"  {key:>15s}  acc={sub['acc'].mean():.4f}±{sub['acc'].std():.4f}  "
              f"mF1={sub['macro_f1'].mean():.4f}±{sub['macro_f1'].std():.4f}")

    # Cross-seed averaged predictions: aggregate per-gene
    print("\n=== Cross-seed averaged (per-gene probabilities averaged across seeds) ===")
    final_metrics = []
    for key in ["flux", "alloc", "anno", "mfg", "fcorr",
                "meta_lr_all5", "meta_xgb_all5", "meta_xgb_fa"]:
        m = aggregate_and_eval(all_results, gene_order, y, key, key)
        final_metrics.append(m)

    df_final = pd.DataFrame(final_metrics)
    df_final.to_csv(Path(args.out_dir) / "cross_seed_metrics.csv", index=False)
    print("\nCross-seed pooled metrics:")
    print(df_final.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
