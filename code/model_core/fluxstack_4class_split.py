"""End-to-end 4-class FluxStack with 80/10/10 train/val/test split.

Trains all 4 base learners (XGB_flux, XGB_alloc, GNN_mfg, GNN_fcorr) on the
same stratified 80/10/10 split, then trains LR meta on val probabilities and
evaluates on test.

This is a single-split evaluation — not 5-fold CV. Test set is ~32 genes
(~5 HLE), so per-class F1 has high variance per seed. Compare across multiple
seeds (--seed sweep) if needed for paper-quality intervals.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score,
)
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from synechocystis_stacking_4class import (
    CLASS_ORDER, build_feature_matrix, load_alloc_features,
)
from train_4class_gnn import (
    load_per_gene_flux as load_per_gene_flux_diel,
    load_model_for_graphs, align_flux_to_ecgem_rxns, build_gene_graph,
    SAGE4Class, FocalLoss,
)

N_CLASSES = 4
SHORT_LIST = ["LIE", "HLE", "LLE", "LINE"]


def stratified_80_10_10(y: np.ndarray, seed: int = 42):
    """Stratified 80/10/10 split returning (tr_idx, val_idx, te_idx)."""
    n = len(y)
    idx = np.arange(n)
    # 80/20 first
    tr_idx, rest_idx = train_test_split(idx, test_size=0.20, stratify=y,
                                        random_state=seed)
    # 10/10 from rest
    val_idx, te_idx = train_test_split(rest_idx, test_size=0.50,
                                       stratify=y[rest_idx],
                                       random_state=seed)
    return tr_idx, val_idx, te_idx


def make_xgb(seed=42):
    return xgb.XGBClassifier(
        objective="multi:softprob", num_class=N_CLASSES,
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.6, reg_lambda=1.0,
        random_state=seed, eval_metric="mlogloss",
        n_jobs=4, tree_method="hist",
    )


def summarize(name, y_true, probs):
    pred = probs.argmax(1)
    acc = accuracy_score(y_true, pred)
    bacc = balanced_accuracy_score(y_true, pred)
    mf1 = f1_score(y_true, pred, average="macro",
                   labels=[0, 1, 2, 3], zero_division=0)
    per = f1_score(y_true, pred, average=None,
                   labels=[0, 1, 2, 3], zero_division=0)
    print(f"\n[{name}] acc={acc:.4f}  bacc={bacc:.4f}  macroF1={mf1:.4f}")
    print(f"    F1: LIE={per[0]:.3f} HLE={per[1]:.3f} LLE={per[2]:.3f} LINE={per[3]:.3f}")
    return {
        "name": name, "acc": acc, "bacc": bacc, "macro_f1": mf1,
        "f1_LIE": per[0], "f1_HLE": per[1], "f1_LLE": per[2], "f1_LINE": per[3],
    }


def train_gnn_on_split(
    graphs, y, tr_idx, val_idx, te_idx, *,
    in_dim, hidden=128, n_layers=3, dropout=0.4,
    epochs=80, batch_size=8, lr=1e-3, weight_decay=1e-4,
    focal_gamma=2.0, cw_scheme="sqrt",
    cw_minority_boost=2.0, cw_second_boost=1.5,
    n_ensemble=3, monitor="macro_f1",
    device="cuda", seed=42,
):
    """Train ensemble of GNN models on tr_idx, early-stop on val_idx,
    return (val_probs, test_probs)."""
    device = torch.device(device)
    tr_loader = DataLoader([graphs[i] for i in tr_idx],
                            batch_size=batch_size, shuffle=True)
    val_loader = DataLoader([graphs[i] for i in val_idx],
                            batch_size=batch_size, shuffle=False)
    te_loader = DataLoader([graphs[i] for i in te_idx],
                           batch_size=batch_size, shuffle=False)

    cls_counts = np.bincount(y[tr_idx], minlength=N_CLASSES).clip(min=1)
    if cw_scheme == "inverse":
        cw = len(tr_idx) / (N_CLASSES * cls_counts)
    elif cw_scheme == "sqrt":
        cw = (len(tr_idx) / (N_CLASSES * cls_counts)) ** 0.5
    else:
        cw = np.ones(N_CLASSES)
    sorted_idx = np.argsort(cls_counts)
    cw[sorted_idx[0]] *= cw_minority_boost
    cw[sorted_idx[1]] *= cw_second_boost
    class_weight = torch.tensor(cw, dtype=torch.float32, device=device)
    print(f"  cw={cw.round(3).tolist()}")

    val_probs_ens = []
    te_probs_ens = []
    for ens_i in range(n_ensemble):
        torch.manual_seed(seed + ens_i)
        model = SAGE4Class(in_dim, hidden=hidden, n_layers=n_layers,
                           dropout=dropout, n_classes=N_CLASSES,
                           use_meanmax_pool=True, head_layers=2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr,
                                weight_decay=weight_decay)
        crit = FocalLoss(gamma=focal_gamma, alpha=class_weight)
        best_metric, best_state = -1.0, None

        for ep in range(epochs):
            model.train()
            for batch in tr_loader:
                batch = batch.to(device)
                opt.zero_grad()
                logits = model(batch.x, batch.edge_index,
                               batch.edge_weight, batch.batch)
                loss = crit(logits, batch.y)
                loss.backward()
                opt.step()

            # Validate
            model.eval()
            with torch.no_grad():
                p_list, t_list = [], []
                for batch in val_loader:
                    batch = batch.to(device)
                    logits = model(batch.x, batch.edge_index,
                                   batch.edge_weight, batch.batch)
                    p_list.append(logits.argmax(1).cpu().numpy())
                    t_list.append(batch.y.cpu().numpy())
                p = np.concatenate(p_list); t = np.concatenate(t_list)
                if monitor == "acc":
                    metric = (p == t).mean()
                else:
                    metric = f1_score(t, p, average="macro",
                                      labels=[0, 1, 2, 3], zero_division=0)
            if metric > best_metric:
                best_metric = float(metric)
                best_state = {k: v.cpu().clone()
                              for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        # Collect probs on val and test
        def _predict(loader, n):
            probs = np.zeros((n, N_CLASSES), dtype=np.float32)
            cursor = 0
            with torch.no_grad():
                for batch in loader:
                    batch = batch.to(device)
                    logits = model(batch.x, batch.edge_index,
                                   batch.edge_weight, batch.batch)
                    p = F.softmax(logits, dim=1).cpu().numpy()
                    probs[cursor:cursor + p.shape[0]] = p
                    cursor += p.shape[0]
            return probs
        val_probs_ens.append(_predict(val_loader, len(val_idx)))
        te_probs_ens.append(_predict(te_loader, len(te_idx)))
        print(f"  ensemble {ens_i+1}/{n_ensemble}: best_{monitor}={best_metric:.4f}",
              flush=True)

    val_probs = np.mean(np.stack(val_probs_ens, axis=0), axis=0)
    te_probs = np.mean(np.stack(te_probs_ens, axis=0), axis=0)
    return val_probs, te_probs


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
                    default="data/synechocystis_crispri_full/syn_323_annotation.npz",
                    help="Per-gene KEGG/EC/keyword annotation features.")
    ap.add_argument("--out_dir",
                    default="Synechocystis sp/final/fluxstack_4class_split")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--n_ensemble", type=int, default=3)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ── Load labels and flux ──
    labels_df = pd.read_csv(args.label_csv)
    cls_map = {c: i for i, c in enumerate(CLASS_ORDER)}
    labels_df = labels_df[labels_df["dynamic_category"].isin(cls_map)].copy()
    labels_df["y"] = labels_df["dynamic_category"].map(cls_map)

    per_gene_diel = load_per_gene_flux_diel(args.data_dir, args.prefix)
    print(f"[load] {len(per_gene_diel)} genes with alloc-overlay flux samples")

    gene_order = sorted([g for g in labels_df["gene_id"] if g in per_gene_diel])
    y = np.array([int(labels_df.set_index("gene_id").loc[g, "y"])
                  for g in gene_order], dtype=np.int64)
    print(f"[load] {len(gene_order)} genes in scope")
    print(f"[label] counts: {dict(zip(*np.unique(y, return_counts=True)))}")

    # ── Split ──
    tr_idx, val_idx, te_idx = stratified_80_10_10(y, seed=args.seed)
    print(f"[split] train {len(tr_idx)}  val {len(val_idx)}  test {len(te_idx)}")
    for name, idx in [("train", tr_idx), ("val", val_idx), ("test", te_idx)]:
        cnt = dict(zip(*np.unique(y[idx], return_counts=True)))
        print(f"   {name:>5}: {cnt}")

    # ── Flux features ──
    X_flux = build_feature_matrix(per_gene_diel, gene_order)
    print(f"[feat] flux: {X_flux.shape}")

    # ── Alloc features ──
    X_alloc = load_alloc_features(args.alloc_csv, gene_order)
    print(f"[feat] alloc: {X_alloc.shape}")

    # ── Annotation features (KEGG / EC / keyword) ──
    if Path(args.annotation_npz).exists():
        ann = np.load(args.annotation_npz, allow_pickle=True)
        ann_genes = list(ann["gene_order"])
        ann_X = ann["X"]
        ann_lookup = {g: ann_X[i] for i, g in enumerate(ann_genes)}
        n_ann_feat = ann_X.shape[1]
        X_anno = np.zeros((len(gene_order), n_ann_feat), dtype=np.float32)
        for i, g in enumerate(gene_order):
            if g in ann_lookup:
                X_anno[i] = ann_lookup[g]
        print(f"[feat] annotation: {X_anno.shape}  "
              f"(matched {sum(1 for g in gene_order if g in ann_lookup)}/{len(gene_order)})")
    else:
        X_anno = None
        print(f"[feat] annotation file {args.annotation_npz} not found, skipping")

    # ── Graphs ──
    print(f"[graph] loading ecGEM + building per-gene graphs...")
    meta = np.load(args.metadata_npz, allow_pickle=True)
    sample_rxn_ids = list(meta["reaction_ids"])
    S, r, lb, ub, ecgem_rxn_ids = load_model_for_graphs(args.model_json)
    per_gene_aligned = align_flux_to_ecgem_rxns(per_gene_diel, sample_rxn_ids,
                                                ecgem_rxn_ids)

    def _build_graphs(edge_source):
        gg = []
        for i, g in enumerate(gene_order):
            data = build_gene_graph(g, per_gene_aligned[g], S, r, lb, ub,
                                    edge_source=edge_source, topk=50,
                                    node_features="extended")
            data.y = torch.tensor(int(y[i]), dtype=torch.long)
            data.gene_id = g
            gg.append(data)
        return gg

    graphs_mfg = _build_graphs("mfg")
    graphs_fcorr = _build_graphs("flux_corr")
    in_dim = graphs_mfg[0].x.shape[1]
    print(f"[graph] in_dim={in_dim}; mfg+fcorr built")

    # ── Train base learners ──
    print(f"\n[XGB_flux] training...")
    mf = make_xgb(args.seed)
    mf.fit(X_flux[tr_idx], y[tr_idx])
    val_flux = mf.predict_proba(X_flux[val_idx])
    te_flux = mf.predict_proba(X_flux[te_idx])
    summarize("XGB_flux (val)", y[val_idx], val_flux)
    test_flux_metrics = summarize("XGB_flux (test)", y[te_idx], te_flux)

    print(f"\n[XGB_alloc] training...")
    ma = make_xgb(args.seed + 100)
    ma.fit(X_alloc[tr_idx], y[tr_idx])
    val_alloc = ma.predict_proba(X_alloc[val_idx])
    te_alloc = ma.predict_proba(X_alloc[te_idx])
    summarize("XGB_alloc (val)", y[val_idx], val_alloc)
    test_alloc_metrics = summarize("XGB_alloc (test)", y[te_idx], te_alloc)

    if X_anno is not None:
        print(f"\n[XGB_anno] training on KEGG/EC/keyword features...")
        man = make_xgb(args.seed + 200)
        man.fit(X_anno[tr_idx], y[tr_idx])
        val_anno = man.predict_proba(X_anno[val_idx])
        te_anno = man.predict_proba(X_anno[te_idx])
        summarize("XGB_anno (val)", y[val_idx], val_anno)
        test_anno_metrics = summarize("XGB_anno (test)", y[te_idx], te_anno)
    else:
        val_anno = te_anno = None
        test_anno_metrics = None

    print(f"\n[GNN_mfg] training (ensemble={args.n_ensemble}, epochs={args.epochs})...")
    val_mfg, te_mfg = train_gnn_on_split(
        graphs_mfg, y, tr_idx, val_idx, te_idx,
        in_dim=in_dim, epochs=args.epochs, n_ensemble=args.n_ensemble,
        seed=args.seed, device=args.device,
    )
    summarize("GNN_mfg (val)", y[val_idx], val_mfg)
    test_mfg_metrics = summarize("GNN_mfg (test)", y[te_idx], te_mfg)

    print(f"\n[GNN_fcorr] training (ensemble={args.n_ensemble}, epochs={args.epochs})...")
    val_fcorr, te_fcorr = train_gnn_on_split(
        graphs_fcorr, y, tr_idx, val_idx, te_idx,
        in_dim=in_dim, epochs=args.epochs, n_ensemble=args.n_ensemble,
        seed=args.seed + 200, device=args.device,
    )
    summarize("GNN_fcorr (val)", y[val_idx], val_fcorr)
    test_fcorr_metrics = summarize("GNN_fcorr (test)", y[te_idx], te_fcorr)

    # ── Meta stacking ──
    print(f"\n[meta] training LR meta on val (n={len(val_idx)}) → eval on test (n={len(te_idx)})")
    base_combos = {
        "mfg+fcorr": (val_mfg, val_fcorr),
        "mfg+fcorr+flux": (val_mfg, val_fcorr, val_flux),
        "mfg+fcorr+flux+alloc": (val_mfg, val_fcorr, val_flux, val_alloc),
        "flux+alloc": (val_flux, val_alloc),
    }
    test_combos = {
        "mfg+fcorr": (te_mfg, te_fcorr),
        "mfg+fcorr+flux": (te_mfg, te_fcorr, te_flux),
        "mfg+fcorr+flux+alloc": (te_mfg, te_fcorr, te_flux, te_alloc),
        "flux+alloc": (te_flux, te_alloc),
    }
    if X_anno is not None:
        base_combos["flux+alloc+anno"] = (val_flux, val_alloc, val_anno)
        test_combos["flux+alloc+anno"] = (te_flux, te_alloc, te_anno)
        base_combos["all5"] = (val_mfg, val_fcorr, val_flux, val_alloc, val_anno)
        test_combos["all5"] = (te_mfg, te_fcorr, te_flux, te_alloc, te_anno)
        base_combos["anno_only"] = (val_anno,)
        test_combos["anno_only"] = (te_anno,)

    all_metrics = [test_flux_metrics, test_alloc_metrics,
                   test_mfg_metrics, test_fcorr_metrics]
    if test_anno_metrics is not None:
        all_metrics.append(test_anno_metrics)
    for name, val_bases in base_combos.items():
        Xv = np.hstack(val_bases)
        Xt = np.hstack(test_combos[name])
        meta = LogisticRegression(max_iter=2000, C=1.0, random_state=args.seed)
        meta.fit(Xv, y[val_idx])
        probs = meta.predict_proba(Xt)
        m = summarize(f"stack[{name}] (test)", y[te_idx], probs)
        all_metrics.append(m)

    # ── Save ──
    df = pd.DataFrame(all_metrics)
    df.to_csv(Path(args.out_dir) / "test_metrics.csv", index=False)
    print("\n" + "=" * 70)
    print("FINAL TEST-SET METRICS (80/10/10 stratified split)")
    print("=" * 70)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n[save] {args.out_dir}/test_metrics.csv")


if __name__ == "__main__":
    main()
