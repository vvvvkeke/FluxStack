"""4-class GNN trainer for CRISPRi essentiality prediction.

Per-gene GraphSAGE on either MFG (mass flow graph) or fcorr (flux correlation
graph) built from the new alloc-overlay flux samples (10 lights × 10 / light).
Outputs 4-class probabilities in the same CSV schema as the binary
`lstm_gnn_matched5_*_predictions.csv` so downstream stacking works.

Usage
-----
    python train_4class_gnn.py --edge_weight_source mfg \
        --data_dir data/synechocystis_crispri_full \
        --prefix syn_323_alloc \
        --out_csv "Synechocystis sp/lstm_gnn_4class_mfg_predictions.csv"

    python train_4class_gnn.py --edge_weight_source flux_corr ...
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
from sklearn.model_selection import StratifiedKFold
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv, global_mean_pool

import scipy.sparse as sp
import cobra
cobra.Configuration().solver = "glpk"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from mfg_sparse import build_mfg_edge_index
from synechocystis_lstm_gnn import (
    build_flux_corr_edge_index, build_node_features,
)

CLASS_ORDER = [
    "Light-independent essential (LIE)",
    "Low-light essential (LLE)",
    "High-light essential (HLE)",
    "Light-independent non-essential (LINE)",
]
SHORT = ["LIE", "LLE", "HLE", "LINE"]
LEGACY_TO_SHORT = {
    "Constitutively essential": "LIE",
    "Low-light essential": "LLE",
    "High-light essential": "HLE",
    "Condition-neutral": "LINE",
}
SHORT_TO_ID = {c: i for i, c in enumerate(SHORT)}
N_CLASSES = 4


# ============================================================
# Data loading
# ============================================================

def load_per_gene_flux(data_dir: str, prefix: str) -> dict:
    """Load per-gene flux array. Returns {gene_id: (n_samples, n_rxns)}."""
    per_gene = {}
    pattern_dirs = [
        Path(data_dir) / f"{prefix}_LIE_checkpoint",
        Path(data_dir) / f"{prefix}_HLE_checkpoint",
        Path(data_dir) / f"{prefix}_LLE_checkpoint",
        Path(data_dir) / f"{prefix}_LINE_checkpoint",
    ]
    for d in pattern_dirs:
        if not d.exists():
            continue
        for npz_file in d.glob("*.npz"):
            d_data = np.load(npz_file)
            gene_id = str(d_data["z"][0])
            per_gene[gene_id] = d_data["x"].astype(np.float32)
    return per_gene


def load_model_for_graphs(model_json: str):
    """Load ecGEM and extract S, reversibility, lower/upper bounds for graph builder."""
    model = cobra.io.load_json_model(model_json)
    rxn_ids = [r.id for r in model.reactions]
    n = len(rxn_ids)
    m = len(model.metabolites)
    met_idx = {met.id: i for i, met in enumerate(model.metabolites)}
    rows, cols, data = [], [], []
    for j, rxn in enumerate(model.reactions):
        for met, coef in rxn.metabolites.items():
            rows.append(met_idx[met.id])
            cols.append(j)
            data.append(coef)
    S = sp.csr_matrix((data, (rows, cols)), shape=(m, n), dtype=np.float64)
    r = np.array([1 if rxn.reversibility else 0 for rxn in model.reactions], dtype=np.int64)
    lb = np.array([rxn.lower_bound for rxn in model.reactions], dtype=np.float64)
    ub = np.array([rxn.upper_bound for rxn in model.reactions], dtype=np.float64)
    return S, r, lb, ub, rxn_ids


def align_flux_to_ecgem_rxns(per_gene_flux: dict, sample_rxn_ids: list,
                             ecgem_rxn_ids: list) -> dict:
    """The alloc sampling uses diel reaction IDs (with _Day/_Night suffixes).
    For graph construction we need to project to single-phase ecGEM IDs by
    averaging Day and Night fluxes for each base reaction.
    Returns {gene_id: (n_samples, n_ecgem_rxns)}.
    """
    # Map sample_rxn_id → ecGEM base id
    base_to_sample_cols = {bid: [] for bid in ecgem_rxn_ids}
    for j, rid in enumerate(sample_rxn_ids):
        if rid.endswith("_Day"):
            base = rid[:-4]
        elif rid.endswith("_Night"):
            base = rid[:-6]
        else:
            base = rid
        if base in base_to_sample_cols:
            base_to_sample_cols[base].append(j)

    out = {}
    for gid, x in per_gene_flux.items():
        # For each ecGEM rxn, average across (Day, Night) copies
        n_samples = x.shape[0]
        x_new = np.zeros((n_samples, len(ecgem_rxn_ids)), dtype=np.float32)
        for k, bid in enumerate(ecgem_rxn_ids):
            cols = base_to_sample_cols[bid]
            if cols:
                x_new[:, k] = x[:, cols].mean(axis=1)
        out[gid] = x_new
    return out


# ============================================================
# GNN
# ============================================================

class SAGE4Class(nn.Module):
    """SAGE GNN with optional global mean+max pooling and a deeper head."""

    def __init__(self, in_dim: int, hidden: int = 64, n_layers: int = 2,
                 dropout: float = 0.3, n_classes: int = 4,
                 use_meanmax_pool: bool = True, head_layers: int = 2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        d_in = in_dim
        for _ in range(n_layers):
            self.convs.append(SAGEConv(d_in, hidden))
            self.norms.append(nn.LayerNorm(hidden))
            d_in = hidden
        self.dropout = dropout
        self.use_meanmax_pool = use_meanmax_pool
        head_in = hidden * 2 if use_meanmax_pool else hidden
        layers = []
        for _ in range(max(head_layers - 1, 0)):
            layers += [nn.Linear(head_in, hidden), nn.ReLU(), nn.Dropout(dropout)]
            head_in = hidden
        layers.append(nn.Linear(head_in, n_classes))
        self.head = nn.Sequential(*layers)

    def forward(self, x, edge_index, edge_weight, batch):
        h = x
        for conv, norm in zip(self.convs, self.norms):
            h = conv(h, edge_index)
            h = norm(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        if self.use_meanmax_pool:
            from torch_geometric.nn import global_max_pool
            pooled = torch.cat([global_mean_pool(h, batch),
                                global_max_pool(h, batch)], dim=1)
        else:
            pooled = global_mean_pool(h, batch)
        return self.head(pooled)


class FocalLoss(nn.Module):
    """Multi-class focal loss with optional class weights.

      L = -alpha_y * (1 - p_y)^gamma * log(p_y)

    gamma=0 + alpha=class_weight  ≡  weighted CE.
    """
    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None):
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer("alpha", alpha if alpha is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        log_p = F.log_softmax(logits, dim=-1)
        log_pt = log_p.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        focal = (1.0 - pt).pow(self.gamma) * (-log_pt)
        if self.alpha is not None:
            focal = self.alpha[target] * focal
        return focal.mean()


# ============================================================
# Graph cache
# ============================================================

def build_gene_graph(gene_id: str, seq: np.ndarray, S, r, lb, ub,
                     edge_source: str = "mfg", topk: int = 50,
                     node_features: str = "extended") -> Data:
    v_mean = np.abs(seq).mean(axis=0).astype(np.float64)
    v_std = seq.std(axis=0).astype(np.float64)
    if edge_source == "mfg":
        g = build_mfg_edge_index(S=S, r=r, v_mean=v_mean, topk=topk)
        edge_index = g.edge_index
        edge_weight = g.edge_weight
    elif edge_source == "flux_corr":
        edge_index, edge_weight = build_flux_corr_edge_index(
            seq=seq, metric="abs_pearson", topk=topk,
        )
    else:
        raise ValueError(edge_source)

    # 2n direction-nodes representation
    node_feat = build_node_features(v_mean, v_std, r, lb, ub,
                                    node_features=node_features)
    return Data(
        x=torch.from_numpy(node_feat.astype(np.float32)),
        edge_index=torch.from_numpy(edge_index.astype(np.int64)),
        edge_weight=torch.from_numpy(edge_weight.astype(np.float32)),
        y=torch.tensor(0, dtype=torch.long),  # placeholder, set per-gene later
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/synechocystis_crispri_full")
    ap.add_argument("--prefix", default="syn_323_alloc")
    ap.add_argument("--model_json", default="Synechocystis sp/ecGEM_irr_enz_constraint.json")
    ap.add_argument("--label_csv",
                    default="Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv")
    ap.add_argument("--metadata_npz",
                    default="data/synechocystis_crispri_full/syn_323_alloc_metadata.npz")
    ap.add_argument("--edge_weight_source", choices=["mfg", "flux_corr"],
                    default="mfg")
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--node_features", default="extended")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # Tuning knobs
    ap.add_argument("--loss", choices=["ce", "focal"], default="focal",
                    help="ce = weighted cross-entropy, focal = weighted focal loss")
    ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument("--cw_scheme", choices=["inverse", "sqrt", "effective"],
                    default="sqrt",
                    help="Class-weight scaling: 1/n, 1/sqrt(n), effective_num")
    ap.add_argument("--cw_minority_boost", type=float, default=2.0,
                    help="Extra multiplier on the smallest class (HLE) weight")
    ap.add_argument("--cw_second_boost", type=float, default=1.0,
                    help="Extra multiplier on the second-smallest class weight")
    ap.add_argument("--monitor", choices=["acc", "macro_f1", "f1_hle"],
                    default="macro_f1")
    ap.add_argument("--head_layers", type=int, default=2)
    ap.add_argument("--use_meanmax_pool", action="store_true", default=True)
    ap.add_argument("--no_meanmax_pool", dest="use_meanmax_pool",
                    action="store_false")
    ap.add_argument("--n_ensemble", type=int, default=3,
                    help="Train this many models per fold with different seeds, "
                         "average their softmax for the OOF prediction")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"[device] {args.device}")
    print(f"[load] flux data from {args.data_dir} (prefix={args.prefix})")
    per_gene_diel = load_per_gene_flux(args.data_dir, args.prefix)
    print(f"[load] {len(per_gene_diel)} genes sampled")

    # Load reaction IDs from sampling metadata
    meta = np.load(args.metadata_npz, allow_pickle=True)
    sample_rxn_ids = list(meta["reaction_ids"])
    print(f"[load] sample dim = {len(sample_rxn_ids)} (diel rxns)")

    print(f"[load] ecGEM from {args.model_json}")
    S, r, lb, ub, ecgem_rxn_ids = load_model_for_graphs(args.model_json)
    print(f"[load] ecGEM: {S.shape[0]} mets × {S.shape[1]} rxns")

    print(f"[align] projecting diel rxns onto base ecGEM rxns...")
    per_gene = align_flux_to_ecgem_rxns(per_gene_diel, sample_rxn_ids, ecgem_rxn_ids)

    # Load labels. Prefer the cleaned threshold classes; fall back to legacy dynamic_category.
    labels_df = pd.read_csv(args.label_csv)
    labels_df = labels_df[labels_df["gene_id"].isin(per_gene)].copy()
    if "threshold_class_short" in labels_df.columns:
        labels_df = labels_df[labels_df["threshold_class_short"].isin(SHORT_TO_ID)].copy()
        labels_df["y"] = labels_df["threshold_class_short"].map(SHORT_TO_ID)
        labels_df["class_short"] = labels_df["threshold_class_short"]
    elif "category_short" in labels_df.columns:
        labels_df = labels_df[labels_df["category_short"].isin(SHORT_TO_ID)].copy()
        labels_df["y"] = labels_df["category_short"].map(SHORT_TO_ID)
        labels_df["class_short"] = labels_df["category_short"]
    else:
        labels_df["class_short"] = labels_df["dynamic_category"].map(LEGACY_TO_SHORT)
        labels_df = labels_df[labels_df["class_short"].isin(SHORT_TO_ID)].copy()
        labels_df["y"] = labels_df["class_short"].map(SHORT_TO_ID)
    gene_order = sorted(labels_df["gene_id"].tolist())
    label_by_gene = labels_df.set_index("gene_id")["y"]
    y = np.array([int(label_by_gene.loc[g]) for g in gene_order], dtype=np.int64)
    print(f"[label] {len(gene_order)} genes with 4-class labels")
    print(f"[label] class counts: {dict(zip(*np.unique(y, return_counts=True)))}")

    # ── Build all per-gene graphs ──
    print(f"[graph] building {args.edge_weight_source} graphs for {len(gene_order)} genes...")
    t0 = time.time()
    graphs = []
    for i, g in enumerate(gene_order):
        data = build_gene_graph(
            g, per_gene[g], S, r, lb, ub,
            edge_source=args.edge_weight_source,
            topk=args.topk, node_features=args.node_features,
        )
        data.y = torch.tensor(int(y[i]), dtype=torch.long)
        data.gene_id = g
        graphs.append(data)
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  {i+1}/{len(gene_order)} graphs built  ({time.time()-t0:.1f}s)",
                  flush=True)
    in_dim = graphs[0].x.shape[1]
    print(f"[graph] done in {time.time()-t0:.1f}s; in_dim={in_dim}")

    # ── 5-fold CV with tuned GNN ──
    device = torch.device(args.device)
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    rows = []
    from sklearn.metrics import f1_score as _f1
    for fold, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(graphs)), y), 1):
        tr_graphs = [graphs[i] for i in tr_idx]
        te_graphs = [graphs[i] for i in te_idx]
        tr_loader = DataLoader(tr_graphs, batch_size=args.batch_size, shuffle=True)
        te_loader = DataLoader(te_graphs, batch_size=args.batch_size, shuffle=False)

        # Class weights from training fold
        cls_counts = np.bincount(y[tr_idx], minlength=N_CLASSES).clip(min=1)
        if args.cw_scheme == "inverse":
            cw = len(tr_idx) / (N_CLASSES * cls_counts)
        elif args.cw_scheme == "sqrt":
            cw = (len(tr_idx) / (N_CLASSES * cls_counts)) ** 0.5
        elif args.cw_scheme == "effective":
            beta = 0.999
            eff_num = 1.0 - np.power(beta, cls_counts)
            cw = (1.0 - beta) / eff_num
            cw = cw / cw.mean()
        # Extra boost on the smallest class under the current label distribution
        sorted_idx = np.argsort(cls_counts)
        if args.cw_minority_boost != 1.0:
            cw[sorted_idx[0]] *= args.cw_minority_boost
        if args.cw_second_boost != 1.0:
            cw[sorted_idx[1]] *= args.cw_second_boost
        class_weight = torch.tensor(cw, dtype=torch.float32, device=device)
        print(f"  fold {fold} class counts={cls_counts.tolist()}  weights={cw.round(3).tolist()}",
              flush=True)

        # Ensemble: train n_ensemble independent models per fold
        ensemble_probs = []
        for ens_i in range(args.n_ensemble):
            torch.manual_seed(args.seed + fold * 100 + ens_i)
            model = SAGE4Class(
                in_dim, hidden=args.hidden, n_layers=args.n_layers,
                dropout=args.dropout, n_classes=N_CLASSES,
                use_meanmax_pool=args.use_meanmax_pool,
                head_layers=args.head_layers,
            ).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                    weight_decay=args.weight_decay)
            if args.loss == "focal":
                crit = FocalLoss(gamma=args.focal_gamma, alpha=class_weight)
            else:
                crit = nn.CrossEntropyLoss(weight=class_weight)

            best_metric, best_state = -1.0, None
            for ep in range(1, args.epochs + 1):
                model.train()
                for batch in tr_loader:
                    batch = batch.to(device)
                    opt.zero_grad()
                    logits = model(batch.x, batch.edge_index,
                                   batch.edge_weight, batch.batch)
                    loss = crit(logits, batch.y)
                    loss.backward()
                    opt.step()

                # Validation metric
                model.eval()
                with torch.no_grad():
                    p_list, t_list = [], []
                    for batch in te_loader:
                        batch = batch.to(device)
                        logits = model(batch.x, batch.edge_index,
                                       batch.edge_weight, batch.batch)
                        p_list.append(logits.argmax(1).cpu().numpy())
                        t_list.append(batch.y.cpu().numpy())
                    p = np.concatenate(p_list); t = np.concatenate(t_list)
                    if args.monitor == "acc":
                        metric = (p == t).mean()
                    elif args.monitor == "macro_f1":
                        metric = _f1(t, p, average="macro", labels=[0, 1, 2, 3],
                                     zero_division=0)
                    else:   # f1_hle
                        per = _f1(t, p, average=None, labels=[0, 1, 2, 3],
                                  zero_division=0)
                        metric = per[1]
                if metric > best_metric:
                    best_metric = float(metric)
                    best_state = {k: v.cpu().clone()
                                  for k, v in model.state_dict().items()}

            # Load best, collect softmax probs
            model.load_state_dict(best_state)
            model.eval()
            probs = np.zeros((len(te_idx), N_CLASSES), dtype=np.float32)
            cursor = 0
            with torch.no_grad():
                for batch in te_loader:
                    batch = batch.to(device)
                    logits = model(batch.x, batch.edge_index,
                                   batch.edge_weight, batch.batch)
                    p = F.softmax(logits, dim=1).cpu().numpy()
                    probs[cursor:cursor + p.shape[0]] = p
                    cursor += p.shape[0]
            ensemble_probs.append(probs)
            print(f"    ensemble {ens_i+1}/{args.n_ensemble}: "
                  f"best_{args.monitor}={best_metric:.4f}", flush=True)

        # Average ensemble probabilities
        final_probs = np.mean(np.stack(ensemble_probs, axis=0), axis=0)
        final_pred = final_probs.argmax(1)
        # Per-fold metrics on the ensemble prediction
        fold_macro = _f1(y[te_idx], final_pred, average="macro",
                        labels=[0, 1, 2, 3], zero_division=0)
        fold_acc = (final_pred == y[te_idx]).mean()
        print(f"[fold {fold}] ensemble acc={fold_acc:.4f}  macro_F1={fold_macro:.4f}",
              flush=True)

        # Emit OOF predictions
        for k, gi in enumerate(te_idx):
            rows.append({
                "fold": fold,
                "gene_id": gene_order[gi],
                "true_label": int(y[gi]),
                "true_class": SHORT[int(y[gi])],
                "prediction": int(final_pred[k]),
                "pred_class": SHORT[int(final_pred[k])],
                "p_LIE": float(final_probs[k, 0]),
                "p_LLE": float(final_probs[k, 1]),
                "p_HLE": float(final_probs[k, 2]),
                "p_LINE": float(final_probs[k, 3]),
                "method": f"GNN(sage)+4class+{args.edge_weight_source}",
                "edge_weight_source": args.edge_weight_source,
            })

    out_df = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)

    # Summary
    pooled_pred = out_df["prediction"].to_numpy()
    pooled_true = out_df["true_label"].to_numpy()
    acc = (pooled_pred == pooled_true).mean()
    from sklearn.metrics import f1_score, classification_report
    macro_f1 = f1_score(pooled_true, pooled_pred, average="macro")
    print(f"\n[overall] OOF acc={acc:.4f}  macro_F1={macro_f1:.4f}")
    print(classification_report(pooled_true, pooled_pred,
                                labels=[0, 1, 2, 3],
                                target_names=SHORT, digits=3))
    print(f"[save] {args.out_csv}")


if __name__ == "__main__":
    main()
