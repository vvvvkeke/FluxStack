"""Synechocystis KO-graph classification with LSTM + GNN two-tower fusion.

Implements the plan:
- LSTM tower: per-gene KO flux sampling sequence (100 x 1568)
- GNN tower: per-gene KO MFG graph (2n nodes, sparse top-k edges)
- Fusion: concatenate embeddings -> MLP -> binary essentiality

Outputs (saved under `Synechocystis sp/`):
- lstm_gnn_metrics_per_fold*.csv
- lstm_gnn_predictions*.csv

Run:
  python synechocystis_lstm_gnn.py --epochs 50 --topk 50

Notes
-----
Labels follow existing convention in this repo:
  0 = essential
  1 = non-essential

So model outputs logit for class=1 (non-essential).

Leakage prevention:
- Any normalization statistics are fit ONLY on the fold's training genes (excluding the fold's validation split).
- Graph caches store RAW features; fold-specific normalization is applied at load-time.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

import cobra
from cobra.util.array import create_stoichiometric_matrix

from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.nn import MessagePassing, GATConv, SAGEConv, GCNConv, RGCNConv, global_mean_pool
from torch_geometric.utils import scatter, to_dense_batch

from mfg_sparse import build_mfg_edge_index


# ----------------------------- Utils -----------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


class _NullByteFilterWriter:
    def __init__(self, f):
        self.f = f

    def write(self, s):
        if isinstance(s, str):
            s = s.replace("\x00", "")
        return self.f.write(s)

    def flush(self):
        return self.f.flush()


def load_gene_labels(essential_file: str, nonessential_file: str) -> Dict[str, int]:
    with open(essential_file, "r") as f:
        essential = {l.strip() for l in f if l.strip()}
    with open(nonessential_file, "r") as f:
        nonessential = {l.strip() for l in f if l.strip()}
    if essential & nonessential:
        raise ValueError("Gene appears in both essential and non-essential label files")

    labels = {g: 0 for g in essential}
    labels.update({g: 1 for g in nonessential})
    return labels


def load_flux_npz(data_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    ess = np.load(os.path.join(data_dir, "synechocystis_1x_essential.npz"))
    non = np.load(os.path.join(data_dir, "synechocystis_1x_nonessential.npz"))

    X_all = np.vstack([ess["x"], non["x"]])
    z_all = np.concatenate([ess["z"], non["z"]])
    return X_all, z_all


def group_sequences_by_gene(X_all: np.ndarray, z_all: np.ndarray) -> Dict[str, np.ndarray]:
    """Return gene -> (n_samples_per_gene, n_rxn) array."""
    genes = np.unique(z_all)
    grouped = {}
    for g in genes:
        mask = z_all == g
        Xg = X_all[mask]
        grouped[str(g)] = Xg.astype(np.float32)
    return grouped


@lru_cache(maxsize=2)
def load_model_matrices(model_json_path: str):
    model = cobra.io.load_json_model(model_json_path)
    S = create_stoichiometric_matrix(model, array_type="lil", dtype=float).tocsr()
    r = np.array([1.0 if rxn.reversibility else 0.0 for rxn in model.reactions], dtype=float)
    lb = np.array([float(rxn.lower_bound) for rxn in model.reactions], dtype=float)
    ub = np.array([float(rxn.upper_bound) for rxn in model.reactions], dtype=float)
    return model, S, r, lb, ub


def build_rel_edge_index_full(
    S_csr,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build relation-typed edges among ALL reaction-direction node pairs that share a metabolite.

    Returns:
      edge_index: (2, E)
      edge_type:  (E,) in {0,1,2,3}

    Relation types are determined by whether two reaction-direction nodes share any metabolite,
    and the sign of their stoichiometric coefficients for one shared metabolite.

    For a metabolite m:
      - s_i(m) is the signed stoichiometric coefficient for reaction i
      - forward node uses s_i(m)
      - reverse node uses -s_i(m)

    For any pair of direction-nodes (u,v) sharing at least one metabolite:
      type = 0 if sign_u == sign_v and sign_u < 0  (both consume)
      type = 1 if sign_u == sign_v and sign_u > 0  (both produce)
      type = 2 if sign_u < 0 and sign_v > 0        (consume -> produce)
      type = 3 if sign_u > 0 and sign_v < 0        (produce -> consume)

    If multiple metabolites connect the same pair with different types, we keep the first.

    This is mainly useful for debugging; for scaling, prefer computing edge_type on a constrained
    edge set (e.g. MFG top-k edges).
    """


def edge_type_for_edges(S_csr, edge_index: np.ndarray) -> np.ndarray:
    """Compute relation type for a GIVEN edge set among reaction-direction nodes.

    This is used to constrain RGCN edges to an existing sparse edge set (e.g. MFG top-k).

    For an edge u->v:
      - Map u,v to (rxn_idx, dir_sign) where dir_sign=+1 for forward, -1 for reverse.
      - Find any metabolite m with nonzero S[m, rxn_u] and S[m, rxn_v].
      - Let sign_u = sign(S[m, rxn_u]) * dir_sign_u, similarly for v.
      - Assign type by sign_u/sign_v (consume/produce) as in build_rel_edge_index_full.

    If no shared metabolite is found, default to type=2 (consume->produce) as a neutral fallback.
    """
    S = S_csr.tocsc()
    n_rxn = S.shape[1]

    # Build rxn -> dict(met -> sign) for quick lookup
    rxn_mets: List[Dict[int, float]] = []
    for j in range(n_rxn):
        start = S.indptr[j]
        end = S.indptr[j + 1]
        mets = S.indices[start:end]
        coeff = S.data[start:end]
        d = {}
        for m, c in zip(mets, coeff):
            s = float(np.sign(c))
            if s != 0.0:
                d[int(m)] = s
        rxn_mets.append(d)

    E = edge_index.shape[1]
    out = np.zeros((E,), dtype=np.int64)

    for e in range(E):
        u = int(edge_index[0, e])
        v = int(edge_index[1, e])

        ru = u % n_rxn
        rv = v % n_rxn
        du = 1.0 if u < n_rxn else -1.0
        dv = 1.0 if v < n_rxn else -1.0

        dm_u = rxn_mets[ru]
        dm_v = rxn_mets[rv]

        # intersection
        shared = None
        if len(dm_u) < len(dm_v):
            for m in dm_u.keys():
                if m in dm_v:
                    shared = m
                    break
        else:
            for m in dm_v.keys():
                if m in dm_u:
                    shared = m
                    break

        if shared is None:
            out[e] = 2
            continue

        su = dm_u[shared] * du
        sv = dm_v[shared] * dv

        if su == sv and su < 0:
            t = 0
        elif su == sv and su > 0:
            t = 1
        elif su < 0 and sv > 0:
            t = 2
        else:
            t = 3
        out[e] = t

    return out

def build_node_features(v_mean: np.ndarray, v_std: np.ndarray, rev: np.ndarray, lb: np.ndarray, ub: np.ndarray, node_features: str = "extended") -> np.ndarray:
    """Build (2n, d) node feature matrix.

    Direction nodes:
      - first n nodes: forward/positive direction
      - last  n nodes: reverse/negative direction (magnitude of negative flux)

    node_features:
      - "basic":    2 dims [mean_dir, std]
      - "extended": 6 dims [mean_dir, std, rev, lb_dir, ub_dir, dir_flag]
    """
    v_mean = v_mean.astype(np.float32)
    v_std = v_std.astype(np.float32)
    rev = rev.astype(np.float32)
    lb = lb.astype(np.float32)
    ub = ub.astype(np.float32)

    pos_mean = np.clip(v_mean, 0.0, None)
    neg_mean = np.clip(-v_mean, 0.0, None)

    # std is symmetric for sign; assign same std to both direction nodes
    pos_std = v_std
    neg_std = v_std

    # Bounds to direction-specific magnitude bounds
    # Forward magnitude bounds
    pos_lb = np.clip(lb, 0.0, None)
    pos_ub = np.clip(ub, 0.0, None)
    # Reverse magnitude bounds (for negative flux)
    neg_lb = np.clip(-ub, 0.0, None)
    neg_ub = np.clip(-lb, 0.0, None)

    pos_rev = rev
    neg_rev = rev

    pos_dir = np.ones_like(rev, dtype=np.float32)
    neg_dir = np.zeros_like(rev, dtype=np.float32)

    if node_features not in {"basic", "extended"}:
        raise ValueError(f"Unknown node_features: {node_features}")

    x_pos_basic = np.stack([pos_mean, pos_std], axis=1)
    x_neg_basic = np.stack([neg_mean, neg_std], axis=1)

    if node_features == "basic":
        x = np.concatenate([x_pos_basic, x_neg_basic], axis=0)
        return x

    x_pos = np.concatenate([x_pos_basic, np.stack([pos_rev, pos_lb, pos_ub, pos_dir], axis=1)], axis=1)
    x_neg = np.concatenate([x_neg_basic, np.stack([neg_rev, neg_lb, neg_ub, neg_dir], axis=1)], axis=1)

    x = np.concatenate([x_pos, x_neg], axis=0)
    return x



def _row_topk_from_dense(weights: np.ndarray, topk: int) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a dense non-negative matrix into sparse directed edges via per-row top-k."""
    n = int(weights.shape[0])
    if n == 0:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0,), dtype=np.float32)

    topk = int(topk)
    src_parts: List[np.ndarray] = []
    dst_parts: List[np.ndarray] = []
    w_parts: List[np.ndarray] = []

    for i in range(n):
        row = weights[i]
        keep = row > 0
        if not bool(np.any(keep)):
            continue

        idx = np.flatnonzero(keep)
        vals = row[idx]

        if topk > 0 and idx.size > topk:
            sel = np.argpartition(vals, -topk)[-topk:]
            idx = idx[sel]
            vals = vals[sel]

        order = np.argsort(vals)[::-1]
        idx = idx[order]
        vals = vals[order]

        src_parts.append(np.full(idx.shape, i, dtype=np.int64))
        dst_parts.append(idx.astype(np.int64, copy=False))
        w_parts.append(vals.astype(np.float32, copy=False))

    if not src_parts:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0,), dtype=np.float32)

    src = np.concatenate(src_parts, axis=0)
    dst = np.concatenate(dst_parts, axis=0)
    edge_weight = np.concatenate(w_parts, axis=0)
    edge_index = np.stack([src, dst], axis=0)
    return edge_index, edge_weight



def build_flux_corr_edge_index(
    seq: np.ndarray,
    *,
    metric: str = "abs_pearson",
    topk: int = 50,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a sparse 2n-node reaction-direction graph from per-KO flux samples.

    The reaction-level coupling matrix is computed from seq:(T, F), sparsified by
    per-row top-k, then duplicated into the forward and reverse direction-node
    blocks so the downstream 2n-node GNN stack remains unchanged.
    """
    X = np.asarray(seq, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"Expected seq with shape (T, F), got {X.shape}")

    _, n_rxn = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)
    denom_n = float(max(X.shape[0], 1))

    metric = str(metric)
    if metric == "cov":
        couplings = (Xc.T @ Xc) / denom_n
        couplings = np.abs(couplings)
    elif metric in {"pearson", "abs_pearson"}:
        scale = np.sqrt((Xc * Xc).sum(axis=0, keepdims=True) / denom_n)
        scale = np.maximum(scale, float(eps))
        Xn = Xc / scale
        couplings = (Xn.T @ Xn) / denom_n
        if metric in {"pearson", "abs_pearson"}:
            couplings = np.abs(couplings)
    else:
        raise ValueError(f"Unknown flux_corr_metric: {metric}")

    couplings = np.nan_to_num(couplings, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    np.fill_diagonal(couplings, 0.0)
    couplings = np.clip(couplings, 0.0, None)

    edge_index_base, edge_weight_base = _row_topk_from_dense(couplings, topk=topk)
    if edge_weight_base.size == 0:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_weight = np.zeros((0,), dtype=np.float32)
        return edge_index, edge_weight

    edge_index_rev = edge_index_base + n_rxn
    edge_index = np.concatenate([edge_index_base, edge_index_rev], axis=1)
    edge_weight = np.concatenate([edge_weight_base, edge_weight_base], axis=0).astype(np.float32, copy=False)
    return edge_index, edge_weight


@dataclass
class GeneExample:
    gene_id: str
    y: int
    seq: np.ndarray  # (T, F)
    sample_idx: Optional[int] = None
    cache_id: Optional[str] = None


class GeneSeqDataset(Dataset):
    """Sequence-only dataset (no graphs).

    Returns torch_geometric.data.Data with fields:
      - seq: (1, T, F)
      - y: float scalar in {0,1}
      - gene_id: str

    This is used for testing sequence-only models (e.g. Transformer) without
    paying the graph construction/caching cost.
    """

    def __init__(
        self,
        examples: List[GeneExample],
        *,
        seq_norm: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        eps: float = 1e-6,
    ):
        self.examples = examples
        self.seq_norm = seq_norm
        self.eps = float(eps)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx: int) -> Data:
        ex = self.examples[idx]
        seq = ex.seq
        if self.seq_norm is not None:
            mu, sigma = self.seq_norm
            seq = (seq - mu) / (sigma + self.eps)

        seq_t = torch.from_numpy(seq).unsqueeze(0)  # (1, T, F)
        y_t = torch.tensor(ex.y, dtype=torch.float32)

        data = Data(y=y_t)
        data.seq = seq_t
        data.gene_id = ex.gene_id
        data.sample_idx = -1 if ex.sample_idx is None else int(ex.sample_idx)
        return data


def _gene_cache_id(ex: GeneExample) -> str:
    if ex.cache_id:
        return str(ex.cache_id)
    if ex.sample_idx is None:
        return ex.gene_id
    return f"{ex.gene_id}__sample{int(ex.sample_idx):04d}"


class GeneKoGraphDataset(Dataset):
    def __init__(
        self,
        examples: List[GeneExample],
        model_json_path: str,
        cache_dir: str,
        topk: int,
        node_features: str = "extended",
        use_relations: bool = False,
        seq_norm: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        x_norm: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        eps: float = 1e-6,
        edge_weight_source: str = "mfg",
        flux_corr_metric: str = "abs_pearson",
        flux_corr_topk: int = 0,
        flux_corr_eps: float = 1e-6,
    ):
        self.examples = examples
        self.cache_dir = cache_dir
        self.topk = topk
        self.node_features = node_features
        self.seq_norm = seq_norm
        self.x_norm = x_norm
        self.use_relations = bool(use_relations)
        self.eps = float(eps)
        self.edge_weight_source = str(edge_weight_source)
        self.flux_corr_metric = str(flux_corr_metric)
        self.flux_corr_topk = int(flux_corr_topk) if int(flux_corr_topk) > 0 else int(topk)
        self.flux_corr_eps = float(flux_corr_eps)

        if self.edge_weight_source not in {"mfg", "flux_corr"}:
            raise ValueError(f"Unknown edge_weight_source: {self.edge_weight_source}")
        if self.flux_corr_metric not in {"abs_pearson", "pearson", "cov"}:
            raise ValueError(f"Unknown flux_corr_metric: {self.flux_corr_metric}")

        # Model and graph base matrices (shared)
        self.model, self.S, self.r, self.lb, self.ub = load_model_matrices(model_json_path)

        # Ensure caching directory
        ensure_dir(cache_dir)

    def __len__(self):
        return len(self.examples)

    def _cache_path(self, cache_id: str) -> str:
        # Include graph source/config + node_features (+ relations) to avoid cache collisions across runs.
        rel_tag = "rel" if self.use_relations else "norel"
        if self.edge_weight_source == "mfg":
            graph_tag = f"mfg_topk{self.topk}"
        else:
            graph_tag = f"fcorr_{self.flux_corr_metric}_topk{self.flux_corr_topk}"
        return os.path.join(self.cache_dir, f"{cache_id}_{graph_tag}_{rel_tag}_{self.node_features}.pt")

    def _build_or_load_graph(self, cache_id: str, seq: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Return (x, edge_index, edge_weight, edge_type) tensors.

        Cache is RAW (unnormalized) tensors so that fold-specific normalization
        can be applied without leakage.

        edge_type is only populated for relation-aware GNNs (e.g. RGCN).
        """
        path = self._cache_path(cache_id)
        if os.path.exists(path):
            obj = torch.load(path, map_location="cpu")
            return obj["x"], obj["edge_index"], obj["edge_weight"], obj.get("edge_type", None)

        v_mean = seq.mean(axis=0).astype(np.float32)
        v_std = seq.std(axis=0).astype(np.float32)

        if self.edge_weight_source == "mfg":
            g = build_mfg_edge_index(S=self.S, r=self.r, v_mean=v_mean, topk=self.topk)
            edge_index = g.edge_index
            edge_weight = g.edge_weight
        else:
            edge_index, edge_weight = build_flux_corr_edge_index(
                seq,
                metric=self.flux_corr_metric,
                topk=self.flux_corr_topk,
                eps=self.flux_corr_eps,
            )

        edge_type = None

        if getattr(self, "use_relations", False):
            edge_type = edge_type_for_edges(S_csr=self.S, edge_index=edge_index)
            edge_type = edge_type.astype(np.int64)

        x = build_node_features(v_mean=v_mean, v_std=v_std, rev=self.r, lb=self.lb, ub=self.ub, node_features=self.node_features)

        x_t = torch.from_numpy(x)
        edge_index_t = torch.from_numpy(edge_index)
        edge_weight_t = torch.from_numpy(edge_weight)
        edge_type_t = torch.from_numpy(edge_type).long() if edge_type is not None else None

        torch.save(
            {"x": x_t, "edge_index": edge_index_t, "edge_weight": edge_weight_t, "edge_type": edge_type_t},
            path,
        )
        return x_t, edge_index_t, edge_weight_t, edge_type_t

    def _get_x_mu_sigma_t(self) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if self.x_norm is None:
            return None
        if not hasattr(self, "_x_mu_t"):
            x_mu, x_sigma = self.x_norm
            self._x_mu_t = torch.from_numpy(x_mu)
            self._x_sigma_t = torch.from_numpy(x_sigma)
        return self._x_mu_t, self._x_sigma_t

    def __getitem__(self, idx: int) -> Data:
        ex = self.examples[idx]

        seq = ex.seq
        if self.seq_norm is not None:
            mu, sigma = self.seq_norm
            seq = (seq - mu) / (sigma + self.eps)

        seq_t = torch.from_numpy(seq).unsqueeze(0)  # (1, T, F)
        y_t = torch.tensor(ex.y, dtype=torch.float32)

        cache_id = _gene_cache_id(ex)
        x, edge_index, edge_weight, edge_type = self._build_or_load_graph(cache_id, ex.seq)
        norm_t = self._get_x_mu_sigma_t()
        if norm_t is not None:
            x_mu_t, x_sigma_t = norm_t
            x = (x - x_mu_t) / (x_sigma_t + self.eps)

        data = Data(
            x=x,
            edge_index=edge_index,
            edge_weight=edge_weight,
            y=y_t,
        )
        if edge_type is not None:
            data.edge_type = edge_type
        data.seq = seq_t
        data.gene_id = ex.gene_id
        data.sample_idx = -1 if ex.sample_idx is None else int(ex.sample_idx)
        return data
class DualGraphDataset(Dataset):
    def __init__(
        self,
        examples: List[GeneExample],
        model_json_path: str,
        cache_dir: str,
        topk: int,
        node_features: str = "extended",
        use_relations: bool = False,
        seq_norm: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        x_norm_mfg: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        x_norm_fcorr: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        eps: float = 1e-6,
        flux_corr_metric: str = "abs_pearson",
        flux_corr_topk: int = 0,
        flux_corr_eps: float = 1e-6,
    ):
        self.ds_mfg = GeneKoGraphDataset(
            examples=examples,
            model_json_path=model_json_path,
            cache_dir=cache_dir,
            topk=topk,
            node_features=node_features,
            use_relations=use_relations,
            seq_norm=seq_norm,
            x_norm=x_norm_mfg,
            eps=eps,
            edge_weight_source="mfg",
            flux_corr_metric=flux_corr_metric,
            flux_corr_topk=flux_corr_topk,
            flux_corr_eps=flux_corr_eps,
        )
        self.ds_fcorr = GeneKoGraphDataset(
            examples=examples,
            model_json_path=model_json_path,
            cache_dir=cache_dir,
            topk=topk,
            node_features=node_features,
            use_relations=use_relations,
            seq_norm=seq_norm,
            x_norm=x_norm_fcorr,
            eps=eps,
            edge_weight_source="flux_corr",
            flux_corr_metric=flux_corr_metric,
            flux_corr_topk=flux_corr_topk,
            flux_corr_eps=flux_corr_eps,
        )

    def __len__(self):
        return len(self.ds_mfg)

    def __getitem__(self, idx: int):
        data_mfg = self.ds_mfg[idx]
        data_fcorr = self.ds_fcorr[idx]
        return {
            "mfg": data_mfg,
            "fcorr": data_fcorr,
            "gene_id": data_mfg.gene_id,
            "y": float(data_mfg.y.item()),
        }


def collate_dual_graph_batch(items):
    batch_mfg = Batch.from_data_list([it["mfg"] for it in items])
    batch_fcorr = Batch.from_data_list([it["fcorr"] for it in items])
    gene_ids = [it["gene_id"] for it in items]
    y = torch.tensor([it["y"] for it in items], dtype=torch.float32)
    return {
        "mfg": batch_mfg,
        "fcorr": batch_fcorr,
        "gene_id": gene_ids,
        "y": y,
        "num_graphs": len(items),
    }


# ----------------------------- Normalization (fold-specific) -----------------------------


def compute_seq_norm_stats(examples: List[GeneExample], eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean/std for the sequence tower.

    Stats are computed across ALL flux samples of ALL training genes in the fold.
    """
    mean = None
    m2 = None
    n = 0

    for ex in examples:
        X = ex.seq.astype(np.float64)  # (T, F)
        if mean is None:
            mean = np.zeros(X.shape[1], dtype=np.float64)
            m2 = np.zeros(X.shape[1], dtype=np.float64)

        for row in X:
            n += 1
            delta = row - mean
            mean += delta / n
            delta2 = row - mean
            m2 += delta * delta2

    var = m2 / max(n, 1)
    var = np.maximum(var, 0.0)
    sigma = np.sqrt(var)
    sigma = np.maximum(sigma, eps)

    return mean.astype(np.float32), sigma.astype(np.float32)


@lru_cache(maxsize=8)
def _load_raw_cached_graph(cache_path: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    obj = torch.load(cache_path, map_location="cpu")
    return obj["x"], obj["edge_index"], obj["edge_weight"]


def compute_x_norm_stats(
    dataset: "GeneKoGraphDataset",
    examples: List[GeneExample],
    max_genes: int = 0,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-node-feature mean/std across all nodes in training graphs.

    This uses RAW cached graphs (or builds them) and aggregates x over all nodes.

    max_genes:
      - 0 means use all provided examples
      - >0 means use the first N genes (deterministic order) to reduce compute
    """
    if max_genes and max_genes > 0:
        examples_use = examples[: int(max_genes)]
    else:
        examples_use = examples

    sum_x = None
    sum_x2 = None
    n = 0

    for ex in examples_use:
        cache_path = dataset._cache_path(_gene_cache_id(ex))
        if os.path.exists(cache_path):
            x_t, _, _ = _load_raw_cached_graph(cache_path)
        else:
            x_t, _, _, _ = dataset._build_or_load_graph(_gene_cache_id(ex), ex.seq)
        x = x_t.numpy().astype(np.float64)

        if sum_x is None:
            sum_x = x.sum(axis=0)
            sum_x2 = (x * x).sum(axis=0)
        else:
            sum_x += x.sum(axis=0)
            sum_x2 += (x * x).sum(axis=0)
        n += x.shape[0]

    mu = sum_x / max(n, 1)
    var = sum_x2 / max(n, 1) - mu * mu
    var = np.maximum(var, 0.0)
    sigma = np.sqrt(var)
    sigma = np.maximum(sigma, eps)

    return mu.astype(np.float32), sigma.astype(np.float32)


# ----------------------------- Model -----------------------------
class WeightedSAGEConv(MessagePassing):
    """GraphSAGE-style conv with optional edge_weight weighted-mean aggregation.

    If edge_weight is provided, messages are scaled by w and aggregated as:
      sum_j (w_ij * x_j) / sum_j (w_ij)

    If edge_weight is None, this reduces to a simple mean aggregator.

    Optional adaptive edge gating learns a per-edge gate from [x_src, x_dst, w]
    and modulates the normalized MFG weight before aggregation.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        adaptive_edge_gate: bool = False,
        edge_gate_hidden: int = 32,
        edge_gate_mode: str = "mul",
        edge_gate_input: str = "x_src_x_dst_w",
    ):
        super().__init__(aggr="add")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.adaptive_edge_gate = bool(adaptive_edge_gate)
        self.edge_gate_hidden = int(edge_gate_hidden)
        self.edge_gate_mode = str(edge_gate_mode)
        self.edge_gate_input = str(edge_gate_input)

        if self.edge_gate_mode not in {"mul", "residual"}:
            raise ValueError(f"Unsupported edge_gate_mode: {self.edge_gate_mode}")
        if self.edge_gate_input != "x_src_x_dst_w":
            raise ValueError(
                f"Unsupported edge_gate_input: {self.edge_gate_input} "
                "(expected x_src_x_dst_w)"
            )

        self.lin_neigh = nn.Linear(self.in_channels, self.out_channels, bias=False)
        self.lin_root = nn.Linear(self.in_channels, self.out_channels, bias=True)

        if self.adaptive_edge_gate:
            gate_in_dim = 2 * self.in_channels + 1
            self.edge_gate_mlp = nn.Sequential(
                nn.Linear(gate_in_dim, self.edge_gate_hidden),
                nn.ReLU(),
                nn.Linear(self.edge_gate_hidden, 1),
            )
        else:
            self.edge_gate_mlp = None

        self._last_gate: Optional[torch.Tensor] = None
        self._last_effective_edge_weight: Optional[torch.Tensor] = None
        self.reset_parameters()

    def reset_parameters(self):
        self.lin_neigh.reset_parameters()
        self.lin_root.reset_parameters()
        if self.edge_gate_mlp is not None:
            for layer in self.edge_gate_mlp:
                if hasattr(layer, "reset_parameters"):
                    layer.reset_parameters()
        self._last_gate = None
        self._last_effective_edge_weight = None

    def _compute_effective_edge_weight(
        self,
        x_i: torch.Tensor,
        x_j: torch.Tensor,
        edge_weight: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if edge_weight is None:
            self._last_gate = None
            self._last_effective_edge_weight = None
            return None, None

        if not self.adaptive_edge_gate:
            self._last_gate = None
            self._last_effective_edge_weight = edge_weight
            return edge_weight, None

        gate_in = torch.cat([x_i, x_j, edge_weight.view(-1, 1)], dim=-1)
        gate = torch.sigmoid(self.edge_gate_mlp(gate_in)).view(-1)
        if self.edge_gate_mode == "mul":
            w_eff = edge_weight * gate
        else:
            w_eff = edge_weight * (1.0 + gate)

        self._last_gate = gate
        self._last_effective_edge_weight = w_eff
        return w_eff, gate

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (N, Fin)
        if edge_weight is None:
            self._last_gate = None
            self._last_effective_edge_weight = None
            out = self.propagate(edge_index, x=x, edge_weight=None, size=None)
            deg = scatter(torch.ones(edge_index.size(1), device=x.device), edge_index[1], dim=0, dim_size=x.size(0), reduce="sum")
            deg = deg.clamp_min(1.0).view(-1, 1)
            out = out / deg
        else:
            out = self.propagate(edge_index, x=x, edge_weight=edge_weight, size=None)
            denom = scatter(self._last_effective_edge_weight, edge_index[1], dim=0, dim_size=x.size(0), reduce="sum").clamp_min(1e-12).view(-1, 1)
            out = out / denom

        out = self.lin_neigh(out) + self.lin_root(x)
        return out

    def message(self, x_i: torch.Tensor, x_j: torch.Tensor, edge_weight: Optional[torch.Tensor]) -> torch.Tensor:
        if edge_weight is None:
            return x_j
        effective_edge_weight, _ = self._compute_effective_edge_weight(x_i, x_j, edge_weight)
        return x_j * effective_edge_weight.view(-1, 1)


class WeightedRGCNConv(MessagePassing):
    """A minimal RGCN-style conv with optional edge_weight gating.

    This is used to test whether MFG top-k edge weights help relation-aware message passing.
    """

    def __init__(self, in_channels: int, out_channels: int, num_relations: int, aggr: str = "add"):
        super().__init__(aggr=aggr)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.num_relations = int(num_relations)

        self.rel_weight = nn.Parameter(torch.empty(self.num_relations, self.in_channels, self.out_channels))
        self.root = nn.Linear(self.in_channels, self.out_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(self.out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.rel_weight)
        nn.init.xavier_uniform_(self.root.weight)
        nn.init.zeros_(self.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.root(x)

        for rel in range(self.num_relations):
            m = edge_type == rel
            if not bool(m.any()):
                continue
            ei = edge_index[:, m]
            ew = edge_weight[m] if edge_weight is not None else None
            x_rel = x @ self.rel_weight[rel]
            out = out + self.propagate(ei, x=x_rel, edge_weight=ew)

        out = out + self.bias
        return out

    def message(self, x_j: torch.Tensor, edge_weight: Optional[torch.Tensor]) -> torch.Tensor:
        if edge_weight is None:
            return x_j
        return x_j * edge_weight.view(-1, 1)


class TransformerTower(nn.Module):
    def __init__(
        self,
        input_dim: int = 1568,
        d_model: int = 128,
        n_heads: int = 4,
        layers: int = 2,
        ff_mult: int = 4,
        dropout: float = 0.3,
        max_len: int = 128,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.max_len = int(max_len)

        self.proj = nn.Linear(input_dim, self.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(ff_mult) * self.d_model,
            dropout=float(dropout),
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=int(layers))
        self.dropout = nn.Dropout(float(dropout))

        # Learned positional embedding
        self.pos_emb = nn.Parameter(torch.zeros(self.max_len, self.d_model))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

    @property
    def out_dim(self) -> int:
        return self.d_model

    def forward(self, seq: torch.Tensor, return_tokens: bool = False):
        # seq: (B, T, F)
        x = self.proj(seq)
        T = x.size(1)
        if T > self.max_len:
            raise ValueError(f"Sequence length {T} exceeds max_len={self.max_len}")
        x = x + self.pos_emb[:T].unsqueeze(0)
        token_states = self.encoder(x)
        pooled = token_states.mean(dim=1)
        pooled = self.dropout(pooled)
        if return_tokens:
            return token_states, pooled
        return pooled


class LSTMTower(nn.Module):
    def __init__(self, input_dim: int = 1568, d_model: int = 128, hidden: int = 128, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=True,
        )

    @property
    def out_dim(self) -> int:
        return self.lstm.hidden_size * 2

    def forward(self, seq: torch.Tensor, return_tokens: bool = False):
        # seq: (B, T, F)
        x = self.proj(seq)
        token_states, _ = self.lstm(x)
        pooled = token_states[:, -1, :]
        if return_tokens:
            return token_states, pooled
        return pooled


class GNNTower(nn.Module):
    def __init__(
        self,
        in_dim: int = 6,
        hidden: int = 32,
        layers: int = 2,
        heads: int = 2,
        dropout: float = 0.2,
        edge_weight_norm: str = "log1p",
        edge_weight_clip_max: float = 0.0,
        gnn_type: str = "gat",
        post_pool_mlp: bool = False,
        sage_use_edge_weight: bool = False,
        sage_adaptive_edge_gate: bool = False,
        edge_gate_hidden: int = 32,
        edge_gate_input: str = "x_src_x_dst_w",
        edge_gate_mode: str = "mul",
    ):
        super().__init__()
        self.dropout = dropout
        self.edge_weight_norm = edge_weight_norm
        self.edge_weight_clip_max = edge_weight_clip_max
        self.gnn_type = gnn_type
        self.post_pool_mlp = bool(post_pool_mlp)
        self.sage_use_edge_weight = bool(sage_use_edge_weight)
        self.sage_adaptive_edge_gate = bool(sage_adaptive_edge_gate)
        self.edge_gate_hidden = int(edge_gate_hidden)
        self.edge_gate_input = str(edge_gate_input)
        self.edge_gate_mode = str(edge_gate_mode)

        if self.gnn_type not in {"gat", "sage", "gcn", "rgcn"}:
            raise ValueError(f"Unknown gnn_type: {self.gnn_type}")
        if self.sage_use_edge_weight and self.gnn_type != "sage":
            raise ValueError("--sage_use_edge_weight only applies when --gnn_type sage")
        if self.sage_adaptive_edge_gate:
            if self.gnn_type != "sage":
                raise ValueError("--sage_adaptive_edge_gate only applies when --gnn_type sage")
            if not self.sage_use_edge_weight:
                raise ValueError("--sage_adaptive_edge_gate requires --sage_use_edge_weight")

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        if self.gnn_type == "gat":
            # First layer
            self.convs.append(GATConv(in_dim, hidden, heads=heads, dropout=dropout, concat=True, edge_dim=1))
            self.norms.append(nn.LayerNorm(hidden * heads))

            # Hidden layers
            for _ in range(layers - 1):
                self.convs.append(GATConv(hidden * heads, hidden, heads=heads, dropout=dropout, concat=True, edge_dim=1))
                self.norms.append(nn.LayerNorm(hidden * heads))

            self.out_lin = nn.Linear(hidden * heads, hidden)
        elif self.gnn_type == "sage":
            if self.sage_use_edge_weight:
                self.convs.append(
                    WeightedSAGEConv(
                        in_dim,
                        hidden,
                        adaptive_edge_gate=self.sage_adaptive_edge_gate,
                        edge_gate_hidden=self.edge_gate_hidden,
                        edge_gate_mode=self.edge_gate_mode,
                        edge_gate_input=self.edge_gate_input,
                    )
                )
                self.norms.append(nn.LayerNorm(hidden))
                for _ in range(layers - 1):
                    self.convs.append(
                        WeightedSAGEConv(
                            hidden,
                            hidden,
                            adaptive_edge_gate=self.sage_adaptive_edge_gate,
                            edge_gate_hidden=self.edge_gate_hidden,
                            edge_gate_mode=self.edge_gate_mode,
                            edge_gate_input=self.edge_gate_input,
                        )
                    )
                    self.norms.append(nn.LayerNorm(hidden))
            else:
                self.convs.append(SAGEConv(in_dim, hidden))
                self.norms.append(nn.LayerNorm(hidden))
                for _ in range(layers - 1):
                    self.convs.append(SAGEConv(hidden, hidden))
                    self.norms.append(nn.LayerNorm(hidden))
            self.out_lin = nn.Linear(hidden, hidden)
        elif self.gnn_type == "rgcn":
            # Relation-aware conv. Expects data.edge_type with small num_relations.
            self.num_relations = 4
            self.convs.append(WeightedRGCNConv(in_dim, hidden, num_relations=self.num_relations))
            self.norms.append(nn.LayerNorm(hidden))
            for _ in range(layers - 1):
                self.convs.append(WeightedRGCNConv(hidden, hidden, num_relations=self.num_relations))
                self.norms.append(nn.LayerNorm(hidden))
            self.out_lin = nn.Linear(hidden, hidden)
        else:
            # GCNConv can use edge_weight directly
            self.convs.append(GCNConv(in_dim, hidden, add_self_loops=True, normalize=True))
            self.norms.append(nn.LayerNorm(hidden))
            for _ in range(layers - 1):
                self.convs.append(GCNConv(hidden, hidden, add_self_loops=True, normalize=True))
                self.norms.append(nn.LayerNorm(hidden))
            self.out_lin = nn.Linear(hidden, hidden)

        if self.post_pool_mlp:
            self.post = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
            )
        else:
            self.post = None

    @property
    def out_dim(self) -> int:
        return self.out_lin.out_features

    def edge_gate_l1_term(self) -> Optional[torch.Tensor]:
        if not (self.gnn_type == "sage" and self.sage_use_edge_weight and self.sage_adaptive_edge_gate):
            return None
        gates = []
        for conv in self.convs:
            gate = getattr(conv, "_last_gate", None)
            if gate is not None:
                gates.append(gate.mean())
        if not gates:
            return None
        return torch.stack(gates).mean()

    def _normalize_edge_weight(self, data: Data) -> torch.Tensor:
        w = data.edge_weight
        if self.edge_weight_norm not in {"none", "log1p", "log1p_minmax"}:
            raise ValueError(f"Unknown edge_weight_norm: {self.edge_weight_norm}")

        if self.edge_weight_norm in {"log1p", "log1p_minmax"}:
            w = torch.log1p(w)

        if self.edge_weight_clip_max and self.edge_weight_clip_max > 0:
            w = w.clamp_max(self.edge_weight_clip_max)

        if self.edge_weight_norm == "log1p_minmax":
            # Per-graph min-max normalization to [0, 1]
            edge_batch = data.batch[data.edge_index[0]]
            w_out = w.clone()
            for g in range(int(data.num_graphs)):
                m = edge_batch == g
                if not bool(m.any()):
                    continue
                v = w[m]
                vmin = v.min()
                vmax = v.max()
                denom = (vmax - vmin).clamp_min(1e-12)
                w_out[m] = (v - vmin) / denom
            w = w_out

        return w

    def forward(self, data: Data, return_nodes: bool = False):
        x, edge_index = data.x, data.edge_index

        if self.gnn_type == "gat":
            edge_attr = self._normalize_edge_weight(data).view(-1, 1)
            for conv, norm in zip(self.convs, self.norms):
                x = conv(x, edge_index, edge_attr=edge_attr)
                x = norm(x)
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        elif self.gnn_type == "sage":
            if self.sage_use_edge_weight:
                edge_weight = self._normalize_edge_weight(data)
                for conv, norm in zip(self.convs, self.norms):
                    x = conv(x, edge_index, edge_weight=edge_weight)
                    x = norm(x)
                    x = F.relu(x)
                    x = F.dropout(x, p=self.dropout, training=self.training)
            else:
                for conv, norm in zip(self.convs, self.norms):
                    x = conv(x, edge_index)
                    x = norm(x)
                    x = F.relu(x)
                    x = F.dropout(x, p=self.dropout, training=self.training)
        elif self.gnn_type == "rgcn":
            if not hasattr(data, "edge_type"):
                raise ValueError("RGCN requires data.edge_type (relation-typed edges)")
            et = data.edge_type
            ew = self._normalize_edge_weight(data)
            for conv, norm in zip(self.convs, self.norms):
                x = conv(x, edge_index, et, edge_weight=ew)
                x = norm(x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        else:
            edge_weight = self._normalize_edge_weight(data)
            for conv, norm in zip(self.convs, self.norms):
                x = conv(x, edge_index, edge_weight=edge_weight)
                x = norm(x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        node_embeddings = self.out_lin(x)
        hg = global_mean_pool(node_embeddings, data.batch)
        if self.post is not None:
            hg = self.post(hg)
        if return_nodes:
            dense_nodes, node_mask = to_dense_batch(node_embeddings, data.batch)
            return dense_nodes, node_mask, hg
        return hg


class CrossAttentionFusion(nn.Module):
    def __init__(
        self,
        seq_dim: int,
        graph_dim: int,
        fusion_dim: int,
        num_heads: int = 4,
        dropout: float = 0.3,
        seq_gate_dropout: float = 0.0,
    ):
        super().__init__()
        self.seq_proj = nn.Linear(seq_dim, fusion_dim) if seq_dim != fusion_dim else nn.Identity()
        self.graph_proj = nn.Linear(graph_dim, fusion_dim) if graph_dim != fusion_dim else nn.Identity()
        self.seq_skip_proj = nn.Linear(seq_dim, fusion_dim) if seq_dim != fusion_dim else nn.Identity()
        self.attn = nn.MultiheadAttention(embed_dim=fusion_dim, num_heads=int(num_heads), dropout=float(dropout), batch_first=True)
        self.norm = nn.LayerNorm(fusion_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.gate = nn.Linear(fusion_dim * 2, fusion_dim)
        self.seq_gate_dropout = nn.Dropout(float(seq_gate_dropout))

    def forward(
        self,
        seq_tokens: torch.Tensor,
        pooled_seq: torch.Tensor,
        graph_nodes: torch.Tensor,
        graph_mask: torch.Tensor,
        pooled_graph: torch.Tensor,
        seq_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.seq_proj(seq_tokens)
        kv = self.graph_proj(graph_nodes)
        seq_skip = self.seq_skip_proj(pooled_seq)
        attn_out, _ = self.attn(q, kv, kv, key_padding_mask=~graph_mask)
        attn_out = self.norm(q + self.dropout(attn_out))
        if seq_mask is None:
            seq_mask = torch.ones(attn_out.shape[:2], dtype=torch.bool, device=attn_out.device)
        seq_mask_f = seq_mask.unsqueeze(-1).to(attn_out.dtype)
        attended_seq = (attn_out * seq_mask_f).sum(dim=1) / seq_mask_f.sum(dim=1).clamp_min(1.0)
        gate = torch.sigmoid(self.gate(torch.cat([attended_seq, seq_skip], dim=1)))
        merged_seq = gate * attended_seq + (1.0 - gate) * seq_skip
        merged_seq = self.seq_gate_dropout(merged_seq)
        return torch.cat([merged_seq, pooled_graph], dim=1)


class DualGraphCrossAttentionMoE(nn.Module):
    def __init__(
        self,
        seq_dim: int,
        graph_dim: int,
        fusion_dim: int,
        num_heads: int = 4,
        dropout: float = 0.3,
        num_experts: int = 10,
        expert_hidden: int = 256,
    ):
        super().__init__()
        self.mfg_fusion = CrossAttentionFusion(
            seq_dim=seq_dim,
            graph_dim=graph_dim,
            fusion_dim=fusion_dim,
            num_heads=num_heads,
            dropout=dropout,
            seq_gate_dropout=0.0,
        )
        self.fcorr_fusion = CrossAttentionFusion(
            seq_dim=seq_dim,
            graph_dim=graph_dim,
            fusion_dim=fusion_dim,
            num_heads=num_heads,
            dropout=dropout,
            seq_gate_dropout=0.0,
        )
        pair_dim = 2 * (fusion_dim + graph_dim)
        self.project = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.router = nn.Linear(fusion_dim, int(num_experts))
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(fusion_dim, int(expert_hidden)),
                    nn.GELU(),
                    nn.Dropout(float(dropout)),
                    nn.Linear(int(expert_hidden), 1),
                )
                for _ in range(int(num_experts))
            ]
        )
        self.last_gate_weights: Optional[torch.Tensor] = None
        self.last_expert_logits: Optional[torch.Tensor] = None

    def forward(
        self,
        seq_tokens: torch.Tensor,
        pooled_seq: torch.Tensor,
        mfg_nodes: torch.Tensor,
        mfg_mask: torch.Tensor,
        pooled_mfg: torch.Tensor,
        fcorr_nodes: torch.Tensor,
        fcorr_mask: torch.Tensor,
        pooled_fcorr: torch.Tensor,
    ) -> torch.Tensor:
        h_mfg = self.mfg_fusion(seq_tokens, pooled_seq, mfg_nodes, mfg_mask, pooled_mfg)
        h_fcorr = self.fcorr_fusion(seq_tokens, pooled_seq, fcorr_nodes, fcorr_mask, pooled_fcorr)
        h = self.project(torch.cat([h_mfg, h_fcorr], dim=1))
        gate_weights = torch.softmax(self.router(h), dim=1)
        expert_logits = torch.cat([expert(h) for expert in self.experts], dim=1)
        self.last_gate_weights = gate_weights.detach()
        self.last_expert_logits = expert_logits.detach()
        return (gate_weights * expert_logits).sum(dim=1)


class DualGraphFusionHead(nn.Module):
    def __init__(
        self,
        seq_dim: int,
        graph_dim: int,
        fusion_type: str = "concat",
        fusion_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.3,
        mlp_hidden: int = 128,
        mlp_layers: int = 1,
        layernorm: bool = False,
        seq_gate_dropout: float = 0.0,
    ):
        super().__init__()
        self.fusion_type = str(fusion_type)
        if self.fusion_type not in {"concat", "cross_attn"}:
            raise ValueError(f"Unsupported dual graph fusion_type: {self.fusion_type}")

        self.mfg_cross = None
        self.fcorr_cross = None
        if self.fusion_type == "cross_attn":
            self.mfg_cross = CrossAttentionFusion(
                seq_dim=seq_dim,
                graph_dim=graph_dim,
                fusion_dim=int(fusion_dim),
                num_heads=int(num_heads),
                dropout=float(dropout),
                seq_gate_dropout=float(seq_gate_dropout),
            )
            self.fcorr_cross = CrossAttentionFusion(
                seq_dim=seq_dim,
                graph_dim=graph_dim,
                fusion_dim=int(fusion_dim),
                num_heads=int(num_heads),
                dropout=float(dropout),
                seq_gate_dropout=float(seq_gate_dropout),
            )
            in_dim = 2 * (int(fusion_dim) + graph_dim)
        else:
            in_dim = seq_dim + 2 * graph_dim

        layers_list: List[nn.Module] = []
        if layernorm:
            layers_list.append(nn.LayerNorm(in_dim))
        if int(mlp_layers) == 1:
            layers_list.extend(
                [
                    nn.Linear(in_dim, int(mlp_hidden)),
                    nn.ReLU(),
                    nn.Dropout(float(dropout)),
                    nn.Linear(int(mlp_hidden), 1),
                ]
            )
        else:
            layers_list.extend(
                [
                    nn.Linear(in_dim, int(mlp_hidden)),
                    nn.ReLU(),
                    nn.Dropout(float(dropout)),
                    nn.Linear(int(mlp_hidden), int(mlp_hidden)),
                    nn.ReLU(),
                    nn.Dropout(float(dropout)),
                    nn.Linear(int(mlp_hidden), 1),
                ]
            )
        self.head = nn.Sequential(*layers_list)

    def forward(
        self,
        seq_tokens: torch.Tensor,
        pooled_seq: torch.Tensor,
        mfg_nodes: torch.Tensor,
        mfg_mask: torch.Tensor,
        pooled_mfg: torch.Tensor,
        fcorr_nodes: torch.Tensor,
        fcorr_mask: torch.Tensor,
        pooled_fcorr: torch.Tensor,
    ) -> torch.Tensor:
        if self.fusion_type == "cross_attn":
            h_mfg = self.mfg_cross(seq_tokens, pooled_seq, mfg_nodes, mfg_mask, pooled_mfg)
            h_fcorr = self.fcorr_cross(seq_tokens, pooled_seq, fcorr_nodes, fcorr_mask, pooled_fcorr)
            h = torch.cat([h_mfg, h_fcorr], dim=1)
        else:
            h = torch.cat([pooled_seq, pooled_mfg, pooled_fcorr], dim=1)
        return self.head(h).squeeze(-1)


class FusionModel(nn.Module):
    def __init__(
        self,
        lstm_input_dim: int = 1568,
        lstm_d_model: int = 128,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        seq_model: str = "lstm",
        tr_n_heads: int = 4,
        tr_ff_mult: int = 4,
        tr_max_len: int = 128,
        gnn_in_dim: int = 6,
        gnn_hidden: int = 32,
        gnn_layers: int = 2,
        gnn_heads: int = 2,
        edge_weight_norm: str = "log1p",
        edge_weight_clip_max: float = 0.0,
        gnn_post_pool_mlp: bool = False,
        sage_use_edge_weight: bool = False,
        sage_adaptive_edge_gate: bool = False,
        edge_gate_hidden: int = 32,
        edge_gate_input: str = "x_src_x_dst_w",
        edge_gate_mode: str = "mul",
        tower_mode: str = "fusion",
        fusion_type: str = "concat",
        fusion_attn_heads: int = 4,
        fusion_attn_dim: int = 128,
        fusion_attn_dropout: float = 0.3,
        fusion_seq_gate_dropout: float = 0.0,
        fusion_mlp_layers: int = 1,
        fusion_layernorm: bool = False,
        mlp_hidden: int = 128,
        dropout: float = 0.3,
        gnn_type: str = "gat",
        num_experts: int = 10,
        expert_hidden: int = 256,
    ):
        super().__init__()
        self.tower_mode = str(tower_mode)
        if self.tower_mode not in {"fusion", "gnn", "seq", "dual_graph_moe", "dual_gnn"}:
            raise ValueError(f"Unknown tower_mode: {self.tower_mode} (expected fusion|gnn|seq|dual_graph_moe|dual_gnn)")

        self.seq_model = str(seq_model)
        if self.seq_model not in {"lstm", "transformer"}:
            raise ValueError(f"Unknown seq_model: {self.seq_model} (expected lstm|transformer)")
        self.fusion_type = str(fusion_type)
        if self.fusion_type not in {"concat", "cross_attn"}:
            raise ValueError(f"Unknown fusion_type: {self.fusion_type} (expected concat|cross_attn)")
        if self.tower_mode not in {"fusion", "dual_graph_moe", "dual_gnn"} and self.fusion_type != "concat":
            raise ValueError("fusion_type only applies when tower_mode=fusion, dual_gnn, or dual_graph_moe")

        if self.seq_model == "transformer":
            self.seq_tower = TransformerTower(
                input_dim=lstm_input_dim,
                d_model=lstm_d_model,
                n_heads=tr_n_heads,
                layers=lstm_layers,
                ff_mult=tr_ff_mult,
                dropout=dropout,
                max_len=tr_max_len,
            )
        else:
            self.seq_tower = LSTMTower(input_dim=lstm_input_dim, d_model=lstm_d_model, hidden=lstm_hidden, layers=lstm_layers, dropout=dropout)

        self.gnn = GNNTower(
            in_dim=gnn_in_dim,
            hidden=gnn_hidden,
            layers=gnn_layers,
            heads=gnn_heads,
            dropout=dropout,
            edge_weight_norm=edge_weight_norm,
            edge_weight_clip_max=edge_weight_clip_max,
            gnn_type=gnn_type,
            post_pool_mlp=gnn_post_pool_mlp,
            sage_use_edge_weight=sage_use_edge_weight,
            sage_adaptive_edge_gate=sage_adaptive_edge_gate,
            edge_gate_hidden=edge_gate_hidden,
            edge_gate_input=edge_gate_input,
            edge_gate_mode=edge_gate_mode,
        )
        self.gnn_fcorr = None
        if self.tower_mode in {"dual_graph_moe", "dual_gnn"}:
            self.gnn_fcorr = GNNTower(
                in_dim=gnn_in_dim,
                hidden=gnn_hidden,
                layers=gnn_layers,
                heads=gnn_heads,
                dropout=dropout,
                edge_weight_norm=edge_weight_norm,
                edge_weight_clip_max=edge_weight_clip_max,
                gnn_type=gnn_type,
                post_pool_mlp=gnn_post_pool_mlp,
                sage_use_edge_weight=sage_use_edge_weight,
                sage_adaptive_edge_gate=sage_adaptive_edge_gate,
                edge_gate_hidden=edge_gate_hidden,
                edge_gate_input=edge_gate_input,
                edge_gate_mode=edge_gate_mode,
            )

        self.cross_fusion = None
        self.dual_graph_moe = None
        self.dual_graph_head = None
        if self.tower_mode == "gnn":
            in_dim = self.gnn.out_dim
        elif self.tower_mode == "seq":
            in_dim = self.seq_tower.out_dim
        elif self.tower_mode == "dual_graph_moe":
            in_dim = int(fusion_attn_dim)
            self.dual_graph_moe = DualGraphCrossAttentionMoE(
                seq_dim=self.seq_tower.out_dim,
                graph_dim=self.gnn.out_dim,
                fusion_dim=int(fusion_attn_dim),
                num_heads=int(fusion_attn_heads),
                dropout=float(fusion_attn_dropout),
                num_experts=int(num_experts),
                expert_hidden=int(expert_hidden),
            )
        elif self.tower_mode == "dual_gnn":
            in_dim = None
            self.dual_graph_head = DualGraphFusionHead(
                seq_dim=self.seq_tower.out_dim,
                graph_dim=self.gnn.out_dim,
                fusion_type=self.fusion_type,
                fusion_dim=int(fusion_attn_dim),
                num_heads=int(fusion_attn_heads),
                dropout=float(fusion_attn_dropout),
                mlp_hidden=int(mlp_hidden),
                mlp_layers=int(fusion_mlp_layers),
                layernorm=bool(fusion_layernorm),
                seq_gate_dropout=float(fusion_seq_gate_dropout),
            )
        elif self.fusion_type == "cross_attn":
            in_dim = int(fusion_attn_dim) + self.gnn.out_dim
            self.cross_fusion = CrossAttentionFusion(
                seq_dim=self.seq_tower.out_dim,
                graph_dim=self.gnn.out_dim,
                fusion_dim=int(fusion_attn_dim),
                num_heads=int(fusion_attn_heads),
                dropout=float(fusion_attn_dropout),
                seq_gate_dropout=float(fusion_seq_gate_dropout),
            )
        else:
            in_dim = self.seq_tower.out_dim + self.gnn.out_dim

        fusion_mlp_layers = int(fusion_mlp_layers)
        if fusion_mlp_layers not in {1, 2}:
            raise ValueError(f"fusion_mlp_layers must be 1 or 2, got {fusion_mlp_layers}")

        if in_dim is not None:
            layers_list: List[nn.Module] = []
            if fusion_layernorm:
                layers_list.append(nn.LayerNorm(in_dim))

            if fusion_mlp_layers == 1:
                layers_list.extend(
                    [
                        nn.Linear(in_dim, mlp_hidden),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        nn.Linear(mlp_hidden, 1),
                    ]
                )
            else:
                layers_list.extend(
                    [
                        nn.Linear(in_dim, mlp_hidden),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        nn.Linear(mlp_hidden, mlp_hidden),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        nn.Linear(mlp_hidden, 1),
                    ]
                )
            self.mlp = nn.Sequential(*layers_list)
        else:
            self.mlp = None

    def edge_gate_l1_term(self) -> Optional[torch.Tensor]:
        gate_terms = []
        t1 = self.gnn.edge_gate_l1_term()
        if t1 is not None:
            gate_terms.append(t1)
        if self.gnn_fcorr is not None:
            t2 = self.gnn_fcorr.edge_gate_l1_term()
            if t2 is not None:
                gate_terms.append(t2)
        if not gate_terms:
            return None
        return torch.stack(gate_terms).mean()

    def forward(self, data) -> torch.Tensor:
        if self.tower_mode == "gnn":
            h = self.gnn(data)
            logit = self.mlp(h).squeeze(-1)
            return logit
        elif self.tower_mode == "seq":
            h = self.seq_tower(data.seq)
            logit = self.mlp(h).squeeze(-1)
            return logit
        elif self.tower_mode == "dual_graph_moe":
            data_mfg = data["mfg"]
            data_fcorr = data["fcorr"]
            seq_tokens, pooled_seq = self.seq_tower(data_mfg.seq, return_tokens=True)
            mfg_nodes, mfg_mask, h_mfg = self.gnn(data_mfg, return_nodes=True)
            fcorr_nodes, fcorr_mask, h_fcorr = self.gnn_fcorr(data_fcorr, return_nodes=True)
            return self.dual_graph_moe(
                seq_tokens,
                pooled_seq,
                mfg_nodes,
                mfg_mask,
                h_mfg,
                fcorr_nodes,
                fcorr_mask,
                h_fcorr,
            )
        elif self.tower_mode == "dual_gnn":
            data_mfg = data["mfg"]
            data_fcorr = data["fcorr"]
            seq_tokens, pooled_seq = self.seq_tower(data_mfg.seq, return_tokens=True)
            mfg_nodes, mfg_mask, h_mfg = self.gnn(data_mfg, return_nodes=True)
            fcorr_nodes, fcorr_mask, h_fcorr = self.gnn_fcorr(data_fcorr, return_nodes=True)
            return self.dual_graph_head(
                seq_tokens,
                pooled_seq,
                mfg_nodes,
                mfg_mask,
                h_mfg,
                fcorr_nodes,
                fcorr_mask,
                h_fcorr,
            )
        else:
            if self.fusion_type == "cross_attn":
                seq_tokens, pooled_seq = self.seq_tower(data.seq, return_tokens=True)
                graph_nodes, graph_mask, h_gnn = self.gnn(data, return_nodes=True)
                h = self.cross_fusion(seq_tokens, pooled_seq, graph_nodes, graph_mask, h_gnn)
            else:
                h_seq = self.seq_tower(data.seq)
                h_gnn = self.gnn(data)
                h = torch.cat([h_seq, h_gnn], dim=1)

            logit = self.mlp(h).squeeze(-1)
            return logit
def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find threshold maximizing balanced accuracy on validation set.

    Tie-breaker: prefer larger threshold.

    y_prob should be P(y==1) = P(non-essential).
    """
    best_t = 0.5
    best_bacc = -1.0

    for t in np.arange(0.01, 0.99 + 1e-9, 0.01):
        y_pred = (y_prob >= t).astype(int)
        bacc = balanced_accuracy_score(y_true, y_pred)
        if (bacc > best_bacc) or (bacc == best_bacc and t > best_t):
            best_bacc = float(bacc)
            best_t = float(t)

    return best_t


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    try:
        out["auc"] = roc_auc_score(y_true, y_prob)
    except Exception:
        out["auc"] = float("nan")
    return out


def pairwise_ranking_loss(logits: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """Soft pairwise ranking loss within a minibatch.

    y_true is expected to be in {0,1}, where 1 = positive class (non-essential).

    Loss = mean( softplus(-(logit_pos - logit_neg)) ) over all pos-neg pairs.
    If a batch has no pos or no neg, returns 0.
    """

    y_true = y_true.view(-1)
    logits = logits.view(-1)

    pos = logits[y_true > 0.5]
    neg = logits[y_true <= 0.5]

    if pos.numel() == 0 or neg.numel() == 0:
        return logits.new_zeros(())

    # (P, N): pos - neg
    diff = pos.view(-1, 1) - neg.view(1, -1)
    return F.softplus(-diff).mean()


def _set_dropout_train_only(module: nn.Module):
    for m in module.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.FeatureAlphaDropout)):
            m.train()


@torch.no_grad()
def predict_mc_dropout(
    model: nn.Module,
    loader,
    device: torch.device,
    threshold: float = 0.5,
    mc_samples: int = 20,
):
    model.eval()
    _set_dropout_train_only(model)

    gene_ids: List[str] = []
    sample_indices: List[int] = []
    y_true: List[float] = []
    probs_all: List[np.ndarray] = []

    for batch in loader:
        batch = _move_batch_to_device(batch, device)
        mc_probs = []
        for _ in range(int(mc_samples)):
            logits = model(batch)
            mc_probs.append(sigmoid_np(logits.detach().cpu().numpy()))
        mc_probs_np = np.stack(mc_probs, axis=0)
        probs_all.append(mc_probs_np)
        y_true.append(_batch_targets(batch).detach().cpu().numpy())
        gene_ids.extend(_batch_gene_ids(batch))
        sample_indices.extend(_batch_sample_indices(batch))

    probs_cat = np.concatenate(probs_all, axis=1)
    y_true_np = np.concatenate(y_true, axis=0).astype(int)
    sample_idx_np = np.array(sample_indices, dtype=int)
    prob_mean = probs_cat.mean(axis=0)
    prob_std = probs_cat.std(axis=0)
    eps = 1e-8
    entropy = -(prob_mean * np.log(prob_mean + eps) + (1.0 - prob_mean) * np.log(1.0 - prob_mean + eps))
    y_pred = (prob_mean >= threshold).astype(int)
    aux = {
        "mc_prob_std": prob_std,
        "mc_entropy": entropy,
        "mc_samples": int(mc_samples),
    }
    model.eval()
    return gene_ids, y_true_np, y_pred, prob_mean, sample_idx_np, aux


def _move_batch_to_device(batch, device: torch.device):
    if isinstance(batch, dict):
        out = dict(batch)
        out["mfg"] = batch["mfg"].to(device)
        out["fcorr"] = batch["fcorr"].to(device)
        out["y"] = batch["y"].to(device)
        return out
    return batch.to(device)


def _batch_targets(batch) -> torch.Tensor:
    return batch["y"] if isinstance(batch, dict) else batch.y


def _batch_gene_ids(batch) -> List[str]:
    return list(batch["gene_id"]) if isinstance(batch, dict) else list(batch.gene_id)




def _batch_sample_indices(batch) -> List[int]:
    if isinstance(batch, dict):
        data = batch.get("mfg")
        if data is None:
            return []
        return [int(v) for v in list(data.sample_idx)]
    return [int(v) for v in list(batch.sample_idx)]




def _batch_num_graphs(batch) -> int:
    return int(batch["num_graphs"]) if isinstance(batch, dict) else int(batch.num_graphs)
def train_one_epoch(
    model: nn.Module,
    loader,
    opt: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    loss_type: str = "bce",
    pairwise_weight: float = 0.0,
    edge_gate_l1: float = 0.0,
) -> float:
    model.train()
    total_loss = 0.0
    n = 0

    loss_type = str(loss_type)
    if loss_type not in {"bce", "bce_pairwise"}:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    for batch in loader:
        batch = _move_batch_to_device(batch, device)
        y_true = _batch_targets(batch)
        opt.zero_grad()
        logits = model(batch)

        bce = criterion(logits, y_true)
        if loss_type == "bce_pairwise":
            pw = pairwise_ranking_loss(logits, y_true)
            loss = bce + float(pairwise_weight) * pw
        else:
            loss = bce

        if edge_gate_l1 > 0:
            gate_reg = getattr(model, "edge_gate_l1_term", lambda: None)()
            if gate_reg is not None:
                loss = loss + float(edge_gate_l1) * gate_reg

        loss.backward()
        opt.step()

        bs = _batch_num_graphs(batch)
        total_loss += float(loss.item()) * bs
        n += bs

    return total_loss / max(n, 1)


@torch.no_grad()
def eval_auc(model: nn.Module, loader, device: torch.device) -> float:
    _, y_true, logits, _ = predict_logits(model, loader, device)
    prob = sigmoid_np(logits)
    try:
        return float(roc_auc_score(y_true, prob))
    except Exception:
        return float("nan")

def predict_logits(model: nn.Module, loader, device: torch.device) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Return gene_ids, y_true, logits (before sigmoid), sample_indices."""
    model.eval()
    gene_ids: List[str] = []
    sample_indices: List[int] = []
    y_true: List[float] = []
    logits_all: List[float] = []

    for batch in loader:
        batch = _move_batch_to_device(batch, device)
        logits = model(batch)
        logits_all.append(logits.detach().cpu().numpy())
        y_true.append(_batch_targets(batch).detach().cpu().numpy())
        gene_ids.extend(_batch_gene_ids(batch))
        sample_indices.extend(_batch_sample_indices(batch))

    logits_np = np.concatenate(logits_all, axis=0)
    y_true_np = np.concatenate(y_true, axis=0).astype(int)
    sample_idx_np = np.array(sample_indices, dtype=int)
    return gene_ids, y_true_np, logits_np, sample_idx_np


@torch.no_grad()
def predict(
    model: nn.Module,
    loader,
    device: torch.device,
    threshold: float = 0.5,
    return_aux: bool = False,
):
    model.eval()
    gene_ids: List[str] = []
    sample_indices: List[int] = []
    y_true: List[float] = []
    logits_all: List[float] = []
    gate_all: List[np.ndarray] = []
    expert_all: List[np.ndarray] = []

    for batch in loader:
        batch = _move_batch_to_device(batch, device)
        logits = model(batch)
        logits_all.append(logits.detach().cpu().numpy())
        y_true.append(_batch_targets(batch).detach().cpu().numpy())
        gene_ids.extend(_batch_gene_ids(batch))
        sample_indices.extend(_batch_sample_indices(batch))

        if return_aux and isinstance(batch, dict) and getattr(model, "dual_graph_moe", None) is not None:
            gate = getattr(model.dual_graph_moe, "last_gate_weights", None)
            expert = getattr(model.dual_graph_moe, "last_expert_logits", None)
            if gate is not None:
                gate_all.append(gate.detach().cpu().numpy())
            if expert is not None:
                expert_all.append(expert.detach().cpu().numpy())

    logits_np = np.concatenate(logits_all, axis=0)
    y_true_np = np.concatenate(y_true, axis=0).astype(int)
    sample_idx_np = np.array(sample_indices, dtype=int)

    prob_nonessential = sigmoid_np(logits_np)
    y_pred = (prob_nonessential >= threshold).astype(int)

    if not return_aux:
        return gene_ids, y_true_np, y_pred, prob_nonessential, sample_idx_np

    aux = {}
    if gate_all:
        aux["gate_weights"] = np.concatenate(gate_all, axis=0)
    if expert_all:
        aux["expert_logits"] = np.concatenate(expert_all, axis=0)
    return gene_ids, y_true_np, y_pred, prob_nonessential, sample_idx_np, aux


def train_one_model(
    *,
    seed: int,
    tr_ex: List[GeneExample],
    val_ex: List[GeneExample],
    test_ex: List[GeneExample],
    test_sample_ex: Optional[List[GeneExample]],
    args: argparse.Namespace,
    device: torch.device,
    return_val: bool = False,
) -> Tuple[
    float,
    Dict[str, float],
    List[Dict[str, object]],
    List[Dict[str, object]],
    Optional[Tuple[np.ndarray, np.ndarray, List[str]]],
]:
    """Train one model for a fold.

    Returns:
      best_thr, test_metrics, test_pred_rows, test_sample_pred_rows,
      and optionally (y_val_true, y_val_prob, val_gene_ids) if return_val=True.

    Early stopping/model selection is based on validation AUC.
    Threshold selection is done on validation probabilities using the selected checkpoint.
    """
    set_seed(seed)

    seq_norm = None
    if args.seq_norm == "zscore":
        seq_norm = compute_seq_norm_stats(tr_ex)

    use_relations = args.gnn_type == "rgcn"
    gnn_in_dim = 2 if args.node_features == "basic" else 6

    if str(args.tower_mode) == "seq":
        train_ds = GeneSeqDataset(examples=tr_ex, seq_norm=seq_norm)
        test_ds = GeneSeqDataset(examples=test_ex, seq_norm=seq_norm)
        train_loader = PyGDataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        test_loader = PyGDataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
        if val_ex:
            val_ds = GeneSeqDataset(examples=val_ex, seq_norm=seq_norm)
            val_loader = PyGDataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        else:
            val_loader = None
    elif str(args.tower_mode) in {"dual_graph_moe", "dual_gnn"}:
        tmp_mfg_for_xstats = GeneKoGraphDataset(
            examples=tr_ex,
            model_json_path=args.model_json,
            cache_dir=args.cache_dir,
            topk=args.topk,
            node_features=args.node_features,
            use_relations=use_relations,
            seq_norm=seq_norm,
            x_norm=None,
            edge_weight_source="mfg",
            flux_corr_metric=args.flux_corr_metric,
            flux_corr_topk=args.flux_corr_topk,
            flux_corr_eps=args.flux_corr_eps,
        )
        tmp_fcorr_for_xstats = GeneKoGraphDataset(
            examples=tr_ex,
            model_json_path=args.model_json,
            cache_dir=args.cache_dir,
            topk=args.topk,
            node_features=args.node_features,
            use_relations=use_relations,
            seq_norm=seq_norm,
            x_norm=None,
            edge_weight_source="flux_corr",
            flux_corr_metric=args.flux_corr_metric,
            flux_corr_topk=args.flux_corr_topk,
            flux_corr_eps=args.flux_corr_eps,
        )

        x_norm_mfg = None
        x_norm_fcorr = None
        if args.x_norm == "zscore":
            x_norm_mfg = compute_x_norm_stats(tmp_mfg_for_xstats, tr_ex, max_genes=int(args.x_norm_max_genes))
            x_norm_fcorr = compute_x_norm_stats(tmp_fcorr_for_xstats, tr_ex, max_genes=int(args.x_norm_max_genes))

        train_ds = DualGraphDataset(
            examples=tr_ex,
            model_json_path=args.model_json,
            cache_dir=args.cache_dir,
            topk=args.topk,
            node_features=args.node_features,
            use_relations=use_relations,
            seq_norm=seq_norm,
            x_norm_mfg=x_norm_mfg,
            x_norm_fcorr=x_norm_fcorr,
            flux_corr_metric=args.flux_corr_metric,
            flux_corr_topk=args.flux_corr_topk,
            flux_corr_eps=args.flux_corr_eps,
        )
        test_ds = DualGraphDataset(
            examples=test_ex,
            model_json_path=args.model_json,
            cache_dir=args.cache_dir,
            topk=args.topk,
            node_features=args.node_features,
            use_relations=use_relations,
            seq_norm=seq_norm,
            x_norm_mfg=x_norm_mfg,
            x_norm_fcorr=x_norm_fcorr,
            flux_corr_metric=args.flux_corr_metric,
            flux_corr_topk=args.flux_corr_topk,
            flux_corr_eps=args.flux_corr_eps,
        )
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_dual_graph_batch)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_dual_graph_batch)
        if val_ex:
            val_ds = DualGraphDataset(
                examples=val_ex,
                model_json_path=args.model_json,
                cache_dir=args.cache_dir,
                topk=args.topk,
                node_features=args.node_features,
                use_relations=use_relations,
                seq_norm=seq_norm,
                x_norm_mfg=x_norm_mfg,
                x_norm_fcorr=x_norm_fcorr,
                flux_corr_metric=args.flux_corr_metric,
                flux_corr_topk=args.flux_corr_topk,
                flux_corr_eps=args.flux_corr_eps,
            )
            val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_dual_graph_batch)
        else:
            val_loader = None
    else:
        tmp_ds_for_xstats = GeneKoGraphDataset(
            examples=tr_ex,
            model_json_path=args.model_json,
            cache_dir=args.cache_dir,
            topk=args.topk,
            node_features=args.node_features,
            use_relations=use_relations,
            seq_norm=seq_norm,
            x_norm=None,
            edge_weight_source=args.edge_weight_source,
            flux_corr_metric=args.flux_corr_metric,
            flux_corr_topk=args.flux_corr_topk,
            flux_corr_eps=args.flux_corr_eps,
        )

        x_norm = None
        if args.x_norm == "zscore":
            x_norm = compute_x_norm_stats(tmp_ds_for_xstats, tr_ex, max_genes=int(args.x_norm_max_genes))

        train_ds = GeneKoGraphDataset(
            examples=tr_ex,
            model_json_path=args.model_json,
            cache_dir=args.cache_dir,
            topk=args.topk,
            node_features=args.node_features,
            use_relations=use_relations,
            seq_norm=seq_norm,
            x_norm=x_norm,
            edge_weight_source=args.edge_weight_source,
            flux_corr_metric=args.flux_corr_metric,
            flux_corr_topk=args.flux_corr_topk,
            flux_corr_eps=args.flux_corr_eps,
        )
        test_ds = GeneKoGraphDataset(
            examples=test_ex,
            model_json_path=args.model_json,
            cache_dir=args.cache_dir,
            topk=args.topk,
            node_features=args.node_features,
            use_relations=use_relations,
            seq_norm=seq_norm,
            x_norm=x_norm,
            edge_weight_source=args.edge_weight_source,
            flux_corr_metric=args.flux_corr_metric,
            flux_corr_topk=args.flux_corr_topk,
            flux_corr_eps=args.flux_corr_eps,
        )

        train_loader = PyGDataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        test_loader = PyGDataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

        if val_ex:
            val_ds = GeneKoGraphDataset(
                examples=val_ex,
                model_json_path=args.model_json,
                cache_dir=args.cache_dir,
                topk=args.topk,
                node_features=args.node_features,
                use_relations=use_relations,
                seq_norm=seq_norm,
                x_norm=x_norm,
                edge_weight_source=args.edge_weight_source,
                flux_corr_metric=args.flux_corr_metric,
                flux_corr_topk=args.flux_corr_topk,
                flux_corr_eps=args.flux_corr_eps,
            )
            val_loader = PyGDataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        else:
            val_loader = None

    sample_test_loader = None
    if test_sample_ex:
        if str(args.tower_mode) == "seq":
            sample_test_ds = GeneSeqDataset(examples=test_sample_ex, seq_norm=seq_norm)
            sample_test_loader = PyGDataLoader(sample_test_ds, batch_size=args.batch_size, shuffle=False)
        elif str(args.tower_mode) in {"dual_graph_moe", "dual_gnn"}:
            sample_test_ds = DualGraphDataset(
                examples=test_sample_ex,
                model_json_path=args.model_json,
                cache_dir=args.cache_dir,
                topk=args.topk,
                node_features=args.node_features,
                use_relations=use_relations,
                seq_norm=seq_norm,
                x_norm_mfg=x_norm_mfg,
                x_norm_fcorr=x_norm_fcorr,
                flux_corr_metric=args.flux_corr_metric,
                flux_corr_topk=args.flux_corr_topk,
                flux_corr_eps=args.flux_corr_eps,
            )
            sample_test_loader = DataLoader(sample_test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_dual_graph_batch)
        else:
            sample_test_ds = GeneKoGraphDataset(
                examples=test_sample_ex,
                model_json_path=args.model_json,
                cache_dir=args.cache_dir,
                topk=args.topk,
                node_features=args.node_features,
                use_relations=use_relations,
                seq_norm=seq_norm,
                x_norm=x_norm,
                edge_weight_source=args.edge_weight_source,
                flux_corr_metric=args.flux_corr_metric,
                flux_corr_topk=args.flux_corr_topk,
                flux_corr_eps=args.flux_corr_eps,
            )
            sample_test_loader = PyGDataLoader(sample_test_ds, batch_size=args.batch_size, shuffle=False)

    model = FusionModel(
        lstm_input_dim=tr_ex[0].seq.shape[1],
        lstm_d_model=args.lstm_d_model,
        lstm_hidden=args.lstm_hidden,
        lstm_layers=args.lstm_layers,
        seq_model=str(args.seq_model),
        tr_n_heads=int(args.tr_n_heads),
        tr_ff_mult=int(args.tr_ff_mult),
        tr_max_len=int(args.tr_max_len),
        gnn_in_dim=gnn_in_dim,
        gnn_hidden=args.gnn_hidden,
        gnn_layers=args.gnn_layers,
        gnn_heads=args.gnn_heads,
        edge_weight_norm=args.edge_weight_norm,
        edge_weight_clip_max=args.edge_weight_clip_max,
        gnn_post_pool_mlp=bool(args.gnn_post_pool_mlp),
        sage_use_edge_weight=bool(args.sage_use_edge_weight),
        sage_adaptive_edge_gate=bool(args.sage_adaptive_edge_gate),
        edge_gate_hidden=int(args.edge_gate_hidden),
        edge_gate_input=str(args.edge_gate_input),
        edge_gate_mode=str(args.edge_gate_mode),
        tower_mode=str(args.tower_mode),
        fusion_mlp_layers=int(args.fusion_mlp_layers),
        fusion_layernorm=bool(args.fusion_layernorm),
        fusion_type=str(args.fusion_type),
        fusion_attn_heads=int(args.fusion_attn_heads),
        fusion_attn_dim=int(args.fusion_attn_dim),
        fusion_attn_dropout=float(args.fusion_attn_dropout),
        fusion_seq_gate_dropout=float(args.fusion_seq_gate_dropout),
        mlp_hidden=args.mlp_hidden,
        dropout=args.dropout,
        gnn_type=args.gnn_type,
        num_experts=int(args.num_experts),
        expert_hidden=int(args.expert_hidden),
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if args.pos_weight and args.pos_weight > 0:
        pos_weight = torch.tensor([float(args.pos_weight)], device=device, dtype=torch.float32)
    else:
        n_pos = int(sum(ex.y == 1 for ex in tr_ex))
        n_neg = int(sum(ex.y == 0 for ex in tr_ex))
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device, dtype=torch.float32)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_state = None
    best_val_auc = -1.0
    patience_left = int(args.early_stop_patience) if args.early_stop_patience else 0

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(
            model,
            train_loader,
            opt,
            criterion,
            device,
            loss_type=str(args.loss),
            pairwise_weight=float(args.pairwise_weight),
            edge_gate_l1=float(args.edge_gate_l1),
        )

        do_log = epoch == 1 or epoch % 10 == 0 or epoch == args.epochs

        if val_loader is not None:
            val_auc = eval_auc(model, val_loader, device)
            if do_log:
                print(f"  seed={seed} epoch {epoch:3d}/{args.epochs}  loss={loss:.4f}  val_auc={val_auc:.4f}")

            improved = (not np.isnan(val_auc)) and (val_auc > best_val_auc + 1e-9)
            if improved:
                best_val_auc = float(val_auc)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if patience_left:
                    patience_left = int(args.early_stop_patience)
            else:
                if patience_left:
                    patience_left -= 1
                    if patience_left <= 0:
                        print(f"  seed={seed} early stop at epoch {epoch} (best val_auc={best_val_auc:.4f})")
                        break
        else:
            if do_log:
                print(f"  seed={seed} epoch {epoch:3d}/{args.epochs}  loss={loss:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    val_out = None
    if val_loader is not None:
        val_gene_ids, y_val_true, y_val_logits, _ = predict_logits(model, val_loader, device)
        y_val_prob = sigmoid_np(y_val_logits)
        best_t = find_best_threshold(y_val_true, y_val_prob)
        if return_val:
            val_out = (y_val_true, y_val_prob, val_gene_ids)
    else:
        best_t = 0.5

    if str(args.tower_mode) == "dual_graph_moe":
        genes_te, y_true, y_pred, y_prob, _, aux = predict(model, test_loader, device, threshold=best_t, return_aux=True)
    elif str(args.tower_mode) == "dual_gnn" and int(getattr(args, "mc_dropout_samples", 0)) > 0:
        genes_te, y_true, y_pred, y_prob, _, aux = predict_mc_dropout(
            model,
            test_loader,
            device,
            threshold=best_t,
            mc_samples=int(args.mc_dropout_samples),
        )
    else:
        genes_te, y_true, y_pred, y_prob, _ = predict(model, test_loader, device, threshold=best_t)
        aux = {}
    m = compute_metrics(y_true, y_pred, y_prob)

    pred_rows = []
    sample_pred_rows = []
    gate_weights = aux.get("gate_weights")
    expert_logits = aux.get("expert_logits")
    mc_prob_std = aux.get("mc_prob_std")
    mc_entropy = aux.get("mc_entropy")

    for i, (g, yt, yp, p) in enumerate(zip(genes_te, y_true, y_pred, y_prob)):
        row = {
            "gene_id": g,
            "true_label": int(yt),
            "prediction": int(yp),
            "probability": float(p),
        }
        if gate_weights is not None and i < gate_weights.shape[0]:
            for j in range(gate_weights.shape[1]):
                row[f"gate_{j + 1}"] = float(gate_weights[i, j])
        if expert_logits is not None and i < expert_logits.shape[0]:
            for j in range(expert_logits.shape[1]):
                row[f"expert_logit_{j + 1}"] = float(expert_logits[i, j])
        if mc_prob_std is not None and i < len(mc_prob_std):
            row["mc_prob_std"] = float(mc_prob_std[i])
        if mc_entropy is not None and i < len(mc_entropy):
            row["mc_entropy"] = float(mc_entropy[i])
        pred_rows.append(row)

    if sample_test_loader is not None:
        if str(args.tower_mode) == "dual_graph_moe":
            sample_genes_te, sample_y_true, sample_y_pred, sample_y_prob, sample_indices, _ = predict(
                model,
                sample_test_loader,
                device,
                threshold=best_t,
                return_aux=True,
            )
        elif str(args.tower_mode) == "dual_gnn" and int(getattr(args, "mc_dropout_samples", 0)) > 0:
            sample_genes_te, sample_y_true, sample_y_pred, sample_y_prob, sample_indices, _ = predict_mc_dropout(
                model,
                sample_test_loader,
                device,
                threshold=best_t,
                mc_samples=int(args.mc_dropout_samples),
            )
        else:
            sample_genes_te, sample_y_true, sample_y_pred, sample_y_prob, sample_indices = predict(
                model,
                sample_test_loader,
                device,
                threshold=best_t,
            )

        for g, sample_idx, yt, yp, p in zip(sample_genes_te, sample_indices, sample_y_true, sample_y_pred, sample_y_prob):
            sample_pred_rows.append(
                {
                    "gene_id": g,
                    "sample_idx": int(sample_idx),
                    "true_label": int(yt),
                    "prediction": int(yp),
                    "probability": float(p),
                }
            )

    return best_t, m, pred_rows, sample_pred_rows, val_out

def main():
    # Filter any stray null bytes in stdout (can break some tooling)
    sys.stdout = _NullByteFilterWriter(sys.stdout)

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data/synechocystis")
    parser.add_argument("--model_json", type=str, default="./Synechocystis sp/ecGEM_irr_enz_constraint.json")
    parser.add_argument("--essential_file", type=str, default="./Synechocystis sp/essential_genes.txt")
    parser.add_argument("--nonessential_file", type=str, default="./Synechocystis sp/non_essential_genes.txt")
    parser.add_argument("--cache_dir", type=str, default="./data/synechocystis/ko_graphs")

    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--edge_weight_source", type=str, default="mfg", choices=["mfg", "flux_corr"], help="Graph edge-weight source")
    parser.add_argument("--flux_corr_metric", type=str, default="abs_pearson", choices=["abs_pearson", "pearson", "cov"], help="Metric for flux-correlation graph construction")
    parser.add_argument("--flux_corr_topk", type=int, default=0, help="Top-k for flux-correlation sparsification (0 reuses --topk)")
    parser.add_argument("--flux_corr_eps", type=float, default=1e-6, help="Epsilon for flux-correlation std/denominator stability")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_folds", type=int, default=5)

    # model dims
    parser.add_argument("--lstm_d_model", type=int, default=128)
    parser.add_argument("--lstm_hidden", type=int, default=128)
    parser.add_argument("--lstm_layers", type=int, default=2)
    parser.add_argument("--gnn_layers", type=int, default=2)
    parser.add_argument("--gnn_hidden", type=int, default=32)
    parser.add_argument("--gnn_heads", type=int, default=2)
    parser.add_argument("--mlp_hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--gnn_type", type=str, default="gat", choices=["gat", "sage", "gcn", "rgcn"], help="GNN backend")

    # edge weight normalization for GAT/GCN
    parser.add_argument("--edge_weight_norm", type=str, default="log1p", choices=["none", "log1p", "log1p_minmax"])
    parser.add_argument("--edge_weight_clip_max", type=float, default=0.0, help="Optional clip max applied after log1p (0 disables)")

    # fold-specific normalization + node feature set
    parser.add_argument("--seq_norm", type=str, default="none", choices=["none", "zscore"], help="Fold-specific sequence normalization")
    parser.add_argument("--x_norm", type=str, default="none", choices=["none", "zscore"], help="Fold-specific node-feature normalization")
    parser.add_argument("--x_norm_max_genes", type=int, default=0, help="If >0, compute x_norm stats from first N training genes (0=all)")
    parser.add_argument("--node_features", type=str, default="extended", choices=["basic", "extended"], help="Node feature set")

    # early stopping / model selection
    parser.add_argument("--early_stop_patience", type=int, default=0, help="If >0, early stop on val AUC with this patience")

    # optional small upgrade
    parser.add_argument("--gnn_post_pool_mlp", action="store_true", help="Add 2-layer MLP after graph pooling")

    # weighted GraphSAGE
    parser.add_argument(
        "--sage_use_edge_weight",
        action="store_true",
        help="If set and --gnn_type sage, use edge_weight weighted-mean aggregation",
    )
    parser.add_argument(
        "--sage_adaptive_edge_gate",
        action="store_true",
        help="If set with weighted GraphSAGE, learn per-edge gates from [x_src, x_dst, w]",
    )
    parser.add_argument("--edge_gate_hidden", type=int, default=32, help="Hidden size for adaptive edge gate MLP")
    parser.add_argument(
        "--edge_gate_input",
        type=str,
        default="x_src_x_dst_w",
        choices=["x_src_x_dst_w"],
        help="Adaptive edge gate input form",
    )
    parser.add_argument(
        "--edge_gate_mode",
        type=str,
        default="mul",
        choices=["mul", "residual"],
        help="How learned gates modulate edge weights",
    )
    parser.add_argument("--edge_gate_l1", type=float, default=0.0, help="Optional L1-style sparsity penalty on mean gate value")

    # AUC-oriented loss
    parser.add_argument("--loss", type=str, default="bce", choices=["bce", "bce_pairwise"], help="Training loss")
    parser.add_argument("--pairwise_weight", type=float, default=0.3, help="Weight for pairwise loss term (only if --loss bce_pairwise)")

    # fusion head tweaks
    parser.add_argument("--fusion_mlp_layers", type=int, default=1, choices=[1, 2], help="Number of fusion MLP hidden layers")
    parser.add_argument("--fusion_layernorm", action="store_true", help="Apply LayerNorm after tower concatenation")
    parser.add_argument("--fusion_type", type=str, default="concat", choices=["concat", "cross_attn"], help="Fusion mode when tower_mode=fusion")
    parser.add_argument("--fusion_attn_heads", type=int, default=4, help="Cross-attention heads")
    parser.add_argument("--fusion_attn_dim", type=int, default=128, help="Shared cross-attention dimension")
    parser.add_argument("--fusion_attn_dropout", type=float, default=None, help="Cross-attention dropout (defaults to --dropout)")
    parser.add_argument("--fusion_seq_gate_dropout", type=float, default=0.0, help="Dropout applied after gated sequence merge")
    parser.add_argument("--num_experts", type=int, default=10, help="Number of MoE experts for dual_graph_moe mode")
    parser.add_argument("--expert_hidden", type=int, default=256, help="Hidden size for each MoE expert MLP")
    parser.add_argument("--mc_dropout_samples", type=int, default=0, help="If >0 in dual_gnn mode, run Monte Carlo dropout with this many stochastic passes at test time")

    # run mode
    parser.add_argument("--tower_mode", type=str, default="fusion", choices=["fusion", "gnn", "seq", "dual_graph_moe", "dual_gnn"], help="Which tower(s) to use")

    # sequence tower backend
    parser.add_argument("--seq_model", type=str, default="lstm", choices=["lstm", "transformer"], help="Sequence tower model")
    parser.add_argument("--tr_n_heads", type=int, default=4, help="Transformer heads")
    parser.add_argument("--tr_ff_mult", type=int, default=4, help="Transformer FFN multiplier")
    parser.add_argument("--tr_max_len", type=int, default=128, help="Transformer max sequence length")

    # optional ensemble over seeds per fold
    parser.add_argument("--ensemble_size", type=int, default=1, help="Train N seeds per fold and average probabilities")

    # output naming
    parser.add_argument("--run_tag", type=str, default="", help="Optional tag appended to output CSV filenames")
    parser.add_argument("--out_dir", type=str, default="Synechocystis sp", help="Output directory for CSVs")

    # class imbalance handling (BCE pos_weight for class=1)
    parser.add_argument("--pos_weight", type=float, default=0.0, help="If >0, override BCE pos_weight (e.g. 1.0 disables reweighting)")

    # threshold selection on validation split
    parser.add_argument("--val_frac", type=float, default=0.2, help="Fraction of training genes used for validation threshold selection")

    args = parser.parse_args()

    if args.sage_adaptive_edge_gate:
        if args.gnn_type != "sage":
            raise ValueError("--sage_adaptive_edge_gate only applies when --gnn_type sage")
        if not args.sage_use_edge_weight:
            raise ValueError("--sage_adaptive_edge_gate requires --sage_use_edge_weight")
    if args.fusion_attn_dropout is None:
        args.fusion_attn_dropout = float(args.dropout)
    if args.tower_mode == "dual_graph_moe":
        args.fusion_type = "cross_attn"
    if args.tower_mode not in {"fusion", "dual_graph_moe", "dual_gnn"} and str(args.fusion_type) != "concat":
        raise ValueError("--fusion_type cross_attn only applies when --tower_mode fusion, dual_gnn, or dual_graph_moe")

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    labels = load_gene_labels(args.essential_file, args.nonessential_file)
    X_all, z_all = load_flux_npz(args.data_dir)
    seq_by_gene = group_sequences_by_gene(X_all, z_all)

    gene_ids = sorted(seq_by_gene.keys())
    y = np.array([labels[g] for g in gene_ids], dtype=int)

    examples_all = [GeneExample(gene_id=g, y=int(labels[g]), seq=seq_by_gene[g]) for g in gene_ids]

    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)

    metrics_rows = []
    pred_rows = []
    sample_pred_rows = []

    ensure_dir(os.path.join(args.out_dir))

    for fold, (train_idx, test_idx) in enumerate(skf.split(gene_ids, y), start=1):
        print(f"\n{'='*60}\nFold {fold}/{args.n_folds}\n{'='*60}")

        train_ex = [examples_all[i] for i in train_idx]
        test_ex = [examples_all[i] for i in test_idx]
        test_sample_ex = [
            GeneExample(
                gene_id=gene_id,
                y=int(labels[gene_id]),
                seq=seq_by_gene[gene_id][sample_idx:sample_idx + 1].copy(),
                sample_idx=sample_idx,
                cache_id=f"{gene_id}__sample{sample_idx:04d}",
            )
            for gene_id in [gene_ids[i] for i in test_idx]
            for sample_idx in range(int(seq_by_gene[gene_id].shape[0]))
        ]

        # Create a validation split from the training genes for threshold selection / early stopping
        train_y = np.array([ex.y for ex in train_ex], dtype=int)
        if args.val_frac and args.val_frac > 0 and len(train_ex) > 10:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=float(args.val_frac), random_state=args.seed)
            tr_sub_idx, val_idx = next(sss.split(np.zeros_like(train_y), train_y))
            tr_ex = [train_ex[i] for i in tr_sub_idx]
            val_ex = [train_ex[i] for i in val_idx]
        else:
            tr_ex = train_ex
            val_ex = []

        # Ensemble: train multiple seeds per fold, average probabilities for thresholding/eval
        ens_n = max(int(args.ensemble_size), 1)
        seeds = [int(args.seed) + 1000 * (fold - 1) + i for i in range(ens_n)]

        fold_val_probs = []
        fold_val_true = None
        fold_test_gene_probs = []
        fold_test_gene_true = None
        fold_test_genes = None
        fold_test_sample_probs = []
        fold_test_sample_true = None
        fold_test_sample_keys = None

        for s in seeds:
            best_t_s, m_s, preds_s, sample_preds_s, val_out_s = train_one_model(
                seed=s,
                tr_ex=tr_ex,
                val_ex=val_ex,
                test_ex=test_ex,
                test_sample_ex=test_sample_ex,
                args=args,
                device=device,
                return_val=bool(val_ex),
            )

            # Store validation outputs for ensemble thresholding
            if val_out_s is not None:
                yv, pv, vg = val_out_s
                if fold_val_true is None:
                    fold_val_true = yv
                fold_val_probs.append(pv.astype(np.float64))

            gene_df_s = pd.DataFrame(preds_s)
            gene_probs_te = gene_df_s["probability"].to_numpy(dtype=np.float64)
            gene_true_te = gene_df_s["true_label"].to_numpy(dtype=int)
            genes_te_s = gene_df_s["gene_id"].tolist()

            if fold_test_gene_true is None:
                fold_test_gene_true = gene_true_te
                fold_test_genes = genes_te_s
            else:
                if len(fold_test_genes) != len(genes_te_s) or any(a != b for a, b in zip(fold_test_genes, genes_te_s)):
                    raise RuntimeError("Test gene order mismatch across seeds")

            fold_test_gene_probs.append(gene_probs_te)

            sample_df_s = pd.DataFrame(sample_preds_s)
            sample_probs_te = sample_df_s["probability"].to_numpy(dtype=np.float64)
            sample_true_te = sample_df_s["true_label"].to_numpy(dtype=int)
            sample_keys_te = list(zip(sample_df_s["gene_id"].tolist(), sample_df_s["sample_idx"].to_numpy(dtype=int).tolist()))

            if fold_test_sample_true is None:
                fold_test_sample_true = sample_true_te
                fold_test_sample_keys = sample_keys_te
            else:
                if len(fold_test_sample_keys) != len(sample_keys_te) or any(a != b for a, b in zip(fold_test_sample_keys, sample_keys_te)):
                    raise RuntimeError("Test sample order mismatch across seeds")

            fold_test_sample_probs.append(sample_probs_te)

        # Average probabilities
        genes_te = fold_test_genes
        y_true = fold_test_gene_true
        y_prob = np.mean(np.stack(fold_test_gene_probs, axis=0), axis=0)

        sample_y_true = fold_test_sample_true
        sample_keys_te = fold_test_sample_keys
        sample_y_prob = np.mean(np.stack(fold_test_sample_probs, axis=0), axis=0)

        # Threshold selection on validation set using ensemble-averaged probabilities
        if val_ex and fold_val_true is not None and len(fold_val_probs) == ens_n:
            yv_prob = np.mean(np.stack(fold_val_probs, axis=0), axis=0)
            best_t = find_best_threshold(fold_val_true, yv_prob)
        else:
            best_t = 0.5

        y_pred = (y_prob >= best_t).astype(int)
        m = compute_metrics(y_true, y_pred, y_prob)

        method = f"LSTM+GNN({args.gnn_type})"
        if str(args.seq_model) == "transformer":
            method = f"TR+GNN({args.gnn_type})"
        if str(args.tower_mode) == "dual_graph_moe":
            seq_prefix = "TR" if str(args.seq_model) == "transformer" else "LSTM"
            method = f"{seq_prefix}+DualGNN({args.gnn_type})+crossattn+moe{int(args.num_experts)}"
        elif str(args.tower_mode) == "dual_gnn":
            seq_prefix = "TR" if str(args.seq_model) == "transformer" else "LSTM"
            method = f"{seq_prefix}+DualGNN({args.gnn_type})+{str(args.fusion_type)}"
            if int(getattr(args, 'mc_dropout_samples', 0)) > 0:
                method += f"+mcdropout{int(args.mc_dropout_samples)}"
        elif str(args.tower_mode) == "gnn":
            method = f"GNN({args.gnn_type})"
        elif str(args.tower_mode) == "seq":
            method = f"SEQ({str(args.seq_model)})"
        if args.gnn_type == "sage" and args.sage_use_edge_weight and str(args.tower_mode) != "seq":
            method += "+w"
            if str(args.edge_weight_source) == "mfg":
                method += "+mfg"
            else:
                method += "+fcorr"
                if str(args.flux_corr_metric) != "abs_pearson":
                    method += str(args.flux_corr_metric).replace("_", "")
        if args.gnn_type == "sage" and args.sage_use_edge_weight and args.sage_adaptive_edge_gate and str(args.tower_mode) != "seq":
            method += "+gate"
        if str(args.tower_mode) == "fusion" and str(args.fusion_type) == "cross_attn":
            method += "+crossattn"
        if str(args.loss) == "bce_pairwise":
            method += "+pairwise"
        metrics_rows.append(
            {
                "fold": fold,
                "method": method,
                "threshold": best_t,
                "ensemble_size": ens_n,
                "node_features": args.node_features,
                "seq_norm": args.seq_norm,
                "x_norm": args.x_norm,
                "edge_weight_source": str(args.edge_weight_source),
                "flux_corr_metric": str(args.flux_corr_metric),
                "flux_corr_topk": int(args.flux_corr_topk) if int(args.flux_corr_topk) > 0 else int(args.topk),
                "flux_corr_eps": float(args.flux_corr_eps),
                "gnn_hidden": args.gnn_hidden,
                "gnn_layers": args.gnn_layers,
                "gnn_post_pool_mlp": bool(args.gnn_post_pool_mlp),
                "sage_use_edge_weight": bool(args.sage_use_edge_weight),
                "sage_adaptive_edge_gate": bool(args.sage_adaptive_edge_gate),
                "edge_gate_hidden": int(args.edge_gate_hidden),
                "edge_gate_mode": str(args.edge_gate_mode),
                "edge_gate_l1": float(args.edge_gate_l1),
                "tower_mode": str(args.tower_mode),
                "seq_model": str(args.seq_model),
                "edge_weight_norm": str(args.edge_weight_norm),
                "edge_weight_clip_max": float(args.edge_weight_clip_max),
                "loss": str(args.loss),
                "pairwise_weight": float(args.pairwise_weight),
                "fusion_mlp_layers": int(args.fusion_mlp_layers),
                "fusion_layernorm": bool(args.fusion_layernorm),
                "fusion_type": str(args.fusion_type),
                "fusion_attn_heads": int(args.fusion_attn_heads),
                "fusion_attn_dim": int(args.fusion_attn_dim),
                "fusion_attn_dropout": float(args.fusion_attn_dropout),
                "fusion_seq_gate_dropout": float(args.fusion_seq_gate_dropout),
                "num_experts": int(args.num_experts),
                "expert_hidden": int(args.expert_hidden),
                "mc_dropout_samples": int(args.mc_dropout_samples),
                "early_stop_patience": int(args.early_stop_patience),
                **m,
            }
        )

        print(f"Fold {fold} metrics: acc={m['accuracy']:.4f} f1={m['f1']:.4f} auc={m['auc']:.4f}  thr={best_t:.2f}  ens={ens_n}")

        for g, yt, yp, p in zip(genes_te, y_true, y_pred, y_prob):
            pred_rows.append(
                {
                    "fold": fold,
                    "gene_id": g,
                    "true_label": int(yt),
                    "prediction": int(yp),
                    "probability": float(p),
                    "method": method,
                    "ensemble_size": ens_n,
                    "node_features": args.node_features,
                    "seq_norm": args.seq_norm,
                    "x_norm": args.x_norm,
                    "edge_weight_source": str(args.edge_weight_source),
                    "flux_corr_metric": str(args.flux_corr_metric),
                    "flux_corr_topk": int(args.flux_corr_topk) if int(args.flux_corr_topk) > 0 else int(args.topk),
                    "flux_corr_eps": float(args.flux_corr_eps),
                    "gnn_hidden": args.gnn_hidden,
                    "gnn_layers": args.gnn_layers,
                    "gnn_post_pool_mlp": bool(args.gnn_post_pool_mlp),
                    "sage_use_edge_weight": bool(args.sage_use_edge_weight),
                    "sage_adaptive_edge_gate": bool(args.sage_adaptive_edge_gate),
                    "edge_gate_hidden": int(args.edge_gate_hidden),
                    "edge_gate_mode": str(args.edge_gate_mode),
                    "edge_gate_l1": float(args.edge_gate_l1),
                    "tower_mode": str(args.tower_mode),
                    "seq_model": str(args.seq_model),
                    "edge_weight_norm": str(args.edge_weight_norm),
                    "edge_weight_clip_max": float(args.edge_weight_clip_max),
                    "loss": str(args.loss),
                    "pairwise_weight": float(args.pairwise_weight),
                    "fusion_mlp_layers": int(args.fusion_mlp_layers),
                    "fusion_layernorm": bool(args.fusion_layernorm),
                    "fusion_type": str(args.fusion_type),
                    "fusion_attn_heads": int(args.fusion_attn_heads),
                    "fusion_attn_dim": int(args.fusion_attn_dim),
                    "fusion_attn_dropout": float(args.fusion_attn_dropout),
                    "fusion_seq_gate_dropout": float(args.fusion_seq_gate_dropout),
                    "early_stop_patience": int(args.early_stop_patience),
                }
            )

        sample_y_pred = (sample_y_prob >= best_t).astype(int)
        for (g, sample_idx), yt, yp, p in zip(sample_keys_te, sample_y_true, sample_y_pred, sample_y_prob):
            sample_pred_rows.append(
                {
                    "fold": fold,
                    "gene_id": g,
                    "sample_idx": int(sample_idx),
                    "true_label": int(yt),
                    "prediction": int(yp),
                    "probability": float(p),
                    "method": method,
                    "ensemble_size": ens_n,
                    "node_features": args.node_features,
                    "seq_norm": args.seq_norm,
                    "x_norm": args.x_norm,
                    "edge_weight_source": str(args.edge_weight_source),
                    "flux_corr_metric": str(args.flux_corr_metric),
                    "flux_corr_topk": int(args.flux_corr_topk) if int(args.flux_corr_topk) > 0 else int(args.topk),
                    "flux_corr_eps": float(args.flux_corr_eps),
                    "gnn_hidden": args.gnn_hidden,
                    "gnn_layers": args.gnn_layers,
                    "gnn_post_pool_mlp": bool(args.gnn_post_pool_mlp),
                    "sage_use_edge_weight": bool(args.sage_use_edge_weight),
                    "sage_adaptive_edge_gate": bool(args.sage_adaptive_edge_gate),
                    "edge_gate_hidden": int(args.edge_gate_hidden),
                    "edge_gate_mode": str(args.edge_gate_mode),
                    "edge_gate_l1": float(args.edge_gate_l1),
                    "tower_mode": str(args.tower_mode),
                    "seq_model": str(args.seq_model),
                    "edge_weight_norm": str(args.edge_weight_norm),
                    "edge_weight_clip_max": float(args.edge_weight_clip_max),
                    "loss": str(args.loss),
                    "pairwise_weight": float(args.pairwise_weight),
                    "fusion_mlp_layers": int(args.fusion_mlp_layers),
                    "fusion_layernorm": bool(args.fusion_layernorm),
                    "fusion_type": str(args.fusion_type),
                    "fusion_attn_heads": int(args.fusion_attn_heads),
                    "fusion_attn_dim": int(args.fusion_attn_dim),
                    "fusion_attn_dropout": float(args.fusion_attn_dropout),
                    "fusion_seq_gate_dropout": float(args.fusion_seq_gate_dropout),
                    "early_stop_patience": int(args.early_stop_patience),
                }
            )

    metrics_df = pd.DataFrame(metrics_rows)
    preds_df = pd.DataFrame(pred_rows)
    sample_preds_df = pd.DataFrame(sample_pred_rows)

    out_name = "lstm_gnn"
    if args.run_tag:
        out_name += f"_{args.run_tag}"

    metrics_path = os.path.join(args.out_dir, f"{out_name}_metrics_per_fold.csv")
    preds_path = os.path.join(args.out_dir, f"{out_name}_predictions.csv")
    sample_preds_path = os.path.join(args.out_dir, f"{out_name}_sample_predictions.csv")

    metrics_df.to_csv(metrics_path, index=False)
    preds_df.to_csv(preds_path, index=False)
    sample_preds_df.to_csv(sample_preds_path, index=False)

    print("\nSaved:")
    print(f"  {metrics_path}")
    print(f"  {preds_path}")
    print(f"  {sample_preds_path}")


if __name__ == "__main__":
    main()
