"""Sparse MFG (Mass Flow Graph) construction utilities.

Implements the flux-dependent graph from:
Beguerisse-Díaz et al. (2018) npj Systems Biology and Applications.

This module focuses on:
- sparse construction (scipy.sparse)
- top-k pruning to keep graphs tractable
- conversion to PyTorch Geometric edge_index / edge_weight

Notes
-----
We follow the FluxGAT implementation structure, but avoid dense 2n x 2n matrices.
Given:
  S: (m x n) stoichiometric matrix
  r: (n,) reversibility vector in {0,1}
  v: (n,) flux vector (can be signed)

We build the 2n directed “direction nodes” representation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

try:
    import scipy.sparse as sp
except ImportError as e:  # pragma: no cover
    raise ImportError("mfg_sparse.py requires scipy") from e


def _pos_part_csr(mat: sp.csr_matrix) -> sp.csr_matrix:
    """Return elementwise max(mat, 0) as CSR."""
    mat = mat.tocsr(copy=True)
    mat.data[mat.data < 0] = 0
    mat.eliminate_zeros()
    return mat


def _neg_part_csr(mat: sp.csr_matrix) -> sp.csr_matrix:
    """Return elementwise max(-mat, 0) as CSR."""
    mat = (-mat).tocsr(copy=False)
    return _pos_part_csr(mat)


def _col_scale_csr(mat: sp.csr_matrix, scale: np.ndarray) -> sp.csr_matrix:
    """Compute mat @ diag(scale) without materializing the diagonal."""
    if mat.shape[1] != scale.shape[0]:
        raise ValueError(f"scale length {scale.shape[0]} != mat.shape[1] {mat.shape[1]}")
    # Efficient column scaling for CSR: scale data by scale[col]
    mat = mat.tocsr(copy=True)
    mat.data *= scale[mat.indices]
    mat.eliminate_zeros()
    return mat


def mfg_sparse_csr(S: sp.csr_matrix, r: np.ndarray, v: np.ndarray) -> sp.csr_matrix:
    """Compute the sparse MFG adjacency (2n x 2n) as CSR.

    Parameters
    ----------
    S:
        Stoichiometric matrix (m x n) as CSR/CSC.
    r:
        Reversibility vector (n,) with values in {0,1}.
    v:
        Flux vector (n,) (signed).

    Returns
    -------
    scipy.sparse.csr_matrix
        Sparse adjacency matrix M (2n x 2n).
    """
    if not sp.isspmatrix(S):
        raise TypeError("S must be a scipy sparse matrix")

    S = S.tocsr()
    n = S.shape[1]
    r = np.asarray(r).astype(float)
    v = np.asarray(v).astype(float)

    if r.shape[0] != n or v.shape[0] != n:
        raise ValueError("r and v must have length n (number of reactions)")

    # Direction-node flux vector v_2m = [v_pos, v_neg]
    v_pos = np.clip(v, 0.0, None)
    v_neg = np.clip(-v, 0.0, None)
    v_2m = np.concatenate([v_pos, v_neg], axis=0)  # (2n,)

    # S_2m = [S, -S*D], where D = diag(r)
    # Compute S*D via column scaling by r
    S_D = _col_scale_csr(S, r)  # (m x n)
    S_2m = sp.hstack([S, -S_D], format="csr")  # (m x 2n)

    # Positive/negative parts
    S_plus = _pos_part_csr(S_2m)
    S_minus = _neg_part_csr(S_2m)

    # j = S_plus @ v_2m
    j = S_plus.dot(v_2m)  # (m,)
    inv_j = np.zeros_like(j)
    nz = np.abs(j) > 0
    inv_j[nz] = 1.0 / j[nz]

    # P = S_plus @ diag(v_2m), N = S_minus @ diag(v_2m)
    P = _col_scale_csr(S_plus, v_2m)
    N = _col_scale_csr(S_minus, v_2m)

    # M = P.T @ diag(inv_j) @ N
    # Compute Q = diag(inv_j) @ N (row scaling) efficiently.
    Q = sp.diags(inv_j, offsets=0, format="csr").dot(N)

    M = (P.T).dot(Q).tocsr()
    M.eliminate_zeros()
    return M


def topk_prune_csr(mat: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """Keep only top-k outgoing edges per row (by weight).

    Parameters
    ----------
    mat:
        CSR adjacency.
    k:
        Number of outgoing edges to keep per node. If k<=0, returns mat unchanged.
    """
    if k is None or k <= 0:
        return mat.tocsr()

    mat = mat.tocsr()
    n_rows = mat.shape[0]

    new_indptr = np.zeros(n_rows + 1, dtype=np.int64)
    new_indices = []
    new_data = []

    for i in range(n_rows):
        start, end = mat.indptr[i], mat.indptr[i + 1]
        idx = mat.indices[start:end]
        dat = mat.data[start:end]
        if dat.size == 0:
            new_indptr[i + 1] = new_indptr[i]
            continue

        if dat.size > k:
            keep = np.argpartition(dat, -k)[-k:]
            # sort kept edges (optional but makes outputs deterministic)
            keep = keep[np.argsort(dat[keep])[::-1]]
            idx = idx[keep]
            dat = dat[keep]

        new_indices.append(idx)
        new_data.append(dat)
        new_indptr[i + 1] = new_indptr[i] + dat.size

    if new_data:
        new_indices = np.concatenate(new_indices).astype(np.int64)
        new_data = np.concatenate(new_data).astype(np.float32)
    else:
        new_indices = np.array([], dtype=np.int64)
        new_data = np.array([], dtype=np.float32)

    pruned = sp.csr_matrix((new_data, new_indices, new_indptr), shape=mat.shape)
    pruned.eliminate_zeros()
    return pruned


def csr_to_edge_index(mat: sp.csr_matrix) -> Tuple[np.ndarray, np.ndarray]:
    """Convert CSR adjacency to (edge_index, edge_weight) numpy arrays."""
    coo = mat.tocoo()
    edge_index = np.stack([coo.row, coo.col], axis=0).astype(np.int64)
    edge_weight = coo.data.astype(np.float32)
    return edge_index, edge_weight


@dataclass(frozen=True)
class MFGGraph:
    num_nodes: int
    edge_index: np.ndarray  # (2, E)
    edge_weight: np.ndarray  # (E,)


def build_mfg_edge_index(
    S: sp.csr_matrix,
    r: np.ndarray,
    v_mean: np.ndarray,
    topk: int = 50,
) -> MFGGraph:
    """Convenience wrapper: compute sparse MFG then prune and convert."""
    M = mfg_sparse_csr(S=S, r=r, v=v_mean)
    M = topk_prune_csr(M, k=topk)
    edge_index, edge_weight = csr_to_edge_index(M)
    return MFGGraph(num_nodes=M.shape[0], edge_index=edge_index, edge_weight=edge_weight)
