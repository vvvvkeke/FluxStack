#!/usr/bin/env python3
"""Evaluate the intended Hybrid FluxStack architecture: GNN_mfg + GNN_fcorr + XGB_flux."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

BASE = Path('/home/huangjiesheng/flux_sampling')
sys.path.insert(0, str(BASE))

from synechocystis_stacking_4class import build_feature_matrix
from train_4class_gnn import load_per_gene_flux

DATA_DIR = BASE / 'data/synechocystis_crispri_full'
PREFIX = 'syn_hybrid_m1p5_alloc'
LABEL_CSV = BASE / 'Synechocystis sp/yao2020_crispri/hybrid_threshold_m1p5_fluxstack_labels.csv'
GNN_MFG = BASE / 'Synechocystis sp/yao2020_crispri/hybrid_threshold_m1p5_full_gnn_mfg_predictions.csv'
GNN_FCORR = BASE / 'Synechocystis sp/yao2020_crispri/hybrid_threshold_m1p5_full_gnn_fcorr_predictions.csv'
OUT_DIR = BASE / 'Synechocystis sp/final/hybrid_fluxstack_gnn_xgb'
SHORT = ['LIE', 'LLE', 'HLE', 'LINE']
CLASS_TO_ID = {c: i for i, c in enumerate(SHORT)}
SEEDS = [42, 7, 2024, 99, 1234]


def stratified_80_10_10(y, seed):
    idx = np.arange(len(y))
    train_idx, rest_idx = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    val_idx, test_idx = train_test_split(rest_idx, test_size=0.50, stratify=y[rest_idx], random_state=seed)
    return train_idx, val_idx, test_idx


def make_xgb(seed):
    return xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=4,
        n_estimators=160,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.7,
        reg_lambda=1.0,
        random_state=seed,
        eval_metric='mlogloss',
        n_jobs=4,
        tree_method='hist',
    )


def load_gnn_probs(path, gene_order):
    df = pd.read_csv(path).drop_duplicates('gene_id').set_index('gene_id')
    out = np.zeros((len(gene_order), 4), dtype=np.float32)
    for i, g in enumerate(gene_order):
        out[i] = [float(df.loc[g, f'p_{c}']) for c in SHORT]
    return out


def score(name, seed, y_true, probs):
    pred = probs.argmax(axis=1)
    per = f1_score(y_true, pred, average=None, labels=[0,1,2,3], zero_division=0)
    return {
        'seed': seed,
        'model': name,
        'acc': accuracy_score(y_true, pred),
        'bacc': balanced_accuracy_score(y_true, pred),
        'macro_f1': f1_score(y_true, pred, average='macro', labels=[0,1,2,3], zero_division=0),
        'weighted_f1': f1_score(y_true, pred, average='weighted', labels=[0,1,2,3], zero_division=0),
        'f1_LIE': per[0],
        'f1_LLE': per[1],
        'f1_HLE': per[2],
        'f1_LINE': per[3],
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(LABEL_CSV)
    labels = labels[labels['threshold_class_short'].isin(CLASS_TO_ID)].copy()
    labels['y'] = labels['threshold_class_short'].map(CLASS_TO_ID).astype(int)

    per_gene = load_per_gene_flux(str(DATA_DIR), PREFIX)
    gene_order = sorted(set(labels['gene_id']) & set(per_gene))
    label_by_gene = labels.drop_duplicates('gene_id').set_index('gene_id')['y']
    y = np.array([int(label_by_gene.loc[g]) for g in gene_order], dtype=np.int64)
    X_flux = build_feature_matrix(per_gene, gene_order)
    gnn_mfg = load_gnn_probs(GNN_MFG, gene_order)
    gnn_fcorr = load_gnn_probs(GNN_FCORR, gene_order)

    rows = []
    pred_rows = []
    cm = np.zeros((4, 4), dtype=int)
    for seed in SEEDS:
        train_idx, val_idx, test_idx = stratified_80_10_10(y, seed)
        xgb_flux = make_xgb(seed)
        xgb_flux.fit(X_flux[train_idx], y[train_idx])
        val_flux = xgb_flux.predict_proba(X_flux[val_idx])
        test_flux = xgb_flux.predict_proba(X_flux[test_idx])

        val_mfg, test_mfg = gnn_mfg[val_idx], gnn_mfg[test_idx]
        val_fcorr, test_fcorr = gnn_fcorr[val_idx], gnn_fcorr[test_idx]

        rows.append(score('GNN_mfg', seed, y[test_idx], test_mfg))
        rows.append(score('GNN_fcorr', seed, y[test_idx], test_fcorr))
        rows.append(score('XGB_flux', seed, y[test_idx], test_flux))

        X_val_meta = np.hstack([val_mfg, val_fcorr, val_flux])
        X_test_meta = np.hstack([test_mfg, test_fcorr, test_flux])
        meta = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
        meta.fit(X_val_meta, y[val_idx])
        probs = meta.predict_proba(X_test_meta)
        rows.append(score('FluxStack_GNNmfg_GNNfcorr_XGBflux', seed, y[test_idx], probs))

        pred = probs.argmax(axis=1)
        cm += confusion_matrix(y[test_idx], pred, labels=[0,1,2,3])
        for j, idx in enumerate(test_idx):
            pred_rows.append({
                'seed': seed,
                'gene_id': gene_order[idx],
                'true_label': int(y[idx]),
                'true_class': SHORT[int(y[idx])],
                'pred_label': int(pred[j]),
                'pred_class': SHORT[int(pred[j])],
                'p_LIE': float(probs[j,0]),
                'p_LLE': float(probs[j,1]),
                'p_HLE': float(probs[j,2]),
                'p_LINE': float(probs[j,3]),
            })
        fs = rows[-1]
        print(f"[seed {seed}] FluxStack_GNN+XGB acc={fs['acc']:.4f} bacc={fs['bacc']:.4f} macroF1={fs['macro_f1']:.4f}", flush=True)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT_DIR / 'hybrid_fluxstack_gnn_xgb_metrics_by_seed.csv', index=False)
    summary = metrics.groupby('model')[['acc','bacc','macro_f1','weighted_f1','f1_LIE','f1_LLE','f1_HLE','f1_LINE']].agg(['mean','std'])
    summary.to_csv(OUT_DIR / 'hybrid_fluxstack_gnn_xgb_summary.csv')
    pd.DataFrame(pred_rows).to_csv(OUT_DIR / 'hybrid_fluxstack_gnn_xgb_predictions.csv', index=False)
    cm_df = pd.DataFrame(cm, index=[f'true_{c}' for c in SHORT], columns=[f'pred_{c}' for c in SHORT])
    cm_df.to_csv(OUT_DIR / 'hybrid_fluxstack_gnn_xgb_pooled_confusion.csv')
    coverage = {
        'architecture': 'GNN_mfg + GNN_fcorr + XGB_flux -> logistic regression meta-classifier',
        'n_genes': len(gene_order),
        'class_counts': {SHORT[i]: int((y == i).sum()) for i in range(4)},
        'seeds': SEEDS,
        'split': '80/10/10 train/val/test per seed; meta-classifier trained on validation split',
    }
    (OUT_DIR / 'hybrid_fluxstack_gnn_xgb_coverage.json').write_text(json.dumps(coverage, indent=2) + '\n')
    print('\n', summary.to_string())
    print('\n[save]', OUT_DIR)


if __name__ == '__main__':
    main()
