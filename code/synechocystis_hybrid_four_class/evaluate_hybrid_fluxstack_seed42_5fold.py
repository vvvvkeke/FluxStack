#!/usr/bin/env python3
"""Seed-42 5-fold evaluation for intended Hybrid FluxStack architecture."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split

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
CLASS_TO_ID = {c:i for i,c in enumerate(SHORT)}
SEED = 42


def make_xgb(seed):
    return xgb.XGBClassifier(
        objective='multi:softprob', num_class=4, n_estimators=160, max_depth=4,
        learning_rate=0.06, subsample=0.9, colsample_bytree=0.7, reg_lambda=1.0,
        random_state=seed, eval_metric='mlogloss', n_jobs=4, tree_method='hist'
    )


def load_gnn_probs(path, gene_order):
    df = pd.read_csv(path).drop_duplicates('gene_id').set_index('gene_id')
    arr = np.zeros((len(gene_order), 4), dtype=np.float32)
    for i,g in enumerate(gene_order):
        arr[i] = [float(df.loc[g, f'p_{c}']) for c in SHORT]
    return arr


def metric_row(model, fold, y_true, probs):
    pred = probs.argmax(axis=1)
    per = f1_score(y_true, pred, average=None, labels=[0,1,2,3], zero_division=0)
    return {
        'model': model, 'seed': SEED, 'fold': fold, 'n_test': int(len(y_true)),
        'Accuracy': accuracy_score(y_true, pred),
        'Balanced Acc': balanced_accuracy_score(y_true, pred),
        'Macro F1': f1_score(y_true, pred, average='macro', labels=[0,1,2,3], zero_division=0),
        'Weighted F1': f1_score(y_true, pred, average='weighted', labels=[0,1,2,3], zero_division=0),
        'F1_LIE': per[0], 'F1_LLE': per[1], 'F1_HLE': per[2], 'F1_LINE': per[3],
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(LABEL_CSV)
    labels = labels[labels['threshold_class_short'].isin(CLASS_TO_ID)].copy()
    labels['y'] = labels['threshold_class_short'].map(CLASS_TO_ID).astype(int)
    per_gene = load_per_gene_flux(str(DATA_DIR), PREFIX)
    gene_order = sorted(set(labels['gene_id']) & set(per_gene))
    y_by_gene = labels.drop_duplicates('gene_id').set_index('gene_id')['y']
    y = np.array([int(y_by_gene.loc[g]) for g in gene_order], dtype=np.int64)
    X_flux = build_feature_matrix(per_gene, gene_order)
    gnn_mfg = load_gnn_probs(GNN_MFG, gene_order)
    gnn_fcorr = load_gnn_probs(GNN_FCORR, gene_order)

    rows=[]
    pred_rows=[]
    cm=np.zeros((4,4), dtype=int)
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold,(train_idx,test_idx) in enumerate(cv.split(X_flux,y),1):
        train_base_idx, meta_idx = train_test_split(
            train_idx, test_size=0.125, stratify=y[train_idx], random_state=SEED + fold
        )
        xgb_flux = make_xgb(SEED + fold)
        xgb_flux.fit(X_flux[train_base_idx], y[train_base_idx])
        meta_flux = xgb_flux.predict_proba(X_flux[meta_idx])
        test_flux = xgb_flux.predict_proba(X_flux[test_idx])
        rows.append(metric_row('XGB_flux', fold, y[test_idx], test_flux))

        X_meta = np.hstack([gnn_mfg[meta_idx], gnn_fcorr[meta_idx], meta_flux])
        X_test_meta = np.hstack([gnn_mfg[test_idx], gnn_fcorr[test_idx], test_flux])
        meta = LogisticRegression(max_iter=3000, C=1.0, random_state=SEED + fold)
        meta.fit(X_meta, y[meta_idx])
        probs = meta.predict_proba(X_test_meta)
        rows.append(metric_row('FluxStack = GNN_mfg + GNN_fcorr + XGB_flux', fold, y[test_idx], probs))
        pred = probs.argmax(axis=1)
        cm += confusion_matrix(y[test_idx], pred, labels=[0,1,2,3])
        for j, idx in enumerate(test_idx):
            pred_rows.append({
                'seed': SEED, 'fold': fold, 'gene_id': gene_order[idx],
                'true_class': SHORT[int(y[idx])], 'pred_class': SHORT[int(pred[j])],
                'p_LIE': float(probs[j,0]), 'p_LLE': float(probs[j,1]),
                'p_HLE': float(probs[j,2]), 'p_LINE': float(probs[j,3]),
            })
        fs = rows[-1]
        print(f"fold={fold} FluxStack Accuracy={fs['Accuracy']:.4f} MacroF1={fs['Macro F1']:.4f}", flush=True)

    df=pd.DataFrame(rows)
    df.to_csv(OUT_DIR / 'hybrid_fluxstack_gnn_xgb_seed42_5fold_metrics.csv', index=False)
    pd.DataFrame(pred_rows).to_csv(OUT_DIR / 'hybrid_fluxstack_gnn_xgb_seed42_5fold_predictions.csv', index=False)
    pd.DataFrame(cm, index=[f'true_{c}' for c in SHORT], columns=[f'pred_{c}' for c in SHORT]).to_csv(
        OUT_DIR / 'hybrid_fluxstack_gnn_xgb_seed42_5fold_pooled_confusion.csv'
    )
    summary=df.groupby('model')[['Accuracy','Balanced Acc','Macro F1','Weighted F1','F1_LIE','F1_LLE','F1_HLE','F1_LINE']].agg(['mean','std']).reset_index()
    summary.columns=['_'.join([x for x in col if x]).rstrip('_') if isinstance(col, tuple) else col for col in summary.columns]
    summary.to_csv(OUT_DIR / 'hybrid_fluxstack_gnn_xgb_seed42_5fold_summary.csv', index=False)
    print(summary.to_string(index=False))

if __name__ == '__main__':
    main()
