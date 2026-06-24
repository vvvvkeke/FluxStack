from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from audit_labelblind_la_vs_fcl import (
    BASE, FCL_DIR, LA_FEATURES, LABEL_CSV, SHORT_LIST,
    fcl_feature_matrix, la_feature_matrix, load_labels, load_noec_per_gene,
)
from run_labelblind_la_annotation_stack_cv import ANNO_NPZ, fit_model, full_proba, load_annotation

OUT_DIR = BASE / 'Synechocystis sp/final/labelblind_la_kofba/fluxstack_meta_fixed_split_161'
N_CLASSES = 4
INNER_FOLDS = 4
SPLIT_SEED = 161
MODEL_SEEDS = list(range(5))


def eval_probs(method, model_seed, y_true, probs):
    pred=probs.argmax(1)
    per=f1_score(y_true,pred,average=None,labels=[0,1,2,3],zero_division=0)
    return {
        'method':method,'split_seed':SPLIT_SEED,'model_seed':int(model_seed),'n_test':int(len(y_true)),
        'accuracy':accuracy_score(y_true,pred),
        'balanced_accuracy':balanced_accuracy_score(y_true,pred),
        'macro_f1':f1_score(y_true,pred,average='macro',labels=[0,1,2,3],zero_division=0),
        'weighted_f1':f1_score(y_true,pred,average='weighted',labels=[0,1,2,3],zero_division=0),
        **{f'f1_{cls}':float(per[i]) for i,cls in enumerate(SHORT_LIST)},
    }


def oof_and_test(base, X, y, train_idx, test_idx, seed):
    y_train=y[train_idx]
    oof=np.zeros((len(train_idx), N_CLASSES), dtype=np.float32)
    inner=StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
    for fold,(tr_rel,va_rel) in enumerate(inner.split(np.zeros(len(train_idx)), y_train),1):
        tr_abs=train_idx[tr_rel]; va_abs=train_idx[va_rel]
        model=fit_model(base, X[tr_abs], y[tr_abs], seed + fold)
        oof[va_rel]=full_proba(model, X[va_abs])
    final=fit_model(base, X[train_idx], y[train_idx], seed + 1000)
    test=full_proba(final, X[test_idx])
    return oof, test


def meta_lr(seed):
    return Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=3000, C=1.0, random_state=seed, class_weight='balanced')),
    ])


def summarize(metrics):
    out=metrics.groupby('method', sort=False).agg(
        n_repeats=('model_seed','nunique'),
        accuracy_mean=('accuracy','mean'), accuracy_std=('accuracy','std'), accuracy_min=('accuracy','min'), accuracy_max=('accuracy','max'),
        balanced_accuracy_mean=('balanced_accuracy','mean'), balanced_accuracy_std=('balanced_accuracy','std'),
        macro_f1_mean=('macro_f1','mean'), macro_f1_std=('macro_f1','std'), macro_f1_min=('macro_f1','min'), macro_f1_max=('macro_f1','max'),
        weighted_f1_mean=('weighted_f1','mean'),
        f1_LIE_mean=('f1_LIE','mean'), f1_LLE_mean=('f1_LLE','mean'), f1_HLE_mean=('f1_HLE','mean'), f1_LINE_mean=('f1_LINE','mean'),
    ).reset_index()
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels0=load_labels(); noec=load_noec_per_gene()
    gene_order=sorted([g for g in labels0['gene_id'].astype(str) if g in noec])
    labels=labels0.set_index('gene_id').loc[gene_order].reset_index()
    y=labels['y'].to_numpy(np.int64)
    X_la, la_cols=la_feature_matrix(gene_order, LA_FEATURES)
    X_fcl=fcl_feature_matrix(noec, gene_order)
    X_anno=load_annotation(gene_order)
    X_by_base={
        'LabelBlind-LA-XGB': X_la,
        'FCL-RF NoEC': X_fcl,
        'XGB_anno': X_anno,
        'RF_anno': X_anno,
        'GBM_anno': X_anno,
    }
    base_order=list(X_by_base)
    splitter=StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SPLIT_SEED)
    train_idx, test_idx=next(splitter.split(np.zeros(len(y)), y))

    rows=[]; pred_rows=[]; coef_rows=[]
    for split_name, idx in [('train',train_idx),('test',test_idx)]:
        counts=np.bincount(y[idx], minlength=N_CLASSES)
        pd.DataFrame([{'split':split_name,'n':len(idx), **{f'n_{cls}':int(counts[i]) for i,cls in enumerate(SHORT_LIST)}}]).to_csv(OUT_DIR/f'{split_name}_class_counts.csv', index=False)

    for model_seed in MODEL_SEEDS:
        oof_list=[]; test_list=[]
        for i, base in enumerate(base_order):
            oof,test=oof_and_test(base, X_by_base[base], y, train_idx, test_idx, model_seed + 100*i)
            oof_list.append(oof); test_list.append(test)
            rows.append(eval_probs(base, model_seed, y[test_idx], test))
        X_meta_train=np.hstack(oof_list)
        X_meta_test=np.hstack(test_list)
        meta=meta_lr(model_seed)
        meta.fit(X_meta_train, y[train_idx])
        probs=meta.predict_proba(X_meta_test)
        method='FluxStack-OOF-metaLR-LA+Anno+FCL'
        rows.append(eval_probs(method, model_seed, y[test_idx], probs))
        pred=probs.argmax(1)
        for local_i, global_i in enumerate(test_idx):
            pred_rows.append({'method':method,'split_seed':SPLIT_SEED,'model_seed':model_seed,'gene_id':gene_order[global_i],'true_label':int(y[global_i]),'true_class':SHORT_LIST[int(y[global_i])],'pred_label':int(pred[local_i]),'pred_class':SHORT_LIST[int(pred[local_i])], **{f'p_{cls}':float(probs[local_i,j]) for j,cls in enumerate(SHORT_LIST)}})
        lr=meta.named_steps['model']
        feat_names=[f'{base}_{cls}' for base in base_order for cls in SHORT_LIST]
        for class_i, cls in enumerate(SHORT_LIST):
            for feat, coef in zip(feat_names, lr.coef_[class_i]):
                coef_rows.append({'method':method,'model_seed':model_seed,'class':cls,'feature':feat,'coef':float(coef)})
        print(f'[repeat] model_seed={model_seed}', flush=True)

    metrics=pd.DataFrame(rows); summary=summarize(metrics)
    metrics.to_csv(OUT_DIR/'fixed_split_meta_metrics.csv', index=False)
    summary.to_csv(OUT_DIR/'fixed_split_meta_summary.csv', index=False)
    pd.DataFrame(pred_rows).to_csv(OUT_DIR/'fixed_split_meta_predictions.csv', index=False)
    pd.DataFrame(coef_rows).to_csv(OUT_DIR/'fixed_split_meta_coefficients.csv', index=False)
    labels.to_csv(OUT_DIR/'common_gene_labels.csv', index=False)
    (OUT_DIR/'run_notes.json').write_text(json.dumps({'split_seed':SPLIT_SEED,'model_seeds':MODEL_SEEDS,'architecture':'Fixed 80/20 split; base OOF probabilities generated within training set; balanced LogisticRegression meta-stacker; held-out test fixed.','base_order':base_order,'label_csv':str(LABEL_CSV),'la_features':str(LA_FEATURES),'fcl_dir':str(FCL_DIR),'annotation_npz':str(ANNO_NPZ)}, indent=2))
    print('\n=== Fixed split 161 OOF meta-stack summary ===')
    print(summary.to_string(index=False))
    print(f'\n[save] {OUT_DIR}')

if __name__ == '__main__':
    main()
