from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit

from audit_labelblind_la_vs_fcl import (
    BASE, FCL_DIR, LA_FEATURES, LABEL_CSV, SHORT_LIST,
    fcl_feature_matrix, la_feature_matrix, load_labels, load_noec_per_gene,
)
from run_labelblind_la_annotation_stack_cv import (
    ANNO_NPZ, fit_model, full_proba, load_annotation, weighted_average_by_oof,
)

OUT_DEFAULT = BASE / 'Synechocystis sp/final/labelblind_la_kofba/fluxstack_fixed_80_20_repeats'
N_CLASSES = 4
EPS = 1e-9


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split_seed', type=int, default=42)
    ap.add_argument('--model_seeds', default='0-9')
    ap.add_argument('--test_size', type=float, default=0.20)
    ap.add_argument('--out_dir', default=str(OUT_DEFAULT))
    return ap.parse_args()


def parse_seeds(spec: str) -> list[int]:
    out=[]
    for part in spec.split(','):
        part=part.strip()
        if not part:
            continue
        if '-' in part:
            a,b=part.split('-',1); out.extend(range(int(a), int(b)+1))
        else:
            out.append(int(part))
    return sorted(dict.fromkeys(out))


def eval_probs(method, split_seed, model_seed, y_true, probs):
    pred=probs.argmax(1)
    per=f1_score(y_true,pred,average=None,labels=[0,1,2,3],zero_division=0)
    return {
        'method':method,'split_seed':int(split_seed),'model_seed':int(model_seed),'n_test':int(len(y_true)),
        'accuracy':accuracy_score(y_true,pred),
        'balanced_accuracy':balanced_accuracy_score(y_true,pred),
        'macro_f1':f1_score(y_true,pred,average='macro',labels=[0,1,2,3],zero_division=0),
        'weighted_f1':f1_score(y_true,pred,average='weighted',labels=[0,1,2,3],zero_division=0),
        **{f'f1_{cls}':float(per[i]) for i,cls in enumerate(SHORT_LIST)},
    }


def apply_log_bias(probs, bias):
    logits=np.log(np.clip(probs, EPS, 1.0)) + bias[None,:]
    logits-=logits.max(axis=1, keepdims=True)
    out=np.exp(logits); out/=out.sum(axis=1, keepdims=True)
    return out


def tune_bias(train_probs, y_train, grid):
    best=np.zeros(N_CLASSES); best_score=-1.0
    for b0 in grid:
        for b1 in grid:
            for b2 in grid:
                for b3 in grid:
                    bias=np.asarray([b0,b1,b2,b3], dtype=float)
                    pred=apply_log_bias(train_probs,bias).argmax(1)
                    score=accuracy_score(y_train,pred)
                    if score > best_score:
                        best_score=score; best=bias
    return best, float(best_score)


def main():
    args=parse_args()
    model_seeds=parse_seeds(args.model_seeds)
    out_dir=Path(args.out_dir) / f'split_seed_{args.split_seed}'
    out_dir.mkdir(parents=True, exist_ok=True)

    labels0=load_labels()
    noec=load_noec_per_gene()
    gene_order=sorted([g for g in labels0['gene_id'].astype(str) if g in noec])
    labels=labels0.set_index('gene_id').loc[gene_order].reset_index()
    y=labels['y'].to_numpy(np.int64)

    X_la, la_cols = la_feature_matrix(gene_order, LA_FEATURES)
    X_fcl = fcl_feature_matrix(noec, gene_order)
    X_anno = load_annotation(gene_order)
    X_by_base={
        'LabelBlind-LA-XGB': X_la,
        'FCL-RF NoEC': X_fcl,
        'XGB_anno': X_anno,
        'RF_anno': X_anno,
        'GBM_anno': X_anno,
    }
    base_order=list(X_by_base)

    splitter=StratifiedShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.split_seed)
    train_idx, test_idx = next(splitter.split(np.zeros(len(y)), y))
    split_rows=[]
    for name, idx in [('train', train_idx), ('test', test_idx)]:
        counts=np.bincount(y[idx], minlength=N_CLASSES)
        split_rows.append({'split':name,'n':len(idx), **{f'n_{cls}':int(counts[i]) for i,cls in enumerate(SHORT_LIST)}})
    pd.DataFrame(split_rows).to_csv(out_dir/'split_class_counts.csv', index=False)

    rows=[]; pred_rows=[]; bias_rows=[]
    grid=np.asarray([-0.8,-0.6,-0.4,-0.2,0.0,0.2,0.4,0.6,0.8], dtype=float)

    for model_seed in model_seeds:
        train_probs=[]; test_probs=[]
        for i, base in enumerate(base_order):
            X=X_by_base[base]
            model=fit_model(base, X[train_idx], y[train_idx], model_seed + 100*i)
            trp=full_proba(model, X[train_idx])
            tep=full_proba(model, X[test_idx])
            train_probs.append(trp); test_probs.append(tep)
            rows.append(eval_probs(base, args.split_seed, model_seed, y[test_idx], tep))

        avg_train=np.mean(np.stack(train_probs,axis=0),axis=0)
        avg_test=np.mean(np.stack(test_probs,axis=0),axis=0)
        rows.append(eval_probs('FluxStack-LA+Anno+FCL-avg', args.split_seed, model_seed, y[test_idx], avg_test))

        wavg_test, raw_w = weighted_average_by_oof(train_probs, test_probs, y[train_idx])
        w=np.asarray(raw_w,dtype=float); w=w/w.sum()
        wavg_train=np.tensordot(w, np.stack(train_probs,axis=0), axes=(0,0))
        rows.append(eval_probs('FluxStack-LA+Anno+FCL-wavg', args.split_seed, model_seed, y[test_idx], wavg_test))

        for source, trp, tep in [('avg', avg_train, avg_test), ('wavg', wavg_train, wavg_test)]:
            bias, train_score=tune_bias(trp, y[train_idx], grid)
            tuned=apply_log_bias(tep,bias)
            method=f'FluxStack-LA+Anno+FCL-{source}-bias_accuracy'
            rows.append(eval_probs(method, args.split_seed, model_seed, y[test_idx], tuned))
            bias_rows.append({'method':method,'split_seed':args.split_seed,'model_seed':model_seed,'train_accuracy_score':train_score, **{f'bias_{cls}':float(bias[i]) for i,cls in enumerate(SHORT_LIST)}})
            if method == 'FluxStack-LA+Anno+FCL-avg-bias_accuracy':
                pred=tuned.argmax(1)
                for local_i, global_i in enumerate(test_idx):
                    pred_rows.append({'method':method,'split_seed':args.split_seed,'model_seed':model_seed,'gene_id':gene_order[global_i],'true_label':int(y[global_i]),'true_class':SHORT_LIST[int(y[global_i])],'pred_label':int(pred[local_i]),'pred_class':SHORT_LIST[int(pred[local_i])], **{f'p_{cls}':float(tuned[local_i,j]) for j,cls in enumerate(SHORT_LIST)}})
        print(f'[repeat] split_seed={args.split_seed} model_seed={model_seed}', flush=True)

    metrics=pd.DataFrame(rows)
    summary=metrics.groupby('method', sort=False).agg(
        n_repeats=('model_seed','nunique'),
        accuracy_mean=('accuracy','mean'), accuracy_std=('accuracy','std'), accuracy_min=('accuracy','min'), accuracy_max=('accuracy','max'),
        balanced_accuracy_mean=('balanced_accuracy','mean'), balanced_accuracy_std=('balanced_accuracy','std'),
        macro_f1_mean=('macro_f1','mean'), macro_f1_std=('macro_f1','std'), macro_f1_min=('macro_f1','min'), macro_f1_max=('macro_f1','max'),
        weighted_f1_mean=('weighted_f1','mean'),
        f1_LIE_mean=('f1_LIE','mean'), f1_LLE_mean=('f1_LLE','mean'), f1_HLE_mean=('f1_HLE','mean'), f1_LINE_mean=('f1_LINE','mean'),
    ).reset_index()
    metrics.to_csv(out_dir/'fixed_split_repeat_metrics.csv', index=False)
    summary.to_csv(out_dir/'fixed_split_repeat_summary.csv', index=False)
    pd.DataFrame(pred_rows).to_csv(out_dir/'fixed_split_repeat_predictions.csv', index=False)
    pd.DataFrame(bias_rows).to_csv(out_dir/'fixed_split_repeat_biases.csv', index=False)
    labels.to_csv(out_dir/'common_gene_labels.csv', index=False)
    (out_dir/'run_notes.json').write_text(json.dumps({'label_csv':str(LABEL_CSV),'split_seed':args.split_seed,'model_seeds':model_seeds,'test_size':args.test_size,'n_genes':len(gene_order),'class_counts':labels['class'].value_counts().reindex(SHORT_LIST).fillna(0).astype(int).to_dict(),'base_order':base_order,'note':'Fixed stratified 80/20 split; model seeds change training randomness only, held-out test genes are fixed.'}, indent=2))

    print('\n=== Fixed 80/20 split repeat summary ===')
    print(summary.to_string(index=False))
    print(f'\n[save] {out_dir}')

if __name__ == '__main__':
    main()
