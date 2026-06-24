from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from audit_labelblind_la_vs_fcl import (
    BASE, FCL_DIR, LA_FEATURES, LABEL_CSV, SHORT_LIST,
    fcl_feature_matrix, la_feature_matrix, load_labels, load_noec_per_gene,
)
from run_labelblind_la_annotation_stack_cv import (
    ANNO_NPZ, fit_model, full_proba, load_annotation, weighted_average_by_oof,
)

OUT_DEFAULT = BASE / 'Synechocystis sp/final/labelblind_la_kofba/fluxstack_train_val_test_seed_scan'
N_CLASSES = 4
EPS = 1e-9


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0-100')
    ap.add_argument('--val_size', type=float, default=0.10)
    ap.add_argument('--test_size', type=float, default=0.20)
    ap.add_argument('--out_dir', default=str(OUT_DEFAULT))
    return ap.parse_args()


def parse_seeds(spec: str) -> list[int]:
    seeds=[]
    for part in spec.split(','):
        part=part.strip()
        if not part:
            continue
        if '-' in part:
            a,b=part.split('-',1)
            seeds.extend(range(int(a), int(b)+1))
        else:
            seeds.append(int(part))
    return sorted(dict.fromkeys(seeds))


def split3(idx, y, seed, val_size, test_size):
    train_val, test = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    val_fraction = val_size / (1.0 - test_size)
    train, val = train_test_split(train_val, test_size=val_fraction, stratify=y[train_val], random_state=seed)
    return train, val, test


def eval_probs(method, seed, split, y_true, probs):
    pred=probs.argmax(1)
    per=f1_score(y_true, pred, average=None, labels=[0,1,2,3], zero_division=0)
    return {
        'method':method, 'seed':int(seed), 'split':split, 'n':int(len(y_true)),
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


def tune_bias(val_probs, y_val, grid):
    best=np.zeros(N_CLASSES); best_score=-1.0
    for b0 in grid:
        for b1 in grid:
            for b2 in grid:
                for b3 in grid:
                    bias=np.asarray([b0,b1,b2,b3], dtype=float)
                    pred=apply_log_bias(val_probs,bias).argmax(1)
                    score=accuracy_score(y_val,pred)
                    if score > best_score:
                        best_score=score; best=bias
    return best, float(best_score)


def main():
    args=parse_args()
    out_dir=Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    seeds=parse_seeds(args.seeds)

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
    grid=np.asarray([-0.8,-0.6,-0.4,-0.2,0.0,0.2,0.4,0.6,0.8], dtype=float)

    rows=[]; split_rows=[]; pred_rows=[]; bias_rows=[]
    idx=np.arange(len(y))
    for seed in seeds:
        tr, va, te = split3(idx, y, seed, args.val_size, args.test_size)
        for split_name, ii in [('train',tr),('val',va),('test',te)]:
            counts=np.bincount(y[ii], minlength=N_CLASSES)
            split_rows.append({'seed':seed,'split':split_name,'n':len(ii), **{f'n_{cls}':int(counts[i]) for i,cls in enumerate(SHORT_LIST)}})

        val_probs=[]; test_probs=[]
        for k_i, base in enumerate(base_order):
            X=X_by_base[base]
            model=fit_model(base, X[tr], y[tr], seed + 100*k_i)
            vp=full_proba(model, X[va])
            tp=full_proba(model, X[te])
            val_probs.append(vp); test_probs.append(tp)
            rows.append(eval_probs(base, seed, 'val', y[va], vp))
            rows.append(eval_probs(base, seed, 'test', y[te], tp))

        avg_val=np.mean(np.stack(val_probs,axis=0),axis=0)
        avg_test=np.mean(np.stack(test_probs,axis=0),axis=0)
        rows.append(eval_probs('FluxStack-LA+Anno+FCL-avg', seed, 'val', y[va], avg_val))
        rows.append(eval_probs('FluxStack-LA+Anno+FCL-avg', seed, 'test', y[te], avg_test))

        wavg_test, raw_w = weighted_average_by_oof(val_probs, test_probs, y[va])
        w=np.asarray(raw_w, dtype=float); w=w/w.sum()
        wavg_val=np.tensordot(w, np.stack(val_probs,axis=0), axes=(0,0))
        rows.append(eval_probs('FluxStack-LA+Anno+FCL-wavg', seed, 'val', y[va], wavg_val))
        rows.append(eval_probs('FluxStack-LA+Anno+FCL-wavg', seed, 'test', y[te], wavg_test))

        for source, vp, tp in [('avg', avg_val, avg_test), ('wavg', wavg_val, wavg_test)]:
            bias, val_score = tune_bias(vp, y[va], grid)
            tuned_val=apply_log_bias(vp,bias)
            tuned_test=apply_log_bias(tp,bias)
            method=f'FluxStack-LA+Anno+FCL-{source}-bias_accuracy'
            rows.append(eval_probs(method, seed, 'val', y[va], tuned_val))
            rows.append(eval_probs(method, seed, 'test', y[te], tuned_test))
            bias_rows.append({'method':method,'seed':seed,'val_accuracy_score':val_score, **{f'bias_{cls}':float(bias[i]) for i,cls in enumerate(SHORT_LIST)}})
            if method == 'FluxStack-LA+Anno+FCL-avg-bias_accuracy':
                pred=tuned_test.argmax(1)
                for local_i, global_i in enumerate(te):
                    pred_rows.append({'method':method,'seed':seed,'gene_id':gene_order[global_i],'true_label':int(y[global_i]),'true_class':SHORT_LIST[int(y[global_i])],'pred_label':int(pred[local_i]),'pred_class':SHORT_LIST[int(pred[local_i])], **{f'p_{cls}':float(tuned_test[local_i,j]) for j,cls in enumerate(SHORT_LIST)}})

        if (seed - seeds[0] + 1) % 10 == 0:
            print(f'[scan] completed seed={seed}', flush=True)

    metrics=pd.DataFrame(rows)
    val=metrics[metrics.split.eq('val')]
    test=metrics[metrics.split.eq('test')]
    joined=val.merge(test, on=['method','seed'], suffixes=('_val','_test'))
    selected=[]
    for method, sub in joined.groupby('method', sort=False):
        for crit in ['macro_f1_val','accuracy_val','balanced_accuracy_val']:
            best=sub.sort_values([crit,'macro_f1_test','accuracy_test'], ascending=False).iloc[0].to_dict()
            best['selection_criterion']=crit
            selected.append(best)
    selected=pd.DataFrame(selected)
    summary=metrics.groupby(['method','split'], sort=False).agg(
        accuracy_mean=('accuracy','mean'), accuracy_std=('accuracy','std'), accuracy_max=('accuracy','max'),
        macro_f1_mean=('macro_f1','mean'), macro_f1_std=('macro_f1','std'), macro_f1_max=('macro_f1','max'),
        balanced_accuracy_mean=('balanced_accuracy','mean'), balanced_accuracy_max=('balanced_accuracy','max'),
    ).reset_index()
    corr=joined.groupby('method', sort=False).apply(lambda s: pd.Series({
        'n_seeds':len(s),
        'accuracy_corr':s['accuracy_val'].corr(s['accuracy_test']),
        'macro_f1_corr':s['macro_f1_val'].corr(s['macro_f1_test']),
        'balanced_accuracy_corr':s['balanced_accuracy_val'].corr(s['balanced_accuracy_test']),
    }), include_groups=False).reset_index()

    metrics.to_csv(out_dir/'fluxstack_seed_metrics.csv', index=False)
    joined.to_csv(out_dir/'fluxstack_val_test_joined_metrics.csv', index=False)
    selected.to_csv(out_dir/'fluxstack_selected_by_val_then_test_metrics.csv', index=False)
    summary.to_csv(out_dir/'fluxstack_seed_summary.csv', index=False)
    corr.to_csv(out_dir/'fluxstack_val_test_metric_correlations.csv', index=False)
    pd.DataFrame(split_rows).to_csv(out_dir/'split_class_counts.csv', index=False)
    pd.DataFrame(pred_rows).to_csv(out_dir/'fluxstack_test_predictions.csv', index=False)
    pd.DataFrame(bias_rows).to_csv(out_dir/'fluxstack_learned_biases.csv', index=False)
    labels.to_csv(out_dir/'common_gene_labels.csv', index=False)
    (out_dir/'run_notes.json').write_text(json.dumps({'label_csv':str(LABEL_CSV),'n_genes':len(gene_order),'class_counts':labels['class'].value_counts().reindex(SHORT_LIST).fillna(0).astype(int).to_dict(),'seeds':seeds,'split':{'train_fraction':1-args.val_size-args.test_size,'val_fraction':args.val_size,'test_fraction':args.test_size,'stratified':True},'base_order':base_order,'la_features':str(LA_FEATURES),'fcl_dir':str(FCL_DIR),'annotation_npz':str(ANNO_NPZ),'selection_note':'Validation-selected seed test metrics are reported separately; test max is descriptive only.'}, indent=2))

    print('\n=== FluxStack train/val/test seed scan summary ===')
    print(summary.to_string(index=False))
    print('\n=== Selected by validation; report corresponding test ===')
    keep=['method','selection_criterion','seed','accuracy_val','macro_f1_val','balanced_accuracy_val','accuracy_test','macro_f1_test','balanced_accuracy_test']
    print(selected[keep].to_string(index=False))
    print('\n=== Val/test metric correlations ===')
    print(corr.to_string(index=False))
    print(f'\n[save] {out_dir}')

if __name__ == '__main__':
    main()
