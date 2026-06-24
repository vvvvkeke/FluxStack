from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch_geometric.loader import DataLoader

from train_4class_gnn import (
    DATA_DIR, PREFIX, SAGE4Class, FocalLoss, N_CLASSES, SHORT,
    align_flux_to_ecgem_rxns, build_gene_graph, load_labels as _unused,
    load_model_for_graphs, load_per_gene_flux,
)
from synechocystis_stacking_4class import build_feature_matrix

import xgboost as xgb

BASE = Path('/home/huangjiesheng/flux_sampling')
OUT_DIR = BASE / 'Synechocystis sp/final/labelblind_la_kofba/original_fluxstack_retrain_gnn_fixed161'
LABEL_CSV = BASE / 'Synechocystis sp/figures/source_data/fig4_crispri_threshold_state_heatmap_row_order.csv'
DATA_DIR = BASE / 'data/synechocystis_crispri_full'
PREFIX = 'syn_323_alloc'
META_NPZ = BASE / 'data/synechocystis_crispri_full/syn_323_alloc_metadata.npz'
MODEL_JSON = BASE / 'Synechocystis sp/ecGEM_irr_enz_constraint.json'
SPLIT_SEED = 161
MODEL_SEEDS = list(range(5))
INNER_FOLDS = 4
EPOCHS = 30
BATCH_SIZE = 8
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CLASS_TO_ID = {c: i for i, c in enumerate(SHORT)}


def load_clean_labels(per_gene):
    labels = pd.read_csv(LABEL_CSV)
    labels = labels[labels['gene_id'].isin(per_gene)].copy()
    labels = labels[labels['threshold_class_short'].isin(CLASS_TO_ID)].copy()
    labels['y'] = labels['threshold_class_short'].map(CLASS_TO_ID).astype(int)
    labels['class'] = labels['threshold_class_short']
    return labels[['gene_id','y','class']].drop_duplicates('gene_id')


def class_weight(y_train):
    counts = np.bincount(y_train, minlength=N_CLASSES).clip(min=1)
    cw = (len(y_train) / (N_CLASSES * counts)) ** 0.5
    cw[np.argsort(counts)[0]] *= 2.0
    return torch.tensor(cw, dtype=torch.float32, device=DEVICE)


def train_gnn_predict(graphs, y, train_idx, eval_idx, seed, monitor_eval=True, tag=''):
    torch.manual_seed(seed)
    np.random.seed(seed)
    in_dim = graphs[0].x.shape[1]
    train_graphs = [graphs[i] for i in train_idx]
    eval_graphs = [graphs[i] for i in eval_idx]
    train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
    eval_loader = DataLoader(eval_graphs, batch_size=BATCH_SIZE, shuffle=False)
    model = SAGE4Class(
        in_dim, hidden=64, n_layers=2, dropout=0.3, n_classes=N_CLASSES,
        use_meanmax_pool=True, head_layers=2,
    ).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = FocalLoss(gamma=2.0, alpha=class_weight(y[train_idx]))
    best_metric = -1.0
    best_state = None
    for ep in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for batch in train_loader:
            batch = batch.to(DEVICE)
            opt.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.edge_weight, batch.batch)
            loss = crit(logits, batch.y)
            loss.backward()
            opt.step()
            total += float(loss.item())
        if monitor_eval:
            model.eval()
            preds=[]; trues=[]
            with torch.no_grad():
                for batch in eval_loader:
                    batch=batch.to(DEVICE)
                    logits=model(batch.x,batch.edge_index,batch.edge_weight,batch.batch)
                    preds.append(logits.argmax(1).cpu().numpy())
                    trues.append(batch.y.cpu().numpy())
            pred=np.concatenate(preds); true=np.concatenate(trues)
            metric=f1_score(true,pred,average='macro',labels=[0,1,2,3],zero_division=0)
            if metric > best_metric:
                best_metric = float(metric)
                best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        elif ep == EPOCHS:
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            best_metric = float('nan')
    model.load_state_dict(best_state)
    model.eval()
    probs=np.zeros((len(eval_idx), N_CLASSES), dtype=np.float32)
    cur=0
    with torch.no_grad():
        for batch in eval_loader:
            batch=batch.to(DEVICE)
            logits=model(batch.x,batch.edge_index,batch.edge_weight,batch.batch)
            p=F.softmax(logits,dim=1).cpu().numpy()
            probs[cur:cur+p.shape[0]]=p
            cur += p.shape[0]
    print(f'[gnn] {tag} seed={seed} best_macro={best_metric if monitor_eval else "final"}', flush=True)
    return probs


def make_xgb(seed):
    return xgb.XGBClassifier(
        objective='multi:softprob', num_class=N_CLASSES,
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.7, reg_lambda=1.0,
        random_state=seed, eval_metric='mlogloss', n_jobs=4, tree_method='hist',
    )


def sample_weights(y_train):
    counts=np.bincount(y_train,minlength=N_CLASSES).astype(float)
    weights=counts.sum()/(N_CLASSES*np.maximum(counts,1.0))
    return weights[y_train]


def full_proba(model, X):
    p=model.predict_proba(X)
    out=np.zeros((X.shape[0],N_CLASSES),dtype=np.float32)
    for j,c in enumerate(model.classes_):
        out[:,int(c)]=p[:,j]
    return out


def xgb_oof_test(X,y,train_idx,test_idx,seed):
    y_train=y[train_idx]
    oof=np.zeros((len(train_idx),N_CLASSES),dtype=np.float32)
    skf=StratifiedKFold(n_splits=INNER_FOLDS,shuffle=True,random_state=seed)
    for fold,(tr_rel,va_rel) in enumerate(skf.split(np.zeros(len(train_idx)),y_train),1):
        tr_abs=train_idx[tr_rel]; va_abs=train_idx[va_rel]
        m=make_xgb(seed+fold)
        m.fit(X[tr_abs],y[tr_abs],sample_weight=sample_weights(y[tr_abs]))
        oof[va_rel]=full_proba(m,X[va_abs])
    final=make_xgb(seed+1000)
    final.fit(X[train_idx],y[train_idx],sample_weight=sample_weights(y[train_idx]))
    return oof, full_proba(final,X[test_idx])


def eval_probs(y_true, probs):
    pred=probs.argmax(1)
    per=f1_score(y_true,pred,average=None,labels=[0,1,2,3],zero_division=0)
    return {
        'accuracy':accuracy_score(y_true,pred),
        'balanced_accuracy':balanced_accuracy_score(y_true,pred),
        'macro_f1':f1_score(y_true,pred,average='macro',labels=[0,1,2,3],zero_division=0),
        'weighted_f1':f1_score(y_true,pred,average='weighted',labels=[0,1,2,3],zero_division=0),
        **{f'f1_{c}':float(per[i]) for i,c in enumerate(SHORT)},
    }


def meta_lr(seed):
    return Pipeline([('scaler',StandardScaler()),('model',LogisticRegression(max_iter=3000,C=1.0,class_weight='balanced',random_state=seed))])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f'[device] {DEVICE}', flush=True)
    print('[load] flux data', flush=True)
    per_gene_diel=load_per_gene_flux(str(DATA_DIR), PREFIX)
    meta=np.load(META_NPZ, allow_pickle=True)
    sample_rxn_ids=list(meta['reaction_ids'])
    print('[load] ecGEM/graphs inputs', flush=True)
    S,r,lb,ub,ecgem_rxn_ids=load_model_for_graphs(str(MODEL_JSON))
    per_gene=align_flux_to_ecgem_rxns(per_gene_diel,sample_rxn_ids,ecgem_rxn_ids)
    labels=load_clean_labels(per_gene)
    gene_order=sorted(labels['gene_id'].tolist())
    labels=labels.set_index('gene_id').loc[gene_order].reset_index()
    y=labels['y'].to_numpy(np.int64)
    print(f'[load] genes={len(gene_order)} counts={labels["class"].value_counts().reindex(SHORT).to_dict()}', flush=True)
    print('[graph] build mfg/fcorr graphs once', flush=True)
    graphs_by_source={}
    for source in ['mfg','flux_corr']:
        t0=time.time(); graphs=[]
        for i,g in enumerate(gene_order):
            data=build_gene_graph(g,per_gene[g],S,r,lb,ub,edge_source=source,topk=50,node_features='extended')
            data.y=torch.tensor(int(y[i]),dtype=torch.long)
            data.gene_id=g
            graphs.append(data)
            if (i+1)%100==0:
                print(f'[graph] {source} {i+1}/{len(gene_order)}', flush=True)
        graphs_by_source[source]=graphs
        print(f'[graph] {source} done {time.time()-t0:.1f}s', flush=True)
    X_flux=build_feature_matrix(per_gene_diel, gene_order)
    splitter=StratifiedShuffleSplit(n_splits=1,test_size=0.20,random_state=SPLIT_SEED)
    train_idx,test_idx=next(splitter.split(np.zeros(len(y)),y))
    rows=[]; pred_rows=[]
    counts=[]
    for split_name,idx in [('train',train_idx),('test',test_idx)]:
        cc=np.bincount(y[idx],minlength=N_CLASSES)
        counts.append({'split':split_name,'n':len(idx),**{f'n_{c}':int(cc[i]) for i,c in enumerate(SHORT)}})
    pd.DataFrame(counts).to_csv(OUT_DIR/'split_class_counts.csv',index=False)
    for model_seed in MODEL_SEEDS:
        print(f'\n[repeat] model_seed={model_seed}', flush=True)
        oof_parts=[]; test_parts=[]
        for source, name in [('mfg','GNN_mfg'),('flux_corr','GNN_fcorr')]:
            y_train=y[train_idx]
            oof=np.zeros((len(train_idx),N_CLASSES),dtype=np.float32)
            skf=StratifiedKFold(n_splits=INNER_FOLDS,shuffle=True,random_state=SPLIT_SEED*1000+model_seed)
            for fold,(tr_rel,va_rel) in enumerate(skf.split(np.zeros(len(train_idx)),y_train),1):
                tr_abs=train_idx[tr_rel]; va_abs=train_idx[va_rel]
                oof[va_rel]=train_gnn_predict(graphs_by_source[source],y,tr_abs,va_abs,seed=10000*model_seed+1000*fold+(0 if source=='mfg' else 500),monitor_eval=True,tag=f'{name}/oof{fold}')
            testp=train_gnn_predict(graphs_by_source[source],y,train_idx,test_idx,seed=10000*model_seed+(0 if source=='mfg' else 500),monitor_eval=False,tag=f'{name}/test')
            oof_parts.append(oof); test_parts.append(testp)
            m=eval_probs(y[test_idx],testp)
            rows.append({'method':name,'split_seed':SPLIT_SEED,'model_seed':model_seed,**m})
            print(f'[base-test] {name} seed={model_seed} acc={m["accuracy"]:.3f} macroF1={m["macro_f1"]:.3f}', flush=True)
        xoof,xtest=xgb_oof_test(X_flux,y,train_idx,test_idx,seed=20000+model_seed)
        oof_parts.append(xoof); test_parts.append(xtest)
        m=eval_probs(y[test_idx],xtest)
        rows.append({'method':'XGB_flux','split_seed':SPLIT_SEED,'model_seed':model_seed,**m})
        print(f'[base-test] XGB_flux seed={model_seed} acc={m["accuracy"]:.3f} macroF1={m["macro_f1"]:.3f}', flush=True)
        X_meta_train=np.hstack(oof_parts); X_meta_test=np.hstack(test_parts)
        meta=meta_lr(model_seed)
        meta.fit(X_meta_train,y[train_idx])
        probs=meta.predict_proba(X_meta_test)
        method='OriginalFluxStack-retrainedGNN-GNNmfg+GNNfcorr+XGBflux-metaLR'
        m=eval_probs(y[test_idx],probs)
        rows.append({'method':method,'split_seed':SPLIT_SEED,'model_seed':model_seed,**m})
        pred=probs.argmax(1)
        for local_i,global_i in enumerate(test_idx):
            pred_rows.append({'method':method,'split_seed':SPLIT_SEED,'model_seed':model_seed,'gene_id':gene_order[global_i],'true_label':int(y[global_i]),'true_class':SHORT[int(y[global_i])],'pred_label':int(pred[local_i]),'pred_class':SHORT[int(pred[local_i])],**{f'p_{c}':float(probs[local_i,j]) for j,c in enumerate(SHORT)}})
        print(f'[STACK-TEST] model_seed={model_seed} acc={m["accuracy"]:.3f} bacc={m["balanced_accuracy"]:.3f} macroF1={m["macro_f1"]:.3f}', flush=True)
        pd.DataFrame(rows).to_csv(OUT_DIR/'retrained_gnn_fixed161_metrics.csv',index=False)
        pd.DataFrame(pred_rows).to_csv(OUT_DIR/'retrained_gnn_fixed161_predictions.csv',index=False)
    metrics=pd.DataFrame(rows)
    summary=metrics.groupby('method',sort=False).agg(['mean','std','min','max']).reset_index()
    summary.columns=['_'.join([str(x) for x in col if x]).rstrip('_') if isinstance(col,tuple) else str(col) for col in summary.columns]
    summary.to_csv(OUT_DIR/'retrained_gnn_fixed161_summary.csv',index=False)
    labels.to_csv(OUT_DIR/'common_gene_labels.csv',index=False)
    (OUT_DIR/'run_notes.json').write_text(json.dumps({'split_seed':SPLIT_SEED,'model_seeds':MODEL_SEEDS,'epochs':EPOCHS,'inner_folds':INNER_FOLDS,'architecture':'Retrain GNN_mfg and GNN_fcorr inside train for each repeat; XGB_flux OOF; balanced LogisticRegression meta-stacker; fixed held-out 20% test.'},indent=2))
    print('\n=== retrained GNN fixed161 summary ===', flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f'\n[save] {OUT_DIR}', flush=True)

if __name__=='__main__':
    main()
