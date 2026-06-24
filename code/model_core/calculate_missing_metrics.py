#!/usr/bin/env python3
"""
Calculate complete metrics (Accuracy, Precision, Recall, F1) for XGBoost, LSTM, Stacking
from their prediction files on No-EC data.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

# Load predictions
ml_pred = pd.read_csv('./Synechocystis sp/no_ec_ablation/ml_predictions.csv')
lstm_gnn_mfg = pd.read_csv('./Synechocystis sp/no_ec_ablation/lstm_gnn_matched5_mfg_predictions.csv')
lstm_gnn_fcorr = pd.read_csv('./Synechocystis sp/no_ec_ablation/lstm_gnn_matched5_fcorr_predictions.csv')
stacking_pred = pd.read_csv('./Synechocystis sp/no_ec_ablation/stacking_no_ec_predictions.csv')

print("="*80)
print("CALCULATING COMPLETE METRICS FOR XGBoost, LSTM, Stacking")
print("="*80)

# ============== XGBoost ==============
print("\n" + "="*80)
print("XGBoost Metrics")
print("="*80)

xgb_data = ml_pred[ml_pred['method'] == 'XGBoost'].copy()
xgb_results = []

for fold in range(1, 6):
    fold_data = xgb_data[xgb_data['fold'] == fold]
    y_true = fold_data['true_label'].values
    y_pred = fold_data['prediction'].values
    y_prob = fold_data['probability'].values

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except:
        auc = 0.5

    xgb_results.append({
        'fold': fold,
        'model': 'XGBoost',
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'auc': auc
    })

    print(f"Fold {fold}: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}, AUC={auc:.4f}")

xgb_df = pd.DataFrame(xgb_results)
print(f"\nXGBoost Summary:")
print(f"  Accuracy:  {xgb_df['accuracy'].mean():.4f} ± {xgb_df['accuracy'].std():.4f}")
print(f"  Precision: {xgb_df['precision'].mean():.4f} ± {xgb_df['precision'].std():.4f}")
print(f"  Recall:    {xgb_df['recall'].mean():.4f} ± {xgb_df['recall'].std():.4f}")
print(f"  F1:        {xgb_df['f1'].mean():.4f} ± {xgb_df['f1'].std():.4f}")
print(f"  AUC:       {xgb_df['auc'].mean():.4f} ± {xgb_df['auc'].std():.4f}")

# ============== LSTM ==============
print("\n" + "="*80)
print("LSTM Metrics")
print("="*80)

lstm_results = []

for fold in range(1, 6):
    fold_data = lstm_gnn_mfg[lstm_gnn_mfg['fold'] == fold]
    y_true = fold_data['true_label'].values
    y_pred = fold_data['prediction'].values
    y_prob = fold_data['probability'].values

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except:
        auc = 0.5

    lstm_results.append({
        'fold': fold,
        'model': 'LSTM',
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'auc': auc
    })

    print(f"Fold {fold}: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}, AUC={auc:.4f}")

lstm_df = pd.DataFrame(lstm_results)
print(f"\nLSTM Summary:")
print(f"  Accuracy:  {lstm_df['accuracy'].mean():.4f} ± {lstm_df['accuracy'].std():.4f}")
print(f"  Precision: {lstm_df['precision'].mean():.4f} ± {lstm_df['precision'].std():.4f}")
print(f"  Recall:    {lstm_df['recall'].mean():.4f} ± {lstm_df['recall'].std():.4f}")
print(f"  F1:        {lstm_df['f1'].mean():.4f} ± {lstm_df['f1'].std():.4f}")
print(f"  AUC:       {lstm_df['auc'].mean():.4f} ± {lstm_df['auc'].std():.4f}")

# ============== Stacking ==============
print("\n" + "="*80)
print("Stacking Metrics")
print("="*80)

stacking_results = []

for fold in range(1, 6):
    fold_data = stacking_pred[stacking_pred['fold'] == fold]
    y_true = fold_data['true_label'].values
    y_pred = fold_data['prediction'].values
    y_prob = fold_data['probability'].values

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except:
        auc = 0.5

    stacking_results.append({
        'fold': fold,
        'model': 'Stacking',
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'auc': auc
    })

    print(f"Fold {fold}: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}, AUC={auc:.4f}")

stacking_df = pd.DataFrame(stacking_results)
print(f"\nStacking Summary:")
print(f"  Accuracy:  {stacking_df['accuracy'].mean():.4f} ± {stacking_df['accuracy'].std():.4f}")
print(f"  Precision: {stacking_df['precision'].mean():.4f} ± {stacking_df['precision'].std():.4f}")
print(f"  Recall:    {stacking_df['recall'].mean():.4f} ± {stacking_df['recall'].std():.4f}")
print(f"  F1:        {stacking_df['f1'].mean():.4f} ± {stacking_df['f1'].std():.4f}")
print(f"  AUC:       {stacking_df['auc'].mean():.4f} ± {stacking_df['auc'].std():.4f}")

# ============== Save Results ==============
all_results = pd.concat([xgb_df, lstm_df, stacking_df], ignore_index=True)
all_results.to_csv('./Synechocystis sp/no_ec_ablation/xgb_lstm_stacking_complete_metrics_per_fold.csv', index=False)

print("\n" + "="*80)
print("Results saved to: xgb_lstm_stacking_complete_metrics_per_fold.csv")
print("="*80)

# ============== Summary Table ==============
print("\n" + "="*80)
print("SUMMARY: All Models Complete Metrics on No-EC Data")
print("="*80)

summary_data = []

for model_name, df in [('XGBoost', xgb_df), ('LSTM', lstm_df), ('Stacking', stacking_df)]:
    summary_data.append({
        'Model': model_name,
        'Accuracy': f"{df['accuracy'].mean():.4f} ± {df['accuracy'].std():.4f}",
        'Precision': f"{df['precision'].mean():.4f} ± {df['precision'].std():.4f}",
        'Recall': f"{df['recall'].mean():.4f} ± {df['recall'].std():.4f}",
        'F1': f"{df['f1'].mean():.4f} ± {df['f1'].std():.4f}",
        'AUC': f"{df['auc'].mean():.4f} ± {df['auc'].std():.4f}"
    })

summary_df = pd.DataFrame(summary_data)
print(summary_df.to_string(index=False))

summary_df.to_csv('./Synechocystis sp/no_ec_ablation/xgb_lstm_stacking_summary_metrics.csv', index=False)
print("\nSummary saved to: xgb_lstm_stacking_summary_metrics.csv")
