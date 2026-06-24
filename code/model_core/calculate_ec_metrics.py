#!/usr/bin/env python3
"""
Calculate complete metrics for all models on EC data.
"""

import pandas as pd
import numpy as np

# Load EC data metrics
ml_metrics = pd.read_csv('./Synechocystis sp/ml_metrics_per_fold.csv')
stacking_metrics = pd.read_csv('./Synechocystis sp/stacking_full5fold_metrics_per_fold.csv')

print("="*80)
print("EC DATA: COMPLETE METRICS FOR ALL MODELS")
print("="*80)

# ============== Traditional ML Models ==============
models_to_process = ['RandomForest', 'SVM', 'XGBoost', 'CNN', 'LSTM']

results = []

for model in models_to_process:
    model_data = ml_metrics[ml_metrics['method'] == model]

    acc_mean = model_data['accuracy'].mean()
    acc_std = model_data['accuracy'].std()
    prec_mean = model_data['precision'].mean()
    prec_std = model_data['precision'].std()
    rec_mean = model_data['recall'].mean()
    rec_std = model_data['recall'].std()
    f1_mean = model_data['f1'].mean()
    f1_std = model_data['f1'].std()
    auc_mean = model_data['auc'].mean()
    auc_std = model_data['auc'].std()

    results.append({
        'Model': model,
        'Accuracy_Mean': acc_mean,
        'Accuracy_Std': acc_std,
        'Precision_Mean': prec_mean,
        'Precision_Std': prec_std,
        'Recall_Mean': rec_mean,
        'Recall_Std': rec_std,
        'F1_Mean': f1_mean,
        'F1_Std': f1_std,
        'AUC_Mean': auc_mean,
        'AUC_Std': auc_std
    })

    print(f"\n{model}:")
    print(f"  Accuracy:  {acc_mean:.4f} ± {acc_std:.4f}")
    print(f"  Precision: {prec_mean:.4f} ± {prec_std:.4f}")
    print(f"  Recall:    {rec_mean:.4f} ± {rec_std:.4f}")
    print(f"  F1:        {f1_mean:.4f} ± {f1_std:.4f}")
    print(f"  AUC:       {auc_mean:.4f} ± {auc_std:.4f}")

# ============== Stacking ==============
print("\n" + "="*80)
print("Stacking:")
print("="*80)

stacking_data = stacking_metrics

acc_mean = stacking_data['accuracy'].mean()
acc_std = stacking_data['accuracy'].std()
prec_mean = stacking_data['precision'].mean()
prec_std = stacking_data['precision'].std()
rec_mean = stacking_data['recall'].mean()
rec_std = stacking_data['recall'].std()
f1_mean = stacking_data['f1'].mean()
f1_std = stacking_data['f1'].std()
auc_mean = stacking_data['auc'].mean()
auc_std = stacking_data['auc'].std()

results.append({
    'Model': 'Stacking',
    'Accuracy_Mean': acc_mean,
    'Accuracy_Std': acc_std,
    'Precision_Mean': prec_mean,
    'Precision_Std': prec_std,
    'Recall_Mean': rec_mean,
    'Recall_Std': rec_std,
    'F1_Mean': f1_mean,
    'F1_Std': f1_std,
    'AUC_Mean': auc_mean,
    'AUC_Std': auc_std
})

print(f"  Accuracy:  {acc_mean:.4f} ± {acc_std:.4f}")
print(f"  Precision: {prec_mean:.4f} ± {prec_std:.4f}")
print(f"  Recall:    {rec_mean:.4f} ± {rec_std:.4f}")
print(f"  F1:        {f1_mean:.4f} ± {f1_std:.4f}")
print(f"  AUC:       {auc_mean:.4f} ± {auc_std:.4f}")

# ============== Transformer (Not tested on EC) ==============
print("\n" + "="*80)
print("Transformer:")
print("="*80)
print("  Status: ❌ Not tested on EC data")

results.append({
    'Model': 'Transformer',
    'Accuracy_Mean': np.nan,
    'Accuracy_Std': np.nan,
    'Precision_Mean': np.nan,
    'Precision_Std': np.nan,
    'Recall_Mean': np.nan,
    'Recall_Std': np.nan,
    'F1_Mean': np.nan,
    'F1_Std': np.nan,
    'AUC_Mean': np.nan,
    'AUC_Std': np.nan
})

# ============== Save Results ==============
results_df = pd.DataFrame(results)
results_df.to_csv('./Synechocystis sp/EC_ALL_MODELS_COMPLETE_METRICS.csv', index=False)

print("\n" + "="*80)
print("Results saved to: EC_ALL_MODELS_COMPLETE_METRICS.csv")
print("="*80)

# ============== Summary Table ==============
print("\n" + "="*80)
print("SUMMARY: All Models Complete Metrics on EC Data")
print("="*80)

summary_data = []
for _, row in results_df.iterrows():
    if pd.isna(row['F1_Mean']):
        summary_data.append({
            'Model': row['Model'],
            'Accuracy': 'N/A',
            'Precision': 'N/A',
            'Recall': 'N/A',
            'F1': 'N/A',
            'AUC': 'N/A'
        })
    else:
        summary_data.append({
            'Model': row['Model'],
            'Accuracy': f"{row['Accuracy_Mean']:.4f} ± {row['Accuracy_Std']:.4f}",
            'Precision': f"{row['Precision_Mean']:.4f} ± {row['Precision_Std']:.4f}",
            'Recall': f"{row['Recall_Mean']:.4f} ± {row['Recall_Std']:.4f}",
            'F1': f"{row['F1_Mean']:.4f} ± {row['F1_Std']:.4f}",
            'AUC': f"{row['AUC_Mean']:.4f} ± {row['AUC_Std']:.4f}"
        })

summary_df = pd.DataFrame(summary_data)
print(summary_df.to_string(index=False))

summary_df.to_csv('./Synechocystis sp/EC_ALL_MODELS_SUMMARY_METRICS.csv', index=False)
print("\nSummary saved to: EC_ALL_MODELS_SUMMARY_METRICS.csv")
