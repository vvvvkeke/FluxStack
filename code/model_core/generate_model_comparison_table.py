#!/usr/bin/env python3
"""
生成 EC vs No-EC 对比表格
展示: Baseline (XGBoost) vs Our Model (Stacking) 在两种条件下的性能
"""
import pandas as pd
import os

# ── EC 条件下的数据 ──
ec_data = {
    'XGBoost (Baseline)': {
        'F1': 0.9173,
        'F1_std': 0.0433,
        'AUC': 0.9475,
        'AUC_std': 0.0213,
    },
    'Stacking (Our Model)': {
        'F1': 0.9227,
        'F1_std': 0.0458,
        'AUC': 0.9580,
        'AUC_std': 0.0168,
    }
}

# ── No-EC 条件下的数据 ──
no_ec_data = {
    'XGBoost (Baseline)': {
        'F1': 0.7235,
        'F1_std': 0.1028,
        'AUC': 0.7467,
        'AUC_std': 0.1156,
    },
    'Stacking (Our Model)': {
        'F1': 0.7566,
        'F1_std': 0.0879,
        'AUC': 0.7480,
        'AUC_std': 0.1147,
    }
}

# ── 构建对比表格 ──
print("\n" + "="*100)
print("TABLE: Enzyme-Constrained vs Non-Enzyme-Constrained Flux Sampling")
print("="*100)

print("\n┌─ WITH ENZYME CONSTRAINT (EC) ─────────────────────────────────────────────────────────┐")
print("│")
print("│  Model                          │    F1-Score    │    AUC-ROC     │  Improvement")
print("│  ─────────────────────────────────────────────────────────────────────────────────────")
for model, metrics in ec_data.items():
    f1_str = f"{metrics['F1']:.4f} ± {metrics['F1_std']:.4f}"
    auc_str = f"{metrics['AUC']:.4f} ± {metrics['AUC_std']:.4f}"
    print(f"│  {model:30s}  │  {f1_str:14s}  │  {auc_str:14s}  │")

delta_f1_ec = ec_data['Stacking (Our Model)']['F1'] - ec_data['XGBoost (Baseline)']['F1']
delta_auc_ec = ec_data['Stacking (Our Model)']['AUC'] - ec_data['XGBoost (Baseline)']['AUC']
print(f"│  ─────────────────────────────────────────────────────────────────────────────────────")
print(f"│  Δ (Stacking - XGBoost)         │  +{delta_f1_ec:+.4f}         │  +{delta_auc_ec:+.4f}        │")
print("│")
print("└─────────────────────────────────────────────────────────────────────────────────────────┘")

print("\n┌─ WITHOUT ENZYME CONSTRAINT (No-EC) ───────────────────────────────────────────────────┐")
print("│")
print("│  Model                          │    F1-Score    │    AUC-ROC     │  Improvement")
print("│  ─────────────────────────────────────────────────────────────────────────────────────")
for model, metrics in no_ec_data.items():
    f1_str = f"{metrics['F1']:.4f} ± {metrics['F1_std']:.4f}"
    auc_str = f"{metrics['AUC']:.4f} ± {metrics['AUC_std']:.4f}"
    print(f"│  {model:30s}  │  {f1_str:14s}  │  {auc_str:14s}  │")

delta_f1_no_ec = no_ec_data['Stacking (Our Model)']['F1'] - no_ec_data['XGBoost (Baseline)']['F1']
delta_auc_no_ec = no_ec_data['Stacking (Our Model)']['AUC'] - no_ec_data['XGBoost (Baseline)']['AUC']
print(f"│  ─────────────────────────────────────────────────────────────────────────────────────")
print(f"│  Δ (Stacking - XGBoost)         │  +{delta_f1_no_ec:+.4f}         │  +{delta_auc_no_ec:+.4f}        │")
print("│")
print("└─────────────────────────────────────────────────────────────────────────────────────────┘")

print("\n┌─ ENZYME CONSTRAINT IMPACT (EC vs No-EC) ──────────────────────────────────────────────┐")
print("│")
print("│  Model                          │  F1 Drop (%)   │  AUC Drop (%)  │  Robustness")
print("│  ─────────────────────────────────────────────────────────────────────────────────────")

for model in ['XGBoost (Baseline)', 'Stacking (Our Model)']:
    f1_drop = (1 - no_ec_data[model]['F1'] / ec_data[model]['F1']) * 100
    auc_drop = (1 - no_ec_data[model]['AUC'] / ec_data[model]['AUC']) * 100
    robustness = 100 - f1_drop  # 保留率
    print(f"│  {model:30s}  │  -{f1_drop:6.2f}%       │  -{auc_drop:6.2f}%       │  {robustness:6.2f}%")

print("│")
print("└─────────────────────────────────────────────────────────────────────────────────────────┘")

# ── 生成 CSV 表格 ──
print("\n\n" + "="*100)
print("Generating CSV summary table...")
print("="*100)

summary_data = []

# EC 行
summary_data.append({
    'Condition': 'With Enzyme Constraint (EC)',
    'Model': 'XGBoost (Baseline)',
    'F1-Score': f"{ec_data['XGBoost (Baseline)']['F1']:.4f} ± {ec_data['XGBoost (Baseline)']['F1_std']:.4f}",
    'AUC-ROC': f"{ec_data['XGBoost (Baseline)']['AUC']:.4f} ± {ec_data['XGBoost (Baseline)']['AUC_std']:.4f}",
})

summary_data.append({
    'Condition': 'With Enzyme Constraint (EC)',
    'Model': 'Stacking (Our Model)',
    'F1-Score': f"{ec_data['Stacking (Our Model)']['F1']:.4f} ± {ec_data['Stacking (Our Model)']['F1_std']:.4f}",
    'AUC-ROC': f"{ec_data['Stacking (Our Model)']['AUC']:.4f} ± {ec_data['Stacking (Our Model)']['AUC_std']:.4f}",
})

summary_data.append({
    'Condition': 'With Enzyme Constraint (EC)',
    'Model': 'Δ (Stacking - XGBoost)',
    'F1-Score': f"+{delta_f1_ec:.4f}",
    'AUC-ROC': f"+{delta_auc_ec:.4f}",
})

# No-EC 行
summary_data.append({
    'Condition': 'Without Enzyme Constraint (No-EC)',
    'Model': 'XGBoost (Baseline)',
    'F1-Score': f"{no_ec_data['XGBoost (Baseline)']['F1']:.4f} ± {no_ec_data['XGBoost (Baseline)']['F1_std']:.4f}",
    'AUC-ROC': f"{no_ec_data['XGBoost (Baseline)']['AUC']:.4f} ± {no_ec_data['XGBoost (Baseline)']['AUC_std']:.4f}",
})

summary_data.append({
    'Condition': 'Without Enzyme Constraint (No-EC)',
    'Model': 'Stacking (Our Model)',
    'F1-Score': f"{no_ec_data['Stacking (Our Model)']['F1']:.4f} ± {no_ec_data['Stacking (Our Model)']['F1_std']:.4f}",
    'AUC-ROC': f"{no_ec_data['Stacking (Our Model)']['AUC']:.4f} ± {no_ec_data['Stacking (Our Model)']['AUC_std']:.4f}",
})

summary_data.append({
    'Condition': 'Without Enzyme Constraint (No-EC)',
    'Model': 'Δ (Stacking - XGBoost)',
    'F1-Score': f"+{delta_f1_no_ec:.4f}",
    'AUC-ROC': f"+{delta_auc_no_ec:.4f}",
})

df_summary = pd.DataFrame(summary_data)
out_path = "Synechocystis sp/model_comparison_ec_vs_no_ec.csv"
df_summary.to_csv(out_path, index=False)
print(f"\nSaved to: {out_path}\n")
print(df_summary.to_string(index=False))

# ── 关键发现 ──
print("\n\n" + "="*100)
print("KEY FINDINGS")
print("="*100)
print(f"""
1. ENZYME CONSTRAINT IMPACT:
   • XGBoost (Baseline) F1 drop: {(1 - no_ec_data['XGBoost (Baseline)']['F1'] / ec_data['XGBoost (Baseline)']['F1']) * 100:.1f}%
   • Stacking (Our Model) F1 drop: {(1 - no_ec_data['Stacking (Our Model)']['F1'] / ec_data['Stacking (Our Model)']['F1']) * 100:.1f}%
   → Our Stacking model is MORE ROBUST to enzyme constraint removal (smaller drop)

2. MODEL IMPROVEMENT (Stacking vs XGBoost):
   • With EC:    F1 +{delta_f1_ec:.4f} ({delta_f1_ec/ec_data['XGBoost (Baseline)']['F1']*100:.1f}% relative)
   • Without EC: F1 +{delta_f1_no_ec:.4f} ({delta_f1_no_ec/no_ec_data['XGBoost (Baseline)']['F1']*100:.1f}% relative)
   → Stacking consistently outperforms baseline in both conditions

3. ENZYME CONSTRAINT NECESSITY:
   • EC data quality is CRITICAL: {(1 - no_ec_data['XGBoost (Baseline)']['F1'] / ec_data['XGBoost (Baseline)']['F1']) * 100:.1f}% performance drop without it
   • Our multi-model ensemble (Stacking) better compensates for data quality issues
""")
print("="*100 + "\n")
