#!/usr/bin/env python3
"""
Diel ecFBA 模拟结果可视化 (v2 — 全面升级版)
=============================================
Fig D1: Diel vs CL 基因必需性散点图 (修复幽灵标签)
Fig D2: 昼夜生物量分配柱状图 (修复 WT 硬编码)
Fig D3: 混淆矩阵 + CL vs Diel 预测性能对比
Fig D4: 模型架构示意图 (纯静态, 已标注)
Fig D5: Growth ratio 分布直方图 (含数据同质化预警)
Fig D6: CDF + 分类饼图 (修复文本重叠)
Fig D7: dFBA 时间动态曲线 (新增, 昼夜阴影 + 双Y轴)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings("ignore")

# ── 全局样式 ──
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# ── 配色 ──
C_DAY = '#F4A460'
C_NIGHT = '#4682B4'
C_ESSENTIAL = '#D32F2F'
C_NONESS = '#388E3C'
C_DARK_LETHAL = '#FF8F00'
C_ORPHAN = '#9E9E9E'
# 昼夜阴影
C_DAY_BG = '#FFF9C4'
C_NIGHT_BG = '#E0E0E0'

OUT_DIR = "Synechocystis sp/figures/biology_analysis"
DATA_DIR = "Synechocystis sp/diel_analysis"

# ============================================================================
# Data Loading + Validation (第三部分: 数据同质化预警)
# ============================================================================
def load_data():
    """加载 diel 分析数据, 并执行数据同质化检查。"""
    comp = pd.read_csv(os.path.join(DATA_DIR, "diel_vs_cl_comparison.csv"))
    # 清理极小浮点数 → 0
    for col in ['ko_diel_biomass', 'ko_cl_biomass', 'growth_ratio', 'growth_ratio_cl',
                'ko_day_biomass', 'ko_night_biomass']:
        comp[col] = comp[col].apply(lambda x: 0.0 if abs(x) < 1e-6 else x)

    # 加载实验标签
    ess_genes, noness_genes = set(), set()
    for path, target in [("Synechocystis sp/essential_genes.txt", ess_genes),
                         ("Synechocystis sp/non_essential_genes.txt", noness_genes)]:
        if os.path.exists(path):
            with open(path) as f:
                target.update(l.strip() for l in f if l.strip())

    comp['exp_label'] = comp['gene_id'].apply(
        lambda g: 'essential' if g in ess_genes else ('non_essential' if g in noness_genes else 'unknown'))

    # ── 数据同质化预警 ──
    _check_data_homogeneity(comp)

    return comp


def _check_data_homogeneity(comp):
    """
    检查 Diel 和 CL growth ratio 是否完全一致。
    如果两列绝对误差极小, 说明上游 FBA 参数可能有问题。
    """
    diff = (comp['growth_ratio'] - comp['growth_ratio_cl']).abs()
    max_diff = diff.max()
    mean_diff = diff.mean()
    n_identical = (diff < 1e-6).sum()
    n_total = len(comp)

    if n_identical == n_total or max_diff < 1e-4:
        print("\n" + "=" * 72)
        print("  WARNING: Diel and CL growth ratios are perfectly identical.")
        print("  Please check upstream FBA simulation parameters")
        print("  (e.g., night maintenance constraints, photon blocking).")
        print("=" * 72 + "\n")
    elif n_identical / n_total > 0.9:
        print(f"\n  Note: {n_identical}/{n_total} genes have identical Diel/CL ratios "
              f"(max_diff={max_diff:.6f}). This is expected if most genes are "
              f"core-essential or fully non-essential in both conditions.\n")
    else:
        print(f"  Data check OK: {n_total - n_identical}/{n_total} genes differ "
              f"between Diel and CL (max_diff={max_diff:.4f})")


# ============================================================================
# Fig D1: Diel vs CL Growth Ratio Scatter (修复幽灵标签)
# ============================================================================
def plot_fig_d1(comp):
    """散点图: X=CL growth ratio, Y=Diel growth ratio, 颜色=分类。
    只有当数据中真实存在某类基因时, 才绘制对应的标签和注释。"""
    fig, ax = plt.subplots(figsize=(7, 6))

    cat_config = {
        'core_essential':     {'color': C_ESSENTIAL,   'marker': 'o', 'zorder': 3},
        'non_essential':      {'color': C_NONESS,      'marker': 's', 'zorder': 3},
        'dark_induced_lethal':{'color': C_DARK_LETHAL, 'marker': '^', 'zorder': 4},
        'light_specific_essential': {'color': '#7B1FA2', 'marker': 'D', 'zorder': 4},
    }

    present_cats = set()
    for cat, cfg in cat_config.items():
        sub = comp[comp['category'] == cat]
        if len(sub) == 0:
            continue
        present_cats.add(cat)
        ax.scatter(sub['growth_ratio_cl'], sub['growth_ratio'],
                   c=cfg['color'], marker=cfg['marker'], s=50, alpha=0.7,
                   edgecolors='white', linewidths=0.5,
                   label=f"{cat} (n={len(sub)})", zorder=cfg['zorder'])

    # 对角线 + 阈值线
    ax.plot([0, 1.05], [0, 1.05], 'k--', alpha=0.3, lw=1, zorder=1)
    ax.axhline(0.01, color=C_ESSENTIAL, ls=':', alpha=0.5, lw=0.8)
    ax.axvline(0.01, color=C_ESSENTIAL, ls=':', alpha=0.5, lw=0.8)

    # 条件标注: 只有数据中存在该类基因时才显示文字
    if 'dark_induced_lethal' in present_cats:
        ax.text(0.5, 0.005, 'Dark-Induced Lethal\n(CL viable, Diel lethal)',
                ha='center', va='top', fontsize=8, color=C_DARK_LETHAL, style='italic')
    if 'light_specific_essential' in present_cats:
        ax.text(0.005, 0.5, 'Light-Specific\nEssential', ha='left', va='center',
                fontsize=8, color='#7B1FA2', style='italic', rotation=90)

    ax.set_xlabel('Growth Ratio (Continuous Light KO / WT)')
    ax.set_ylabel('Growth Ratio (Diel KO / WT)')
    ax.set_title('Gene Essentiality: Diel vs Continuous Light')
    ax.set_xlim(-0.02, 1.08)
    ax.set_ylim(-0.02, 1.08)
    ax.legend(loc='upper left', framealpha=0.9)
    ax.set_aspect('equal')

    _save(fig, "diel_d1_scatter_diel_vs_cl")
    return fig


# ============================================================================
# Fig D2: Day vs Night Biomass Breakdown (修复 WT 硬编码)
# ============================================================================
# WT 默认参数 (来自 diel_ecfba.py 的 WT 优化结果)
WT_DEFAULTS = {
    'wt_diel_biomass': 0.3967,
    'wt_day_biomass': 0.7213,
    'wt_night_biomass': 0.0721,
}

def plot_fig_d2(comp):
    """非必需基因 KO 后的 Day/Night 生物量分配柱状图。
    WT 基准通过显式查找或使用默认值获取, 不依赖 iloc[0]。"""
    noness = comp[comp['category'] == 'non_essential'].copy()
    noness = noness.sort_values('growth_ratio', ascending=True).reset_index(drop=True)

    # 只展示有明显变化的基因 (growth_ratio < 0.999)
    varied = noness[noness['growth_ratio'] < 0.999].copy()
    if len(varied) == 0:
        varied = noness.head(20)

    # ── 安全获取 WT 基准 ──
    wt_row = comp[comp['gene_id'] == 'WT']
    if len(wt_row) > 0:
        wt_day = wt_row.iloc[0]['ko_day_biomass']
        wt_night = wt_row.iloc[0]['ko_night_biomass']
    else:
        # 没有 WT 行 → 使用 wt_diel_biomass 列 + 默认比例
        wt_total = comp['wt_diel_biomass'].iloc[0] if 'wt_diel_biomass' in comp.columns else WT_DEFAULTS['wt_diel_biomass']
        wt_day = WT_DEFAULTS['wt_day_biomass']
        wt_night = WT_DEFAULTS['wt_night_biomass']
        print("  Note: No 'WT' row found in data. Using default WT biomass values.")

    fig, ax = plt.subplots(figsize=(10, 5))

    genes = ['WT'] + list(varied['gene_id'])
    day_vals = [wt_day] + list(varied['ko_day_biomass'])
    night_vals = [wt_night] + list(varied['ko_night_biomass'])

    x = np.arange(len(genes))
    w = 0.6

    ax.bar(x, day_vals, w, label='Day Biomass', color=C_DAY, edgecolor='white', lw=0.5)
    ax.bar(x, night_vals, w, bottom=day_vals, label='Night Biomass', color=C_NIGHT, edgecolor='white', lw=0.5)

    # WT 标注框
    ax.bar(0, day_vals[0] + night_vals[0], w, fill=False, edgecolor='black', lw=1.5, ls='--')

    ax.set_xticks(x)
    ax.set_xticklabels(genes, rotation=60, ha='right', fontsize=8)
    ax.set_ylabel('Biomass Flux (mmol/gDW/h)')
    ax.set_title('Day/Night Biomass Allocation After Gene KO')
    ax.legend(loc='upper right')

    _save(fig, "diel_d2_day_night_biomass")
    return fig


# ============================================================================
# Fig D3: Confusion Matrix + CL vs Diel Performance
# ============================================================================
def _calc_metrics(tp, fp, fn, tn):
    """计算分类指标。"""
    total = tp + fp + fn + tn
    acc = (tp + tn) / total if total > 0 else 0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    denom = np.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0
    return {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1, 'MCC': mcc}


def plot_fig_d3(comp):
    """混淆矩阵: Diel 模型预测 vs 实验标签。"""
    known = comp[comp['exp_label'] != 'unknown'].copy()
    known['pred_ess'] = known['is_essential_diel']
    known['exp_ess'] = known['exp_label'] == 'essential'

    tp = ((known['pred_ess']) & (known['exp_ess'])).sum()
    fp = ((known['pred_ess']) & (~known['exp_ess'])).sum()
    fn = ((~known['pred_ess']) & (known['exp_ess'])).sum()
    tn = ((~known['pred_ess']) & (~known['exp_ess'])).sum()
    cm = np.array([[tp, fp], [fn, tn]])
    diel_m = _calc_metrics(tp, fp, fn, tn)

    # CL metrics
    known['pred_ess_cl'] = known['is_essential_cl']
    tp_cl = ((known['pred_ess_cl']) & (known['exp_ess'])).sum()
    fp_cl = ((known['pred_ess_cl']) & (~known['exp_ess'])).sum()
    fn_cl = ((~known['pred_ess_cl']) & (known['exp_ess'])).sum()
    tn_cl = ((~known['pred_ess_cl']) & (~known['exp_ess'])).sum()
    cl_m = _calc_metrics(tp_cl, fp_cl, fn_cl, tn_cl)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={'width_ratios': [1, 1.3]})

    # --- 左: 混淆矩阵 ---
    ax = axes[0]
    cmap = LinearSegmentedColormap.from_list('rg', ['#FFEBEE', '#D32F2F'])
    ax.imshow(cm, cmap=cmap, aspect='auto')
    for i in range(2):
        for j in range(2):
            color = 'white' if cm[i, j] > cm.max() * 0.6 else 'black'
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    fontsize=18, fontweight='bold', color=color)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Essential\n(experimental)', 'Non-essential\n(experimental)'], fontsize=10)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Essential\n(predicted)', 'Non-essential\n(predicted)'], fontsize=10)
    ax.set_title('Diel Model vs Experimental Labels')

    stats_text = "\n".join(f"{k:>9s} = {v:.3f}" for k, v in diel_m.items())
    ax.text(1.15, 0.5, stats_text, transform=ax.transAxes, fontsize=11,
            va='center', ha='left', family='monospace',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.8))

    # --- 右: CL vs Diel 柱状图 ---
    ax2 = axes[1]
    metrics = list(diel_m.keys())
    diel_vals = list(diel_m.values())
    cl_vals = [cl_m[k] for k in metrics]

    xpos = np.arange(len(metrics))
    w = 0.35
    ax2.bar(xpos - w/2, cl_vals, w, label='Continuous Light FBA', color='#90CAF9', edgecolor='white')
    ax2.bar(xpos + w/2, diel_vals, w, label='Diel ecFBA', color=C_NIGHT, edgecolor='white')

    for i, (cv, dv) in enumerate(zip(cl_vals, diel_vals)):
        ax2.text(i - w/2, cv + 0.01, f'{cv:.2f}', ha='center', va='bottom', fontsize=9, color='#1565C0')
        ax2.text(i + w/2, dv + 0.01, f'{dv:.2f}', ha='center', va='bottom', fontsize=9, color='#0D47A1')

    ax2.set_xticks(xpos)
    ax2.set_xticklabels(metrics)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel('Score')
    ax2.set_title('Essentiality Prediction: CL vs Diel Model')
    ax2.legend(loc='upper right')

    fig.tight_layout()
    _save(fig, "diel_d3_confusion_and_comparison")
    return fig


# ============================================================================
# Fig D4: Diel Model Architecture Schematic
# ============================================================================
def plot_fig_d4(comp):
    """
    纯静态示意图: 展示 Two-Phase Coupled Model 的架构。
    注意: 图中所有通量数值 (如 1000 µmol/gDW/h, 0.721 等) 均为硬编码的
    WT 参考值, 不随输入 CSV 数据变化。仅用于说明模型结构。
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # --- Day Phase Box ---
    day_box = mpatches.FancyBboxPatch((0.5, 3.5), 4.5, 3.8, boxstyle="round,pad=0.2",
                                       facecolor='#FFF8E1', edgecolor=C_DAY, lw=2.5)
    ax.add_patch(day_box)
    ax.text(2.75, 7.0, 'DAY PHASE (12h)', ha='center', va='center', fontsize=14,
            fontweight='bold', color='#E65100')

    day_items = [
        ('Photon uptake', '1000 \u00b5mol/gDW/h', 0.8),
        ('CO\u2082 fixation', '3.7 mmol/gDW/h', 1.3),
        ('Glycogen synthesis', '\u2192 Storage Pool', 1.8),
        ('Biomass_Day', '0.721 mmol/gDW/h', 2.3),
        ('Enzyme pool', '\u03a3(v/kcat) \u2264 0.5', 2.8),
    ]
    for label, val, dy in day_items:
        ax.text(1.0, 7.0 - dy, f'\u2022 {label}', fontsize=9, va='center')
        ax.text(4.5, 7.0 - dy, val, fontsize=9, va='center', ha='right', color='#BF360C', family='monospace')

    # --- Night Phase Box ---
    night_box = mpatches.FancyBboxPatch((7.0, 3.5), 4.5, 3.8, boxstyle="round,pad=0.2",
                                         facecolor='#E3F2FD', edgecolor=C_NIGHT, lw=2.5)
    ax.add_patch(night_box)
    ax.text(9.25, 7.0, 'NIGHT PHASE (12h)', ha='center', va='center', fontsize=14,
            fontweight='bold', color='#0D47A1')

    night_items = [
        ('Photon uptake', '0 (blocked)', 0.8),
        ('CO\u2082 fixation', '0 (blocked)', 1.3),
        ('Glycogen degradation', '\u2190 Storage Pool', 1.8),
        ('Biomass_Night', '0.072 mmol/gDW/h', 2.3),
        ('Enzyme pool', '\u03a3(v/kcat) \u2264 0.5', 2.8),
    ]
    for label, val, dy in night_items:
        ax.text(7.5, 7.0 - dy, f'\u2022 {label}', fontsize=9, va='center')
        ax.text(11.0, 7.0 - dy, val, fontsize=9, va='center', ha='right', color='#0D47A1', family='monospace')

    # --- Storage Pool ---
    sp_box = mpatches.FancyBboxPatch((3.8, 0.8), 4.4, 2.2, boxstyle="round,pad=0.3",
                                      facecolor='#E8F5E9', edgecolor='#2E7D32', lw=2.5)
    ax.add_patch(sp_box)
    ax.text(6.0, 2.6, 'STORAGE POOL', ha='center', va='center', fontsize=13,
            fontweight='bold', color='#1B5E20')
    ax.text(6.0, 2.0, 'Glycogen  |  ATP  |  NADPH', ha='center', va='center', fontsize=10, color='#2E7D32')
    ax.text(6.0, 1.4, 'Mass balance: v_Day\u2192SP = v_SP\u2192Night', ha='center', va='center',
            fontsize=9, style='italic', color='#4E342E')

    # --- Arrows ---
    ax.annotate('', xy=(4.8, 3.0), xytext=(3.5, 3.5),
                arrowprops=dict(arrowstyle='->', color=C_DAY, lw=2.5))
    ax.text(3.5, 3.3, 'Glycogen\n0.753', fontsize=9, ha='center', color='#E65100', fontweight='bold')

    ax.annotate('', xy=(8.5, 3.5), xytext=(7.2, 3.0),
                arrowprops=dict(arrowstyle='->', color=C_NIGHT, lw=2.5))
    ax.text(8.5, 3.3, 'Glycogen\n0.753', fontsize=9, ha='center', color='#0D47A1', fontweight='bold')

    # --- Objective ---
    ax.text(6.0, 0.3, 'Objective: max( 0.5 \u00d7 Biomass_Day + 0.5 \u00d7 Biomass_Night )  =  0.397',
            ha='center', va='center', fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#F3E5F5', edgecolor='#7B1FA2', lw=1.5))
    ax.text(6.0, -0.15, 'Constraint: Biomass_Night \u2265 0.10 \u00d7 Biomass_Day',
            ha='center', va='center', fontsize=10, style='italic', color='#7B1FA2')

    ax.set_title('Diel Enzyme-Constrained FBA: Two-Phase Coupled Model Architecture',
                 fontsize=14, fontweight='bold', pad=15)

    _save(fig, "diel_d4_model_architecture")
    return fig


# ============================================================================
# Fig D5: Growth Ratio Distribution (含数据同质化预警)
# ============================================================================
def plot_fig_d5(comp):
    """双直方图: Diel 和 CL 条件下 growth ratio 分布对比。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    noness = comp[comp['category'] == 'non_essential']

    # --- 左: 全部基因 ---
    ax = axes[0]
    bins = np.linspace(0, 1.05, 30)
    ax.hist(comp['growth_ratio_cl'], bins=bins, alpha=0.6, color='#90CAF9',
            edgecolor='white', label='Continuous Light')
    ax.hist(comp['growth_ratio'], bins=bins, alpha=0.6, color=C_NIGHT,
            edgecolor='white', label='Diel Model')
    ax.axvline(0.01, color=C_ESSENTIAL, ls='--', lw=1.2, label='Essentiality threshold (1%)')
    ax.set_xlabel('Growth Ratio (KO / WT)')
    ax.set_ylabel('Number of Genes')
    ax.set_title('Growth Ratio Distribution (All 165 Genes)')
    ax.legend(fontsize=9)

    # 如果数据同质, 在图上标注
    diff = (comp['growth_ratio'] - comp['growth_ratio_cl']).abs()
    if diff.max() < 1e-4:
        ax.text(0.5, 0.95, 'Note: Diel \u2248 CL (identical predictions)',
                transform=ax.transAxes, ha='center', va='top', fontsize=9,
                color='red', style='italic',
                bbox=dict(facecolor='#FFEBEE', alpha=0.8, boxstyle='round,pad=0.3'))

    # --- 右: 非必需基因 zoom-in ---
    ax2 = axes[1]
    bins2 = np.linspace(0.5, 1.01, 30)
    ax2.hist(noness['growth_ratio_cl'], bins=bins2, alpha=0.6, color='#90CAF9',
             edgecolor='white', label='Continuous Light')
    ax2.hist(noness['growth_ratio'], bins=bins2, alpha=0.6, color=C_NIGHT,
             edgecolor='white', label='Diel Model')
    ax2.set_xlabel('Growth Ratio (KO / WT)')
    ax2.set_ylabel('Number of Genes')
    ax2.set_title('Non-Essential Genes (Zoom-in)')
    ax2.legend(fontsize=9)

    fig.tight_layout()
    _save(fig, "diel_d5_growth_ratio_distribution")
    return fig


# ============================================================================
# Fig D6: CDF + Classification Pie (修复文本重叠)
# ============================================================================
def plot_fig_d6(comp):
    """CDF 曲线 + 分类饼图。阈值标注使用递增 Y 偏移防止重叠。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # --- 左: CDF ---
    ax = axes[0]
    sorted_diel = np.sort(comp['growth_ratio'].values)
    sorted_cl = np.sort(comp['growth_ratio_cl'].values)
    cdf_y = np.arange(1, len(sorted_diel) + 1) / len(sorted_diel)

    ax.step(sorted_diel, cdf_y, where='post', color=C_NIGHT, lw=2, label='Diel Model')
    ax.step(sorted_cl, cdf_y, where='post', color='#90CAF9', lw=2, label='Continuous Light')

    # 阈值标注 — 使用递增 Y 偏移防止重叠
    thresholds = [0.01, 0.05, 0.10]
    y_positions = [0.35, 0.22, 0.09]  # 递减 Y 坐标, 避免重叠
    for thresh, y_pos in zip(thresholds, y_positions):
        n_diel = (comp['growth_ratio'] < thresh).sum()
        n_cl = (comp['growth_ratio_cl'] < thresh).sum()
        ax.axvline(thresh, color='gray', ls=':', alpha=0.5, lw=0.8)
        ax.text(thresh + 0.015, y_pos,
                f'\u03b8={thresh}\nDiel:{n_diel} | CL:{n_cl}',
                fontsize=8, va='center',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='gray',
                          boxstyle='round,pad=0.2', lw=0.5))

    ax.set_xlabel('Growth Ratio Threshold')
    ax.set_ylabel('Cumulative Fraction of Genes')
    ax.set_title('CDF of Growth Ratio')
    ax.set_xlim(-0.02, 0.5)
    ax.legend()

    # --- 右: 饼图 ---
    ax2 = axes[1]
    cats = comp['category'].value_counts()
    color_map = {'core_essential': C_ESSENTIAL, 'non_essential': C_NONESS,
                 'dark_induced_lethal': C_DARK_LETHAL}
    colors_pie = [color_map.get(c, C_ORPHAN) for c in cats.index]

    wedges, texts, autotexts = ax2.pie(
        cats.values, labels=[f"{c}\n(n={v})" for c, v in zip(cats.index, cats.values)],
        colors=colors_pie, autopct='%1.1f%%', startangle=90,
        pctdistance=0.75, textprops={'fontsize': 10})
    for at in autotexts:
        at.set_fontsize(11)
        at.set_fontweight('bold')
    ax2.set_title('Gene Essentiality Classification\n(Diel ecFBA Model)')

    fig.tight_layout()
    _save(fig, "diel_d6_sensitivity_and_classification")
    return fig


# ============================================================================
# Fig D7: dFBA Time-Course — WT vs Mutant (1×2 subplots, shared Y axes)
# ============================================================================
def _add_diel_shading(ax, t_max, day_hours=12.0, cycle=24.0):
    """在图表背景添加昼夜交替阴影。"""
    t = 0.0
    while t < t_max:
        ax.axvspan(t, min(t + day_hours, t_max),
                   facecolor=C_DAY_BG, alpha=0.4, zorder=0)
        night_start = t + day_hours
        if night_start < t_max:
            ax.axvspan(night_start, min(t + cycle, t_max),
                       facecolor=C_NIGHT_BG, alpha=0.4, zorder=0)
        t += cycle


def _plot_timecourse_panel(ax_left, df, title, show_ylabel=True,
                           bio_ylim=None, right_ylim=None):
    """
    在给定的 axes 上绘制单个 timecourse panel。
    返回右 Y 轴 axes 以便后续统一刻度。
    """
    t = df['time'].values
    t_max = t.max()

    # ── 昼夜阴影 ──
    _add_diel_shading(ax_left, t_max)

    # ── 左 Y 轴: Biomass ──
    color_bio = '#2E7D32'
    ln1 = ax_left.plot(t, df['biomass'], color=color_bio, lw=2.2,
                       label='Biomass (gDW/L)')
    ax_left.set_xlabel('Time (h)', fontsize=12)
    if show_ylabel:
        ax_left.set_ylabel('Biomass (gDW/L)', color=color_bio, fontsize=12)
    ax_left.tick_params(axis='y', labelcolor=color_bio)
    ax_left.set_xlim(0, t_max)
    if bio_ylim:
        ax_left.set_ylim(bio_ylim)

    # ── 右 Y 轴: Glycogen + CO2 ──
    ax_right = ax_left.twinx()
    ax_right.spines['right'].set_visible(True)

    color_gly = '#E65100'
    color_co2 = '#1565C0'
    ln2 = ax_right.plot(t, df['internal_glycogen'], color=color_gly, lw=1.8,
                        ls='--', label='Glycogen (mmol/gDW)')
    ln3 = ax_right.plot(t, df['external_co2'], color=color_co2, lw=1.8,
                        ls='-.', label='CO\u2082 (mmol/L)')
    if right_ylim:
        ax_right.set_ylim(right_ylim)

    # ── 合并图例 ──
    lns = ln1 + ln2 + ln3
    labs = [l.get_label() for l in lns]
    ax_left.legend(lns, labs, loc='upper left', framealpha=0.9, fontsize=9)

    # ── 昼夜标注 ──
    y_top = ax_left.get_ylim()[1]
    for i in range(int(t_max / 24) + 1):
        day_mid = i * 24 + 6
        night_mid = i * 24 + 18
        if day_mid < t_max:
            ax_left.text(day_mid, y_top * 0.97, 'Day', ha='center', va='top',
                         fontsize=8, fontweight='bold', color='#E65100', alpha=0.7)
        if night_mid < t_max:
            ax_left.text(night_mid, y_top * 0.97, 'Night', ha='center', va='top',
                         fontsize=8, fontweight='bold', color='#37474F', alpha=0.7)

    ax_left.set_title(title, fontsize=13, fontweight='bold')
    ax_left.set_xticks(np.arange(0, t_max + 1, 12))
    ax_left.grid(axis='x', alpha=0.2, ls=':')

    return ax_right


def plot_fig_d7():
    """
    1×2 并排子图: WT (Panel A) vs Mutant (Panel B, 60% photon capacity).
    共享 Y 轴刻度, 直观对比光子吸收受损突变体的代谢表型。
    """
    wt_path = os.path.join(DATA_DIR, "dfba_timecourse_wt.csv")
    mut_path = os.path.join(DATA_DIR, "dfba_timecourse_mut.csv")

    # Fallback: 如果只有旧版单文件
    if not os.path.exists(wt_path):
        wt_path = os.path.join(DATA_DIR, "dfba_timecourse.csv")
    if not os.path.exists(wt_path):
        print(f"  SKIP D7: timecourse CSV not found. Run generate_dfba_timecourse.py first.")
        return None

    df_wt = pd.read_csv(wt_path)
    has_mutant = os.path.exists(mut_path)
    df_mut = pd.read_csv(mut_path) if has_mutant else None

    # ── 计算统一的 Y 轴范围 ──
    all_bio = [df_wt['biomass'].max()]
    all_gly = [df_wt['internal_glycogen'].max()]
    all_co2 = [df_wt['external_co2'].max()]
    if df_mut is not None:
        all_bio.append(df_mut['biomass'].max())
        all_gly.append(df_mut['internal_glycogen'].max())
        all_co2.append(df_mut['external_co2'].max())

    bio_ylim = (0, max(all_bio) * 1.15)
    right_max = max(max(all_gly), max(all_co2)) * 1.15
    right_ylim = (0, right_max)

    # ── 创建 1×2 子图 ──
    ncols = 2 if has_mutant else 1
    fig, axes = plt.subplots(1, ncols, figsize=(16 if has_mutant else 12, 6))
    if ncols == 1:
        axes = [axes]

    # Panel A: WT
    ax_r_wt = _plot_timecourse_panel(
        axes[0], df_wt,
        title='(A) Wild Type',
        show_ylabel=True, bio_ylim=bio_ylim, right_ylim=right_ylim)
    ax_r_wt.set_ylabel('')  # 右 Y 标签只在最右侧显示

    if has_mutant:
        # Panel B: Mutant
        ax_r_mut = _plot_timecourse_panel(
            axes[1], df_mut,
            title='(B) Mutant (60% Photon Uptake)',
            show_ylabel=False, bio_ylim=bio_ylim, right_ylim=right_ylim)
        axes[1].tick_params(axis='y', labelcolor='#2E7D32')
        ax_r_mut.set_ylabel('Glycogen / CO\u2082 concentration', fontsize=12)

        # ── 72h 终点标注 ──
        wt_final = df_wt['biomass'].iloc[-1]
        mut_final = df_mut['biomass'].iloc[-1]
        reduction = (1 - mut_final / wt_final) * 100

        # WT 终点标注
        axes[0].annotate(
            f'X\u2086\u2082={wt_final:.3f}',
            xy=(72, wt_final), xytext=(60, wt_final * 1.08),
            fontsize=10, fontweight='bold', color='#2E7D32',
            arrowprops=dict(arrowstyle='->', color='#2E7D32', lw=1.2))

        # Mutant 终点标注
        axes[1].annotate(
            f'X\u2086\u2082={mut_final:.3f}\n({reduction:.0f}% reduction)',
            xy=(72, mut_final), xytext=(52, mut_final * 1.25),
            fontsize=10, fontweight='bold', color='#C62828',
            arrowprops=dict(arrowstyle='->', color='#C62828', lw=1.2))

    fig.suptitle('Dynamic FBA: Synechocystis Diel Metabolism (72h)',
                 fontsize=15, fontweight='bold', y=1.02)
    fig.tight_layout()
    _save(fig, "diel_d7_timecourse_dynamics")
    return fig


# ============================================================================
# Utility
# ============================================================================
def _save(fig, name):
    """保存 PDF + PNG。"""
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"))
    plt.close(fig)
    print(f"  Saved: {name}.pdf / .png")


# ============================================================================
# Main
# ============================================================================
def main():
    print("Loading diel analysis data...")
    comp = load_data()
    print(f"  {len(comp)} genes loaded, categories: {dict(comp['category'].value_counts())}")

    print("\nGenerating figures...")
    plot_fig_d1(comp)
    plot_fig_d2(comp)
    plot_fig_d3(comp)
    plot_fig_d4(comp)
    plot_fig_d5(comp)
    plot_fig_d6(comp)
    plot_fig_d7()

    print(f"\nAll figures saved to: {OUT_DIR}/")


if __name__ == "__main__":
    main()
