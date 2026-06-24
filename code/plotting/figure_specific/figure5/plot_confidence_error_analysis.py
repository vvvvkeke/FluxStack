from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, f1_score

OUT = Path('/home/huangjiesheng/flux_sampling/Synechocystis sp/4class/image')
PRED_CSV = OUT / 'fig4_seed42_801010_allpoint_predictions.csv'
SHORT = ['LIE', 'HLE', 'LLE', 'LINE']
METHODS = ['FBA', 'FCL-RF NoEC', 'FluxStack']
METHOD_COLORS = {'FBA': '#999999', 'FCL-RF NoEC': '#66AAEE', 'FluxStack': '#AA3377'}
CLASS_COLORS = {'LIE': '#4477AA', 'HLE': '#EE6677', 'LLE': '#228833', 'LINE': '#CCBB44'}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.5,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def load_test():
    df = pd.read_csv(PRED_CSV)
    df = df[df['split'] == 'test'].copy()
    prob_cols = [f'p_{c}' for c in SHORT]
    df['confidence'] = df[prob_cols].max(axis=1)
    df['margin'] = np.sort(df[prob_cols].to_numpy(float), axis=1)[:, -1] - np.sort(df[prob_cols].to_numpy(float), axis=1)[:, -2]
    df['correct_label'] = np.where(df['correct'], 'Correct', 'Incorrect')
    df['transition'] = df['class'] + '->' + df['pred']
    return df


def per_class_table(df):
    rows = []
    for method in METHODS:
        sub = df[df['method'] == method]
        y = sub['y'].to_numpy(int)
        pred = sub['pred_label'].to_numpy(int)
        prec, rec, f1, support = precision_recall_fscore_support(y, pred, labels=[0,1,2,3], zero_division=0)
        for i, cls in enumerate(SHORT):
            rows.append({'method': method, 'class': cls, 'precision': prec[i], 'recall': rec[i], 'f1': f1[i], 'support': int(support[i])})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / 'confidence_error_per_class_test.csv', index=False)
    return out


def metric_table(df):
    rows = []
    for method in METHODS:
        sub = df[df['method'] == method]
        rows.append({
            'method': method,
            'n': len(sub),
            'accuracy': accuracy_score(sub['y'], sub['pred_label']),
            'macro_f1': f1_score(sub['y'], sub['pred_label'], average='macro', labels=[0,1,2,3], zero_division=0),
            'mean_confidence': sub['confidence'].mean(),
            'mean_margin': sub['margin'].mean(),
            'correct_mean_confidence': sub[sub['correct']]['confidence'].mean(),
            'incorrect_mean_confidence': sub[~sub['correct']]['confidence'].mean(),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / 'confidence_error_overall_test.csv', index=False)
    return out


def panel_overall(ax, metrics):
    x = np.arange(len(METHODS))
    width = 0.34
    m = metrics.set_index('method').loc[METHODS]
    ax.bar(x - width/2, m['accuracy'], width, color='#4477AA', edgecolor='black', linewidth=0.35, label='Accuracy')
    ax.bar(x + width/2, m['macro_f1'], width, color='#CC6677', edgecolor='black', linewidth=0.35, label='Macro-F1')
    for i, method in enumerate(METHODS):
        ax.text(i - width/2, m.loc[method, 'accuracy'] + 0.018, f"{m.loc[method, 'accuracy']:.2f}", ha='center', fontsize=8)
        ax.text(i + width/2, m.loc[method, 'macro_f1'] + 0.018, f"{m.loc[method, 'macro_f1']:.2f}", ha='center', fontsize=8)
    ax.set_xticks(x, METHODS)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel('Held-out test score')
    ax.set_title('Overall test performance')
    ax.legend(frameon=False, ncol=2, loc='upper left')
    ax.grid(axis='y', alpha=0.2)


def panel_per_class(ax, per):
    x = np.arange(len(SHORT))
    width = 0.24
    for k, method in enumerate(METHODS):
        vals = per[per['method'] == method].set_index('class').loc[SHORT, 'recall'].to_numpy()
        ax.bar(x + (k-1)*width, vals, width, color=METHOD_COLORS[method], edgecolor='black', linewidth=0.35, label=method)
    ax.set_xticks(x, SHORT)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Recall')
    ax.set_title('Per-class test recall')
    ax.grid(axis='y', alpha=0.2)
    ax.legend(frameon=False, ncol=3, loc='upper right')


def panel_confidence(ax, df):
    rng = np.random.default_rng(42)
    pos = {method: i for i, method in enumerate(METHODS)}
    for method in METHODS:
        sub = df[df['method'] == method]
        for is_correct, marker, alpha, label in [(True, 'o', 0.75, 'correct'), (False, 'x', 0.9, 'incorrect')]:
            s = sub[sub['correct'] == is_correct]
            x = np.full(len(s), pos[method]) + rng.normal(0, 0.045, len(s))
            colors = [CLASS_COLORS[c] for c in s['class']]
            ax.scatter(x, s['confidence'], s=36 if is_correct else 42, marker=marker,
                       color=colors, alpha=alpha, linewidth=1.0)
        ax.hlines(sub['confidence'].mean(), pos[method]-0.22, pos[method]+0.22, color='black', lw=1.2)
    ax.set_xticks(range(len(METHODS)), METHODS)
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel('Max predicted probability')
    ax.set_title('Confidence of test predictions')
    ax.grid(axis='y', alpha=0.2)
    handles = [plt.Line2D([0], [0], marker='o', ls='', color='black', label='correct', markersize=5),
               plt.Line2D([0], [0], marker='x', ls='', color='black', label='incorrect', markersize=6)]
    ax.legend(handles=handles, frameon=False, loc='upper left')


def panel_error_flow(ax, df):
    rows = []
    for method in METHODS:
        sub = df[(df['method'] == method) & (~df['correct'])]
        counts = sub['transition'].value_counts()
        for transition, n in counts.items():
            rows.append({'method': method, 'transition': transition, 'n': n})
    flow = pd.DataFrame(rows)
    if flow.empty:
        ax.text(0.5, 0.5, 'No errors', ha='center')
        return
    flow.to_csv(OUT / 'confidence_error_transition_counts.csv', index=False)
    top_transitions = flow.groupby('transition')['n'].sum().sort_values(ascending=False).head(8).index.tolist()
    mat = flow.pivot_table(index='transition', columns='method', values='n', fill_value=0).reindex(top_transitions).reindex(columns=METHODS, fill_value=0)
    bottom = np.zeros(len(METHODS))
    x = np.arange(len(METHODS))
    palette = plt.cm.tab20(np.linspace(0, 1, len(top_transitions)))
    for i, trans in enumerate(top_transitions):
        vals = mat.loc[trans].to_numpy(float)
        ax.bar(x, vals, bottom=bottom, color=palette[i], edgecolor='white', linewidth=0.35, label=trans)
        bottom += vals
    ax.set_xticks(x, METHODS)
    ax.set_ylabel('Incorrect test genes')
    ax.set_title('Dominant error flows')
    ax.legend(frameon=False, fontsize=6.6, bbox_to_anchor=(1.02, 1), loc='upper left')


def panel_margin(ax, df):
    rng = np.random.default_rng(7)
    for i, method in enumerate(METHODS):
        sub = df[df['method'] == method]
        x = np.full(len(sub), i) + rng.normal(0, 0.045, len(sub))
        colors = ['#222222' if c else '#CC6677' for c in sub['correct']]
        ax.scatter(x, sub['margin'], s=34, color=colors, alpha=0.78, edgecolor='white', linewidth=0.25)
        ax.hlines(sub['margin'].mean(), i-0.22, i+0.22, color='black', lw=1.2)
    ax.set_xticks(range(len(METHODS)), METHODS)
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel('Top1 - Top2 probability')
    ax.set_title('Decision margin')
    ax.grid(axis='y', alpha=0.2)
    handles = [Patch(facecolor='#222222', label='correct'), Patch(facecolor='#CC6677', label='incorrect')]
    ax.legend(handles=handles, frameon=False, loc='upper left')


def main():
    df = load_test()
    per = per_class_table(df)
    metrics = metric_table(df)

    fig = plt.figure(figsize=(8.4, 8.2), constrained_layout=False)
    gs = fig.add_gridspec(3, 2, height_ratios=[0.9, 1.05, 1.05], hspace=0.48, wspace=0.35)
    axes = [fig.add_subplot(gs[0,0]), fig.add_subplot(gs[0,1]), fig.add_subplot(gs[1,0]), fig.add_subplot(gs[1,1]), fig.add_subplot(gs[2,0]), fig.add_subplot(gs[2,1])]
    panel_overall(axes[0], metrics)
    panel_per_class(axes[1], per)
    panel_confidence(axes[2], df)
    panel_margin(axes[3], df)
    panel_error_flow(axes[4], df)
    axes[5].axis('off')
    txt = [
        'Interpretation',
        'FBA is a hard two-outcome baseline, so HLE/LLE recall is structurally limited.',
        'FCL improves low-light and constitutive classes but remains less balanced.',
        'FluxStack has the highest test accuracy and macro-F1, with improved LIE/HLE/LLE recovery.',
        'Confidence and margin panels show whether gains come from stronger or more cautious calls.'
    ]
    axes[5].text(0.0, 0.95, '\n\n'.join(txt), va='top', ha='left', fontsize=9,
                 bbox=dict(boxstyle='round,pad=0.45', fc='#F7F7F7', ec='#CCCCCC', lw=0.8))
    for label, ax in zip(['a','b','c','d','e','f'], axes):
        ax.text(-0.12, 1.08, label, transform=ax.transAxes, fontsize=13, fontweight='bold', va='top')
    fig.suptitle('Why FluxStack improves four-class essentiality prediction', fontsize=13, fontweight='bold', y=0.985)
    fig.subplots_adjust(left=0.08, right=0.86, top=0.92, bottom=0.07)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / f'model_confidence_error_analysis.{ext}', dpi=320 if ext == 'png' else None)
    plt.close(fig)
    print(OUT / 'model_confidence_error_analysis.png')

if __name__ == '__main__':
    main()
