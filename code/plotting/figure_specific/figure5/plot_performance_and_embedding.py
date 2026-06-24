from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score, f1_score
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import umap

OUT = Path('/home/huangjiesheng/flux_sampling/Synechocystis sp/4class/image')
PRED_CSV = OUT / 'fig4_seed42_801010_allpoint_predictions.csv'
SHORT = ['LIE', 'HLE', 'LLE', 'LINE']
COLORS = {'LIE': '#4477AA', 'HLE': '#EE6677', 'LLE': '#228833', 'LINE': '#CCBB44'}
METHODS = ['FBA', 'FCL-RF NoEC', 'FluxStack']

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.5,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def load_predictions():
    df = pd.read_csv(PRED_CSV)
    df['method'] = pd.Categorical(df['method'], METHODS, ordered=True)
    return df


def save_source_tables(df):
    rows = []
    for method in METHODS:
        sub = df[(df['method'] == method) & (df['split'] == 'test')]
        y = sub['y'].to_numpy(int)
        pred = sub['pred_label'].to_numpy(int)
        precision, recall, f1, support = precision_recall_fscore_support(
            y, pred, labels=[0, 1, 2, 3], zero_division=0
        )
        for i, cls in enumerate(SHORT):
            rows.append({
                'method': method,
                'class': cls,
                'precision': precision[i],
                'recall': recall[i],
                'f1': f1[i],
                'support': int(support[i]),
            })
    pd.DataFrame(rows).to_csv(OUT / 'performance_panel_per_class_test.csv', index=False)


def plot_performance(df):
    fig = plt.figure(figsize=(8.2, 5.8), constrained_layout=False)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.55, wspace=0.42)

    # Confusion matrices
    for j, method in enumerate(METHODS):
        ax = fig.add_subplot(gs[0, j])
        sub = df[(df['method'] == method) & (df['split'] == 'test')]
        y = sub['y'].to_numpy(int)
        pred = sub['pred_label'].to_numpy(int)
        cm = confusion_matrix(y, pred, labels=[0, 1, 2, 3])
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)
        im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
        ax.set_xticks(range(4), SHORT)
        ax.set_yticks(range(4), SHORT)
        ax.set_xlabel('Predicted')
        if j == 0:
            ax.set_ylabel('True')
        acc = accuracy_score(y, pred)
        mf1 = f1_score(y, pred, average='macro', labels=[0,1,2,3], zero_division=0)
        ax.set_title(f'{method}\nacc={acc:.3f}, macro-F1={mf1:.3f}', fontsize=9)
        for r in range(4):
            for c in range(4):
                ax.text(c, r, str(cm[r, c]), ha='center', va='center', fontsize=8,
                        color='white' if cm_norm[r, c] > 0.55 else 'black')
    fig.colorbar(im, ax=fig.axes[:3], fraction=0.025, pad=0.02, label='row-normalized')

    # Per-class recall and F1
    per = pd.read_csv(OUT / 'performance_panel_per_class_test.csv')
    ax_recall = fig.add_subplot(gs[1, :2])
    x = np.arange(len(SHORT))
    width = 0.24
    for k, method in enumerate(METHODS):
        vals = per[per['method'] == method].set_index('class').loc[SHORT, 'recall'].to_numpy()
        ax_recall.bar(x + (k-1)*width, vals, width=width, color=['#999999', '#66AAEE', '#AA3377'][k],
                      edgecolor='black', linewidth=0.35, label=method)
    ax_recall.set_xticks(x, SHORT)
    ax_recall.set_ylim(0, 1.05)
    ax_recall.set_ylabel('Test recall')
    ax_recall.set_title('Per-class recovery on held-out test genes')
    ax_recall.grid(axis='y', alpha=0.2)
    ax_recall.legend(frameon=False, ncol=3, loc='upper right')

    ax_f1 = fig.add_subplot(gs[1, 2])
    macro = []
    for method in METHODS:
        sub = df[(df['method'] == method) & (df['split'] == 'test')]
        macro.append(f1_score(sub['y'], sub['pred_label'], average='macro', labels=[0,1,2,3], zero_division=0))
    ax_f1.bar(METHODS, macro, color=['#999999', '#66AAEE', '#AA3377'], edgecolor='black', linewidth=0.35)
    ax_f1.set_ylim(0, 0.75)
    ax_f1.set_ylabel('Macro-F1')
    ax_f1.set_title('Test macro-F1')
    ax_f1.tick_params(axis='x', rotation=25)
    for i, v in enumerate(macro):
        ax_f1.text(i, v + 0.02, f'{v:.2f}', ha='center', fontsize=8)

    fig.suptitle('Held-out performance on seed=42 80/10/10 split', fontsize=12, fontweight='bold', y=0.98)
    fig.subplots_adjust(left=0.07, right=0.95, top=0.86, bottom=0.10)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / f'model_performance_confusion_perclass.{ext}', dpi=320 if ext == 'png' else None)
    plt.close(fig)


def embed_points(X, kind, seed=42):
    Xs = StandardScaler().fit_transform(X)
    if kind == 'UMAP':
        reducer = umap.UMAP(n_neighbors=12, min_dist=0.25, metric='euclidean', random_state=seed)
        return reducer.fit_transform(Xs)
    if kind == 't-SNE':
        return TSNE(n_components=2, perplexity=15, learning_rate='auto', init='pca', random_state=seed).fit_transform(Xs)
    raise ValueError(kind)


def plot_embedding(df):
    # Use val+test only, since train probabilities include fitted/training behavior.
    view = df[df['split'].isin(['val', 'test'])].copy()
    source_rows = []
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 5.6), constrained_layout=False)
    for col, method in enumerate(METHODS):
        sub = view[view['method'] == method].copy().reset_index(drop=True)
        X = sub[[f'p_{s}' for s in SHORT]].to_numpy(float)
        for row, kind in enumerate(['UMAP', 't-SNE']):
            emb = embed_points(X, kind)
            ax = axes[row, col]
            for cls in SHORT:
                for split, marker, size in [('val', 's', 30), ('test', '^', 44)]:
                    m = (sub['class'] == cls) & (sub['split'] == split)
                    ax.scatter(emb[m, 0], emb[m, 1], s=size, marker=marker, color=COLORS[cls],
                               alpha=0.86, edgecolor='black' if split == 'test' else 'white', linewidth=0.35)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f'{method} {kind}' if row == 0 else kind, fontsize=9)
            ax.set_xlabel('dim 1')
            if col == 0:
                ax.set_ylabel('dim 2')
            for i in range(len(sub)):
                source_rows.append({
                    'method': method, 'embedding': kind, 'gene_id': sub.loc[i, 'gene_id'],
                    'class': sub.loc[i, 'class'], 'split': sub.loc[i, 'split'],
                    'x': emb[i, 0], 'y': emb[i, 1], 'correct': sub.loc[i, 'correct'],
                })
    handles_cls = [plt.Line2D([0], [0], marker='o', ls='', color=COLORS[c], label=c, markersize=5) for c in SHORT]
    handles_split = [plt.Line2D([0], [0], marker=m, ls='', markerfacecolor='white', markeredgecolor='black', label=s, markersize=5)
                     for s, m in [('val', 's'), ('test', '^')]]
    fig.legend(handles=handles_cls + handles_split, loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle('Prediction-probability embedding of validation and test genes', fontsize=12, fontweight='bold', y=0.98)
    fig.text(0.5, 0.935, 'UMAP and t-SNE are visualization aids; performance should be read from the test metrics.', ha='center', fontsize=8, color='0.25')
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.11, hspace=0.36, wspace=0.20)
    pd.DataFrame(source_rows).to_csv(OUT / 'model_embedding_umap_tsne_source.csv', index=False)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / f'model_embedding_umap_tsne.{ext}', dpi=320 if ext == 'png' else None)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_predictions()
    save_source_tables(df)
    plot_performance(df)
    plot_embedding(df)
    print(OUT / 'model_performance_confusion_perclass.png')
    print(OUT / 'model_embedding_umap_tsne.png')

if __name__ == '__main__':
    main()
