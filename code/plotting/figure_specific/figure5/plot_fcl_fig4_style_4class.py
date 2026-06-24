from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path('/home/huangjiesheng/flux_sampling')
OUT = BASE / 'Synechocystis sp/4class/image'
LABEL_CSV = BASE / 'Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv'
METRICS_CSV = BASE / 'Synechocystis sp/4class/baseline_metrics.csv'
NOEC_DIR = BASE / 'Synechocystis sp/4class/noec_fcl_323/final'
FLUXSTACK_HELDOUT = BASE / 'Synechocystis sp/final/fluxstack_final/test_predictions.csv'
FLUXSTACK_ALL = BASE / 'Synechocystis sp/final/fluxstack_4class_tuned/stack_pred_mfg_fcorr_xgb_flux_xgb_alloc.csv'
FBA_PRED = BASE / 'Synechocystis sp/4class/fba_323_predictions.csv'

CLASS_ORDER = ['Constitutively essential', 'High-light essential', 'Low-light essential', 'Condition-neutral']
SHORT = {0: 'LIE', 1: 'HLE', 2: 'LLE', 3: 'LINE'}
SHORT_LIST = [SHORT[i] for i in range(4)]
COLORS = {
    'LIE': '#4477AA',
    'HLE': '#EE6677',
    'LLE': '#228833',
    'LINE': '#CCBB44',
}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.5,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def load_labels() -> pd.DataFrame:
    labels = pd.read_csv(LABEL_CSV)
    cls_map = {c: i for i, c in enumerate(CLASS_ORDER)}
    labels = labels[labels['dynamic_category'].isin(cls_map)].copy()
    labels['y'] = labels['dynamic_category'].map(cls_map).astype(int)
    labels['class'] = labels['y'].map(SHORT)
    return labels.sort_values('gene_id').reset_index(drop=True)


def load_flux_per_gene(data_dir: Path, prefix: str) -> dict[str, np.ndarray]:
    per_gene = {}
    for suffix in ['essential', 'nonessential']:
        d = np.load(data_dir / f'{prefix}_{suffix}.npz', allow_pickle=True)
        z = d['z'].astype(str)
        x = d['x'].astype(np.float32)
        for gene in np.unique(z):
            per_gene[str(gene)] = x[z == gene]
    return per_gene


def build_flux_features(per_gene: dict[str, np.ndarray], genes: list[str]) -> np.ndarray:
    rows = []
    for gene in genes:
        x = per_gene[gene]
        rows.append(np.concatenate([
            np.abs(x).mean(axis=0),
            x.std(axis=0),
            np.percentile(x, 25, axis=0),
            np.percentile(x, 75, axis=0),
        ]))
    return np.asarray(rows, dtype=np.float32)


def noec_lr_oof(labels: pd.DataFrame) -> pd.DataFrame:
    per_gene = load_flux_per_gene(NOEC_DIR, 'noec_323_1x')
    labels = labels[labels['gene_id'].isin(per_gene)].copy().sort_values('gene_id')
    genes = labels['gene_id'].tolist()
    X = build_flux_features(per_gene, genes)
    y = labels['y'].to_numpy(int)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight='balanced', C=1.0, random_state=42),
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    proba = cross_val_predict(model, X, y, cv=skf, method='predict_proba')
    pred = proba.argmax(axis=1)
    out = labels[['gene_id', 'y', 'class']].copy()
    for i, s in enumerate(SHORT_LIST):
        out[f'p_{s}'] = proba[:, i]
    out['pred'] = [SHORT[int(v)] for v in pred]
    out['correct'] = y == pred
    out.to_csv(OUT / 'fig4_style_noec_lr_oof_probabilities.csv', index=False)
    return out


def fluxstack_probs(path: Path, out_name: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    rename = {}
    if 'true_label' in df.columns:
        rename['true_label'] = 'y'
    if 'y_true' in df.columns:
        rename['y_true'] = 'y'
    df = df.rename(columns=rename)
    if 'class' not in df.columns:
        df['class'] = df['true_class']
    if 'pred' not in df.columns:
        if 'pred_class' in df.columns:
            df['pred'] = df['pred_class']
        elif 'pred_meta' in df.columns:
            df['pred'] = df['pred_meta']
    keep = ['gene_id', 'y', 'class', 'pred', 'p_LIE', 'p_HLE', 'p_LLE', 'p_LINE']
    out = df[keep].copy()
    out['correct'] = out['class'] == out['pred']
    out.to_csv(OUT / out_name, index=False)
    return out




def fba_probs() -> pd.DataFrame:
    df = pd.read_csv(FBA_PRED)
    out = df[['gene_id', 'true_label', 'true_class', 'pred_class']].copy()
    out = out.rename(columns={'true_label': 'y', 'true_class': 'class', 'pred_class': 'pred'})
    for s in SHORT_LIST:
        out[f'p_{s}'] = (out['pred'] == s).astype(float)
    out['correct'] = out['class'] == out['pred']
    out.to_csv(OUT / 'fig4_style_fba_hard_probabilities.csv', index=False)
    return out

def square_coords(prob_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    # Four-class analogue of the ternary plot: vertices are class-probability one.
    vertex = {
        'LIE': np.array([0.0, 1.0]),
        'HLE': np.array([1.0, 1.0]),
        'LLE': np.array([0.0, 0.0]),
        'LINE': np.array([1.0, 0.0]),
    }
    p = prob_df[[f'p_{s}' for s in SHORT_LIST]].to_numpy(float)
    coords = sum(p[:, i, None] * vertex[s] for i, s in enumerate(SHORT_LIST))
    return coords[:, 0], coords[:, 1]


def add_panel_label(ax, label: str):
    ax.text(-0.16, 1.08, label, transform=ax.transAxes, fontsize=13, fontweight='bold', va='top')


def plot_panel_a(ax_scatter, ax_bar, labels):
    for cls in SHORT_LIST:
        sub = labels[labels['class'] == cls]
        ax_scatter.scatter(
            sub['hl_ll_diff'], sub['mean_fitness'], s=24, alpha=0.82,
            color=COLORS[cls], edgecolor='white', linewidth=0.35, label=cls,
        )
    ax_scatter.axhline(-1.0, color='0.35', lw=0.8, ls='--', alpha=0.7)
    ax_scatter.axvline(0.0, color='0.35', lw=0.8, ls='--', alpha=0.7)
    ax_scatter.set_xlabel('High-light minus low-light fitness')
    ax_scatter.set_ylabel('Mean CRISPRi fitness')
    ax_scatter.set_title('Four-class CRISPRi phenotype space', fontsize=10, pad=6)
    ax_scatter.legend(frameon=False, loc='lower right', fontsize=7, handletextpad=0.25)
    ax_scatter.grid(alpha=0.18, lw=0.5)
    add_panel_label(ax_scatter, 'a')

    counts = labels['class'].value_counts().reindex(SHORT_LIST)
    ax_bar.bar(SHORT_LIST, counts.values, color=[COLORS[s] for s in SHORT_LIST], edgecolor='black', linewidth=0.4)
    for i, v in enumerate(counts.values):
        ax_bar.text(i, v + 2, str(int(v)), ha='center', va='bottom', fontsize=8)
    ax_bar.set_ylim(0, max(counts.values) * 1.25)
    ax_bar.set_ylabel('Genes')
    ax_bar.set_title('Class bins', fontsize=9, pad=5)


def plot_panel_b(ax):
    metrics = pd.read_csv(METRICS_CSV)
    selected = [
        ('FBA', 'common_323_fba_fcl', 'FBA binary KO mapped to LIE/LINE'),
        ('NoEC-FCL\nLogReg', 'common_323_fba_fcl', 'NoEC-FCL LogisticRegression'),
        ('NoEC-FCL\nRF', 'common_323_fba_fcl', 'NoEC-FCL RandomForest'),
        ('EC-FCL\nRF', 'full_322_ec_flux', 'EC-FCL RandomForest'),
    ]
    rows = []
    for label, scope, method in selected:
        r = metrics[(metrics['scope'] == scope) & (metrics['method'] == method)].iloc[0].to_dict()
        r['plot_label'] = label
        rows.append(r)
    fs = fluxstack_probs(FLUXSTACK_HELDOUT, 'fig4_style_fluxstack_heldout_probabilities.csv')
    y = fs['y'].to_numpy(int)
    p = fs['pred'].map({s: i for i, s in SHORT.items()}).to_numpy(int)
    rows.append({
        'plot_label': 'FluxStack\nheld-out',
        'accuracy': accuracy_score(y, p),
        'balanced_accuracy': balanced_accuracy_score(y, p),
        'macro_f1': f1_score(y, p, average='macro', zero_division=0),
        'weighted_f1': f1_score(y, p, average='weighted', zero_division=0),
        'n_genes': len(fs),
    })
    source = pd.DataFrame(rows)
    source.to_csv(OUT / 'fig4_style_panel_b_model_metrics.csv', index=False)

    x = np.arange(len(source))
    width = 0.36
    ax.bar(x - width/2, source['accuracy'], width=width, color='#4477AA', label='Accuracy', edgecolor='black', linewidth=0.35)
    ax.bar(x + width/2, source['macro_f1'], width=width, color='#CC6677', label='Macro F1', edgecolor='black', linewidth=0.35)
    for i, row in source.iterrows():
        ax.text(i - width/2, row['accuracy'] + 0.018, f"{row['accuracy']:.2f}", ha='center', va='bottom', fontsize=7)
        ax.text(i + width/2, row['macro_f1'] + 0.018, f"{row['macro_f1']:.2f}", ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x, source['plot_label'])
    ax.set_ylim(0, 0.72)
    ax.set_ylabel('Deletion-level score')
    ax.set_title('Model comparison on four-class essentiality', fontsize=10, pad=6)
    ax.legend(frameon=False, ncol=2, loc='upper left')
    ax.grid(axis='y', alpha=0.18, lw=0.5)
    add_panel_label(ax, 'b')


def probability_square(ax, prob_df: pd.DataFrame, title: str, jitter: float = 0.0, seed: int = 0):
    x, y = square_coords(prob_df)
    if jitter > 0:
        rng = np.random.default_rng(seed)
        x = np.clip(x + rng.normal(0, jitter, size=len(x)), 0, 1)
        y = np.clip(y + rng.normal(0, jitter, size=len(y)), 0, 1)
    ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, lw=0.9, color='black'))
    ax.plot([0, 1], [0, 1], color='0.82', lw=0.7, zorder=0)
    ax.plot([0, 1], [1, 0], color='0.82', lw=0.7, zorder=0)
    for cls in SHORT_LIST:
        sub = prob_df['class'] == cls
        ax.scatter(x[sub], y[sub], s=22, color=COLORS[cls], alpha=0.78, edgecolor='white', linewidth=0.25, label=cls)
    ax.text(-0.04, 1.04, 'LIE', color=COLORS['LIE'], fontweight='bold', ha='right', va='bottom')
    ax.text(1.04, 1.04, 'HLE', color=COLORS['HLE'], fontweight='bold', ha='left', va='bottom')
    ax.text(-0.04, -0.04, 'LLE', color=COLORS['LLE'], fontweight='bold', ha='right', va='top')
    ax.text(1.04, -0.04, 'LINE', color=COLORS['LINE'], fontweight='bold', ha='left', va='top')
    ax.text(0.5, 0.5, 'equal\nprobability', ha='center', va='center', fontsize=7, color='0.42')
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.08, 1.08)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')
    acc = (prob_df['class'] == prob_df['pred']).mean()
    ax.set_title(f'{title}\naccuracy = {acc:.3f}', fontsize=9, pad=5)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    labels.to_csv(OUT / 'fig4_style_panel_a_labels.csv', index=False)
    noec = noec_lr_oof(labels)
    fba = fba_probs()
    fluxstack = fluxstack_probs(FLUXSTACK_ALL, 'fig4_style_fluxstack_all_probabilities.csv')

    fig = plt.figure(figsize=(7.7, 8.0), constrained_layout=False)
    gs = GridSpec(3, 6, figure=fig, height_ratios=[1.15, 1.05, 1.05], hspace=0.72, wspace=0.70)

    ax_a = fig.add_subplot(gs[0, :5])
    ax_a_bar = fig.add_subplot(gs[0, 5])
    plot_panel_a(ax_a, ax_a_bar, labels)

    ax_b = fig.add_subplot(gs[1, :])
    plot_panel_b(ax_b)

    ax_c1 = fig.add_subplot(gs[2, :2])
    ax_c2 = fig.add_subplot(gs[2, 2:4])
    ax_c3 = fig.add_subplot(gs[2, 4:])
    add_panel_label(ax_c1, 'c')
    probability_square(ax_c1, fba, 'FBA hard prediction', jitter=0.025, seed=1)
    probability_square(ax_c2, noec, 'NoEC-FCL LogisticRegression')
    probability_square(ax_c3, fluxstack, 'FluxStack all genes')
    handles = [plt.Line2D([0], [0], marker='o', ls='', color=COLORS[s], label=s, markersize=5) for s in SHORT_LIST]
    fig.legend(handles=handles, labels=SHORT_LIST, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.01))

    fig.suptitle('Prediction of light-dependent gene essentiality with flux-cone learning', fontsize=12, fontweight='bold', y=0.985)
    fig.text(0.5, 0.945, 'Four-class Synechocystis CRISPRi task; panel c shows class-probability geometry',
             ha='center', va='top', fontsize=8, color='0.25')
    fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.08)

    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / f'fcl_fig4_style_4class.{ext}', dpi=320 if ext == 'png' else None)
    plt.close(fig)
    print(OUT / 'fcl_fig4_style_4class.png')


if __name__ == '__main__':
    main()
