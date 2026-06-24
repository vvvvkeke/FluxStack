from __future__ import annotations

from pathlib import Path
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path('/home/huangjiesheng/flux_sampling')
os.chdir(BASE)
sys.path.insert(0, str(BASE))
from synechocystis_stacking_4class import build_feature_matrix, load_alloc_features

OUT = BASE / 'Synechocystis sp/4class/image'
LABEL_CSV = BASE / 'Synechocystis sp/figures/source_data/fig4_crispri_threshold_state_heatmap_row_order.csv'
NOEC_DIR = BASE / 'Synechocystis sp/4class/noec_fcl_323/final'
FBA_PRED = BASE / 'Synechocystis sp/4class/fba_323_predictions.csv'
LA_KDFBA_CSV = BASE / 'Synechocystis sp/final/test/prism/heatmap/fig3b_ecfba_proteome_alloc_heatmap.csv'
DATA_DIR = BASE / 'data/synechocystis_crispri_full'
ALLOC_PREFIX = 'syn_323_alloc100'
ALLOC_CSV = BASE / '_proteome_alloc_raw.csv'
ANNO_NPZ = BASE / 'data/synechocystis_crispri_full/syn_323_annotation.npz'
MFG_CSV = BASE / 'Synechocystis sp/lstm_gnn_4class_alloc100_mfg_predictions.csv'
FCORR_CSV = BASE / 'Synechocystis sp/lstm_gnn_4class_alloc100_fcorr_predictions.csv'
SEED = 42
N_CLASSES = 4
SHORT_LIST = ['LIE', 'LLE', 'HLE', 'LINE']
CLASS_TO_ID = {s: i for i, s in enumerate(SHORT_LIST)}
LA_CATEGORY_TO_SHORT = {
    'Constitutively essential': 'LIE',
    'Low-light essential': 'LLE',
    'High-light essential': 'HLE',
    'Condition-neutral': 'LINE',
}
COLORS = {'LIE': '#cac6e8', 'LLE': '#9dc4eb', 'HLE': '#92a7e6', 'LINE': '#afe3ee'}
SPLIT_MARKERS = {'val': 's', 'test': '^'}

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.2, 'axes.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})




def load_alloc_overlay_flux(data_dir: Path, prefix: str):
    per_gene = {}
    for cls in SHORT_LIST:
        ck = data_dir / f'{prefix}_{cls}_checkpoint'
        if not ck.exists():
            continue
        for npz_file in ck.glob('*.npz'):
            d = np.load(npz_file, allow_pickle=True)
            per_gene[str(d['z'][0])] = d['x'].astype(np.float32)
    return per_gene

def make_xgb(s):
    return xgb.XGBClassifier(
        objective='multi:softprob', num_class=N_CLASSES,
        n_estimators=600, max_depth=8, learning_rate=0.04,
        subsample=0.9, colsample_bytree=0.7, reg_lambda=1.0,
        random_state=s, eval_metric='mlogloss', n_jobs=4, tree_method='hist')


def make_rf_anno(s):
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
        class_weight='balanced_subsample', random_state=s, n_jobs=4)


def make_gbm(s):
    return GradientBoostingClassifier(n_estimators=300, max_depth=4,
        learning_rate=0.05, subsample=0.85, random_state=s)


def load_labels_and_split():
    labels = pd.read_csv(LABEL_CSV)
    cls_map = {c: i for i, c in enumerate(SHORT_LIST)}
    labels = labels[labels["threshold_class_short"].isin(cls_map)].copy()
    labels["y"] = labels["threshold_class_short"].map(cls_map).astype(int)
    labels["class"] = labels["threshold_class_short"]
    if "hl_ll_diff" not in labels.columns:
        labels["hl_ll_diff"] = labels["fitness_HC, HL"] - labels["fitness_HC, LL"]
    if "mean_fitness" not in labels.columns:
        labels["mean_fitness"] = labels[["fitness_HC, LL", "fitness_HC, HL"]].mean(axis=1)

    per_gene_alloc = load_alloc_overlay_flux(DATA_DIR, ALLOC_PREFIX)
    gene_order = sorted([g for g in labels["gene_id"] if g in per_gene_alloc])
    labels = labels.set_index("gene_id").loc[gene_order].reset_index()
    y = labels["y"].to_numpy(int)

    idx = np.arange(len(y))
    tr_idx, rest = train_test_split(idx, test_size=0.20, stratify=y, random_state=SEED)
    val_idx, te_idx = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=SEED)
    split = np.empty(len(y), dtype=object)
    split[tr_idx] = "train"; split[val_idx] = "val"; split[te_idx] = "test"
    labels["split"] = split
    labels.to_csv(OUT / "fig4_split_seed42_alloc100_gene_split.csv", index=False)
    return labels, gene_order, y, tr_idx, val_idx, te_idx, per_gene_alloc

def load_flux_per_gene_npz(data_dir: Path, prefix: str):
    per_gene = {}
    for suffix in ['essential', 'nonessential']:
        d = np.load(data_dir / f'{prefix}_{suffix}.npz', allow_pickle=True)
        z = d['z'].astype(str); x = d['x'].astype(np.float32)
        for g in np.unique(z):
            per_gene[str(g)] = x[z == g]
    return per_gene


def noec_features(gene_order):
    per_gene = load_flux_per_gene_npz(NOEC_DIR, 'noec_323_1x')
    return build_feature_matrix(per_gene, gene_order)


def load_gnn_probs(csv_path, gene_order):
    df = pd.read_csv(csv_path).set_index('gene_id')
    out = np.zeros((len(gene_order), N_CLASSES), dtype=np.float32)
    for i, g in enumerate(gene_order):
        row = df.loc[g]
        if isinstance(row, pd.DataFrame): row = row.iloc[0]
        for c, s in enumerate(SHORT_LIST): out[i, c] = float(row[f'p_{s}'])
    return out


def metric_row(method, y, probs, split_name, idx):
    pred = probs[idx].argmax(1)
    yy = y[idx]
    per = f1_score(yy, pred, average=None, labels=[0,1,2,3], zero_division=0)
    return dict(method=method, split=split_name, n=len(idx),
                accuracy=accuracy_score(yy, pred),
                balanced_accuracy=balanced_accuracy_score(yy, pred),
                macro_f1=f1_score(yy, pred, average='macro', labels=[0,1,2,3], zero_division=0),
                weighted_f1=f1_score(yy, pred, average='weighted', labels=[0,1,2,3], zero_division=0),
                f1_LIE=per[0], f1_LLE=per[1], f1_HLE=per[2], f1_LINE=per[3])


def probs_to_df(labels, probs, method):
    df = labels[['gene_id', 'y', 'class', 'split']].copy()
    for i, s in enumerate(SHORT_LIST): df[f'p_{s}'] = probs[:, i]
    pred = probs.argmax(1)
    df['pred_label'] = pred
    df['pred'] = [SHORT_LIST[i] for i in pred]
    df['correct'] = df['pred_label'] == df['y']
    df['method'] = method
    return df


def train_fcl_rf(labels, gene_order, y, tr_idx):
    X = noec_features(gene_order)
    model = RandomForestClassifier(n_estimators=800, max_features='sqrt', min_samples_leaf=2,
                                   class_weight='balanced_subsample', random_state=SEED, n_jobs=4)
    model.fit(X[tr_idx], y[tr_idx])
    probs = model.predict_proba(X)
    return probs_to_df(labels, probs, 'FCL-RF NoEC')


def fba_hard(labels):
    fba = pd.read_csv(FBA_PRED).set_index('gene_id')
    pred_class = fba.loc[labels['gene_id'], 'pred_class'].astype(str).to_numpy()
    pred = np.array([CLASS_TO_ID.get(v, CLASS_TO_ID['LINE']) for v in pred_class], dtype=int)
    probs = np.zeros((len(labels), N_CLASSES), dtype=float)
    probs[np.arange(len(labels)), pred] = 1.0
    return probs_to_df(labels, probs, 'FBA')


def la_kdfba_hard(labels):
    la = pd.read_csv(LA_KDFBA_CSV).set_index('gene_id')
    pred_class = (
        la.loc[labels['gene_id'], 'category']
        .astype(str)
        .map(LA_CATEGORY_TO_SHORT)
        .fillna('LINE')
        .to_numpy()
    )
    pred = np.array([CLASS_TO_ID[v] for v in pred_class], dtype=int)
    probs = np.zeros((len(labels), N_CLASSES), dtype=float)
    probs[np.arange(len(labels)), pred] = 1.0
    return probs_to_df(labels, probs, 'LA-kdFBA')


def train_fluxstack(labels, gene_order, y, tr_idx, val_idx, te_idx, per_gene_alloc):
    X_flux = build_feature_matrix(per_gene_alloc, gene_order)
    gnn_mfg = load_gnn_probs(MFG_CSV, gene_order)
    gnn_fcorr = load_gnn_probs(FCORR_CSV, gene_order)

    # Original binary FluxStack structure adapted to four classes:
    # MFG-GNN + Fcorr-GNN + XGBoost(flux) -> logistic-regression stacker.
    # XGBoost meta-training probabilities are generated out-of-fold inside the
    # train split, while validation/test rows use XGBoost trained on train only.
    xgb_for_meta = np.zeros((len(y), N_CLASSES), dtype=np.float32)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (inner_tr_pos, inner_te_pos) in enumerate(inner_cv.split(X_flux[tr_idx], y[tr_idx]), 1):
        inner_tr = tr_idx[inner_tr_pos]
        inner_te = tr_idx[inner_te_pos]
        model = make_xgb(SEED + fold)
        model.fit(X_flux[inner_tr], y[inner_tr])
        xgb_for_meta[inner_te] = model.predict_proba(X_flux[inner_te])

    full_xgb = make_xgb(SEED)
    full_xgb.fit(X_flux[tr_idx], y[tr_idx])
    xgb_full = full_xgb.predict_proba(X_flux)
    xgb_for_meta[val_idx] = xgb_full[val_idx]
    xgb_for_meta[te_idx] = xgb_full[te_idx]

    X_meta = np.hstack([gnn_mfg, gnn_fcorr, xgb_for_meta])
    meta = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, C=1.0, random_state=SEED),
    )
    meta.fit(X_meta[tr_idx], y[tr_idx])
    probs = meta.predict_proba(X_meta)

    return probs_to_df(labels, probs, 'FluxStack')

def square_coords(df):
    vertex = {'LIE': np.array([0.,1.]), 'HLE': np.array([1.,1.]), 'LLE': np.array([0.,0.]), 'LINE': np.array([1.,0.])}
    p = df[[f'p_{s}' for s in SHORT_LIST]].to_numpy(float)
    coords = sum(p[:, i, None] * vertex[s] for i, s in enumerate(SHORT_LIST))
    return coords[:,0], coords[:,1]


def add_panel_label(ax, label):
    ax.text(-0.14, 1.08, label, transform=ax.transAxes, fontsize=13, fontweight='bold', va='top')


def plot_panel_a(ax_scatter, ax_bar, labels):
    for cls in SHORT_LIST:
        sub = labels[labels['class'] == cls]
        ax_scatter.scatter(sub['hl_ll_diff'], sub['mean_fitness'], s=24, alpha=0.82,
                           color=COLORS[cls], edgecolor='white', linewidth=0.35, label=cls)
    ax_scatter.axhline(-1.0, color='0.35', lw=0.8, ls='--', alpha=0.7)
    ax_scatter.axvline(0.0, color='0.35', lw=0.8, ls='--', alpha=0.7)
    ax_scatter.set_xlabel('High-light minus low-light fitness')
    ax_scatter.set_ylabel('Mean CRISPRi fitness')
    ax_scatter.set_title('Four-class CRISPRi phenotype space', fontsize=10, pad=6)
    ax_scatter.grid(alpha=0.18, lw=0.5)
    ax_scatter.legend(frameon=False, loc='lower right', fontsize=7, handletextpad=0.25)
    add_panel_label(ax_scatter, 'a')
    counts = labels['class'].value_counts().reindex(SHORT_LIST)
    ax_bar.bar(SHORT_LIST, counts.values, color=[COLORS[s] for s in SHORT_LIST], edgecolor='black', linewidth=0.4)
    for i, v in enumerate(counts.values): ax_bar.text(i, v+2, str(int(v)), ha='center', va='bottom', fontsize=8)
    ax_bar.set_ylim(0, max(counts.values)*1.25)
    ax_bar.set_ylabel('Genes')
    ax_bar.set_title('Class bins', fontsize=9, pad=5)


def probability_square(ax, df, title, jitter=0.0, seed=0):
    x, yy = square_coords(df)
    if jitter:
        rng = np.random.default_rng(seed)
        x = np.clip(x + rng.normal(0, jitter, len(x)), 0, 1)
        yy = np.clip(yy + rng.normal(0, jitter, len(yy)), 0, 1)
    ax.add_patch(Rectangle((0,0), 1, 1, fill=False, lw=0.9, color='black'))
    ax.plot([0,1], [0,1], color='0.84', lw=0.7, zorder=0)
    ax.plot([0,1], [1,0], color='0.84', lw=0.7, zorder=0)
    for split, marker in SPLIT_MARKERS.items():
        for cls in SHORT_LIST:
            m = (df['split'] == split) & (df['class'] == cls)
            ax.scatter(x[m], yy[m], s=24 if split == 'val' else 42, marker=marker,
                       color=COLORS[cls], alpha=0.78 if split == 'val' else 0.95,
                       edgecolor='black' if split == 'test' else 'white', linewidth=0.45)
    ax.text(-0.04, 1.04, 'LIE', color=COLORS['LIE'], fontweight='bold', ha='right', va='bottom')
    ax.text(1.04, 1.04, 'HLE', color=COLORS['HLE'], fontweight='bold', ha='left', va='bottom')
    ax.text(-0.04, -0.04, 'LLE', color=COLORS['LLE'], fontweight='bold', ha='right', va='top')
    ax.text(1.04, -0.04, 'LINE', color=COLORS['LINE'], fontweight='bold', ha='left', va='top')
    ax.text(0.5, 0.5, 'equal\nprobability', ha='center', va='center', fontsize=7, color='0.42')
    ax.set_xlim(-0.08, 1.08); ax.set_ylim(-0.08, 1.08)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')
    test_acc = (df[df['split']=='test']['correct']).mean()
    all_acc = df['correct'].mean()
    ax.set_title(f'{title}\ntest acc={test_acc:.3f}, all acc={all_acc:.3f}', fontsize=9, pad=5)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels, gene_order, y, tr_idx, val_idx, te_idx, per_gene_alloc = load_labels_and_split()
    fba = fba_hard(labels)
    la = la_kdfba_hard(labels)
    fcl = train_fcl_rf(labels, gene_order, y, tr_idx)
    fluxstack = train_fluxstack(labels, gene_order, y, tr_idx, val_idx, te_idx, per_gene_alloc)

    all_pred = pd.concat([fba, la, fcl, fluxstack], ignore_index=True)
    all_pred.to_csv(OUT / 'fig4_seed42_801010_alloc100_allpoint_predictions.csv', index=False)

    rows = []
    method_frames = [('FBA', fba), ('LA-kdFBA', la), ('FCL-RF NoEC', fcl), ('FluxStack', fluxstack)]
    for name, df in method_frames:
        probs = df[[f'p_{s}' for s in SHORT_LIST]].to_numpy(float)
        for split_name, idx in [('train', tr_idx), ('val', val_idx), ('test', te_idx), ('all', np.arange(len(y)) )]:
            rows.append(metric_row(name, y, probs, split_name, idx))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / 'fig4_seed42_801010_alloc100_model_metrics.csv', index=False)

    fig = plt.figure(figsize=(8.7, 8.0), constrained_layout=False)
    gs = GridSpec(3, 8, figure=fig, height_ratios=[1.15, 1.05, 1.05], hspace=0.72, wspace=0.70)
    ax_a = fig.add_subplot(gs[0, :7]); ax_a_bar = fig.add_subplot(gs[0, 7])
    plot_panel_a(ax_a, ax_a_bar, labels)

    ax_b = fig.add_subplot(gs[1, :])
    test_metrics = metrics[metrics['split'] == 'test'].copy()
    order = ['FBA', 'LA-kdFBA', 'FCL-RF NoEC', 'FluxStack']
    test_metrics['method'] = pd.Categorical(test_metrics['method'], order, ordered=True)
    test_metrics = test_metrics.sort_values('method')
    x = np.arange(len(test_metrics)); width = 0.36
    ax_b.bar(x-width/2, test_metrics['accuracy'], width, color='#4477AA', edgecolor='black', linewidth=0.35, label='Accuracy')
    ax_b.bar(x+width/2, test_metrics['macro_f1'], width, color='#CC6677', edgecolor='black', linewidth=0.35, label='Macro F1')
    for i, row in enumerate(test_metrics.itertuples(index=False)):
        ax_b.text(i-width/2, row.accuracy+0.018, f'{row.accuracy:.2f}', ha='center', va='bottom', fontsize=8)
        ax_b.text(i+width/2, row.macro_f1+0.018, f'{row.macro_f1:.2f}', ha='center', va='bottom', fontsize=8)
    ax_b.set_xticks(x, list(test_metrics['method']))
    ax_b.set_ylim(0, 0.72); ax_b.set_ylabel('Held-out test score')
    ax_b.set_title('Seed 42 stratified 80/10/10 split: test performance', fontsize=10, pad=6)
    ax_b.legend(frameon=False, ncol=2, loc='upper left'); ax_b.grid(axis='y', alpha=0.18, lw=0.5)
    add_panel_label(ax_b, 'b')

    ax_c1 = fig.add_subplot(gs[2, :2]); ax_c2 = fig.add_subplot(gs[2, 2:4])
    ax_c3 = fig.add_subplot(gs[2, 4:6]); ax_c4 = fig.add_subplot(gs[2, 6:])
    add_panel_label(ax_c1, 'c')
    probability_square(ax_c1, fba, 'FBA hard prediction', jitter=0.025, seed=1)
    probability_square(ax_c2, la, 'LA-kdFBA hard prediction', jitter=0.025, seed=2)
    probability_square(ax_c3, fcl, 'FCL-RF NoEC')
    probability_square(ax_c4, fluxstack, 'FluxStack')

    class_handles = [plt.Line2D([0],[0], marker='o', ls='', color=COLORS[s], label=s, markersize=5) for s in SHORT_LIST]
    split_handles = [plt.Line2D([0],[0], marker=SPLIT_MARKERS[s], ls='', markerfacecolor='white', markeredgecolor='black', label=s, markersize=5) for s in ['val','test']]
    fig.legend(handles=class_handles + split_handles, loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle('Prediction of light-dependent gene essentiality with flux-cone learning', fontsize=12, fontweight='bold', y=0.985)
    fig.text(0.5, 0.945, 'Models use the same seed=42 stratified 80/10/10 split; panel c shows validation and test genes only', ha='center', va='top', fontsize=8, color='0.25')
    fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.08)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / f'fcl_fig4_style_4class_alloc100_seed42_alloc100_allpoints.{ext}', dpi=320 if ext == 'png' else None)
    # Also overwrite the default filename requested earlier.
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / f'fcl_fig4_style_4class_alloc100.{ext}', dpi=320 if ext == 'png' else None)
    plt.close(fig)
    print(OUT / 'fcl_fig4_style_4class_alloc100_seed42_alloc100_allpoints.png')

if __name__ == '__main__':
    main()
