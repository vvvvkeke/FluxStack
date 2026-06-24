from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

OUT = Path("/home/huangjiesheng/flux_sampling/Synechocystis sp/4class/image")
PRED_CSV = OUT / "fig4_split161_final_grid_predictions.csv"
ECGEM_JSON = Path("/home/huangjiesheng/flux_sampling/Synechocystis sp/ecGEM_irr_enz_constraint.json")
REPORT_METRICS_CSV = Path("/home/huangjiesheng/flux_sampling/final/FluxStack/data/source_data/fig5_final_four_class_model_progression_split161.csv")
METHODS = ["FBA", "light-aware kdFBA", "FCL", "FluxStack"]
COLS = ["True", *METHODS]
METHOD_LABELS = {"FBA": "FBA", "light-aware kdFBA": "light-aware\nkdFBA", "FCL": "FCL", "FluxStack": "FluxStack"}
REPORT_METHOD_LABELS = {
    "FBA": "FBA",
    "light-aware kdFBA": "light-aware kdFBA",
    "flux sampling / FCL": "FCL",
    "FluxStack": "FluxStack",
}
SHORT = ["LIE", "LLE", "HLE", "LINE"]
COLORS = {"LIE": "#dad7ef", "LLE": "#c2e8b9", "HLE": "#9cc3ea", "LINE": "#d9e496"}
METHOD_COLORS = {"FBA": "#999999", "light-aware kdFBA": "#55A868", "FCL": "#66AAEE", "FluxStack": "#AA3377"}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8.5,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def load_gene_label_map():
    raw = json.load(open(ECGEM_JSON))
    mapping = {}
    for gene in raw.get("genes", []):
        gene_id = str(gene.get("id", ""))
        ann = gene.get("annotation", {}) or {}
        old_locus = ann.get("refseq_old_locus_tag")
        if isinstance(old_locus, list):
            old_locus = old_locus[0] if old_locus else None
        if old_locus and str(old_locus).lower() not in {"nan", "none"}:
            mapping[gene_id] = str(old_locus)
    return mapping


def load_test():
    df = pd.read_csv(PRED_CSV)
    df = df[df["split"] == "test"].copy()
    return df


def load_reporting_metrics():
    report = pd.read_csv(REPORT_METRICS_CSV)
    report["method"] = report["display_method"].map(REPORT_METHOD_LABELS)
    report = report.dropna(subset=["method"]).set_index("method").loc[METHODS].reset_index()
    report.to_csv(OUT / "intuitive_prediction_grid_alloc100_reporting_metrics.csv", index=False)
    return report


def build_gene_table(df):
    gene_label_map = load_gene_label_map()
    base = df[df['method'] == METHODS[0]][['gene_id', 'class', 'y']].copy()
    base = base.rename(columns={'class': 'True'})
    for method in METHODS:
        sub = df[df['method'] == method][['gene_id', 'pred', 'correct']].copy()
        sub = sub.rename(columns={'pred': method, 'correct': f'{method}_correct'})
        base = base.merge(sub, on='gene_id', how='left')
    base['gene_label'] = base['gene_id'].map(gene_label_map).fillna(base['gene_id'])
    base['class_order'] = base['True'].map({c: i for i, c in enumerate(SHORT)})
    base["fluxstack_correct"] = base["FluxStack_correct"].astype(int)
    # Group by true class, then put FluxStack-correct genes first for readability.
    base = base.sort_values(['class_order', 'fluxstack_correct', 'gene_id'], ascending=[True, False, True]).reset_index(drop=True)
    base.drop(columns=['class_order', 'fluxstack_correct']).to_csv(OUT / 'intuitive_prediction_grid_alloc100_source.csv', index=False)
    return base


def plot_overall(ax, df):
    report = load_reporting_metrics()
    m = report.set_index("method")[["accuracy_mean", "macro_f1_mean"]]
    m = m.rename(columns={"accuracy_mean": "accuracy", "macro_f1_mean": "macro_f1"}).loc[METHODS]
    m.to_csv(OUT / "intuitive_prediction_grid_alloc100_metrics.csv")
    x = np.arange(len(METHODS))
    width = 0.35
    ax.bar(x - width/2, m["accuracy"], width, color="#4477AA", edgecolor="black", linewidth=0.4, label="Accuracy")
    ax.bar(x + width/2, m["macro_f1"], width, color="#CC6677", edgecolor="black", linewidth=0.4, label="Macro-F1")
    for i, method in enumerate(METHODS):
        ax.text(i - width/2, m.loc[method, "accuracy"] + 0.018, f"{m.loc[method, 'accuracy']:.2f}", ha="center", fontsize=8)
        ax.text(i + width/2, m.loc[method, "macro_f1"] + 0.018, f"{m.loc[method, 'macro_f1']:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, [METHOD_LABELS[m] for m in METHODS], rotation=0)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Held-out test score")
    ax.set_title("Overall performance (split161 reporting mean)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.2)


def plot_grid(ax, table):
    n = len(table)
    ax.set_xlim(0, len(COLS))
    ax.set_ylim(0, n)
    ax.invert_yaxis()

    for r, row in table.iterrows():
        values = [row[col] for col in COLS]
        for c, value in enumerate(values):
            color = COLORS[value]
            if c == 0:
                edge = "black"; lw = 0.45; alpha = 0.95
            else:
                method = COLS[c]
                is_correct = bool(row[f"{method}_correct"])
                edge = "black" if is_correct else "#B2182B"
                lw = 0.8 if is_correct else 1.5
                alpha = 0.92 if is_correct else 0.45
            ax.add_patch(Rectangle((c + 0.04, r + 0.08), 0.92, 0.84,
                                   facecolor=color, edgecolor=edge, linewidth=lw, alpha=alpha))
            if c > 0 and not bool(row[f"{COLS[c]}_correct"]):
                ax.text(c + 0.5, r + 0.52, "x", ha="center", va="center", color="#7F0000", fontsize=8, fontweight="bold")
        ax.text(-0.10, r + 0.5, row["gene_label"], ha="right", va="center", fontsize=5.7, color="0.25")

    # horizontal separators between true classes
    for cls in SHORT[1:]:
        first = table.index[table["True"] == cls]
        if len(first):
            y = first[0]
            ax.hlines(y, 0, len(COLS), colors="0.25", linewidth=0.7)

    col_labels = ["True", *[METHOD_LABELS[m] for m in METHODS]]
    ax.set_xticks(np.arange(len(COLS)) + 0.5, col_labels, rotation=0)
    ax.xaxis.tick_bottom()
    ax.tick_params(axis="x", bottom=True, top=False, labelbottom=True, labeltop=False, pad=6)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Each held-out gene: true class vs model prediction", pad=18)

def plot_class_gain(ax, df):
    # Very simple: how many test genes each method gets right within each true class.
    rows = []
    for method in METHODS:
        sub = df[df['method'] == method]
        for cls in SHORT:
            s = sub[sub['class'] == cls]
            rows.append({'method': method, 'class': cls, 'correct': int(s['correct'].sum()), 'total': len(s), 'recall': s['correct'].mean()})
    rec = pd.DataFrame(rows)
    rec.to_csv(OUT / 'intuitive_prediction_grid_alloc100_class_recall.csv', index=False)
    x = np.arange(len(SHORT))
    width = 0.18
    offsets = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2) * width
    for i, method in enumerate(METHODS):
        vals = rec[rec['method'] == method].set_index('class').loc[SHORT, 'recall']
        ax.bar(x + offsets[i], vals, width=width, color=METHOD_COLORS[method], edgecolor='black', linewidth=0.35, label=METHOD_LABELS[method])
        for j, cls in enumerate(SHORT):
            row = rec[(rec['method'] == method) & (rec['class'] == cls)].iloc[0]
            ax.text(j + offsets[i], row['recall'] + 0.025, f"{row['correct']}/{row['total']}", ha='center', fontsize=6.2, rotation=90)
    ax.set_xticks(x, SHORT)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Recall')
    ax.set_title('Correct genes per class (model_seed=1)')
    ax.grid(axis='y', alpha=0.2)
    ax.legend(frameon=False, fontsize=7, loc='upper right')


def main():
    df = load_test()
    table = build_gene_table(df)

    fig = plt.figure(figsize=(10.2, 9.2), constrained_layout=False)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.75], height_ratios=[0.88, 1.12], hspace=0.35, wspace=0.42)
    ax_perf = fig.add_subplot(gs[0, 0])
    ax_class = fig.add_subplot(gs[1, 0])
    ax_grid = fig.add_subplot(gs[:, 1])

    plot_overall(ax_perf, df)
    plot_class_gain(ax_class, df)
    plot_grid(ax_grid, table)

    handles = [Patch(facecolor=COLORS[c], edgecolor="black", label=c) for c in SHORT]
    handles += [Patch(facecolor="white", edgecolor="black", label="correct"), Patch(facecolor="white", edgecolor="#B2182B", label="wrong / red x")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.56, 0.015))

    for label, ax in zip(['a', 'b', 'c'], [ax_perf, ax_class, ax_grid]):
        ax.text(-0.13, 1.08, label, transform=ax.transAxes, fontsize=13, fontweight='bold', va='top')

    fig.suptitle('FluxStack split161 four-class held-out calls', fontsize=13, fontweight='bold', y=0.985)
    fig.text(0.5, 0.952, 'split_seed=161 test set; right panel shows representative model_seed=1 gene calls.', ha='center', fontsize=8.5, color='0.25')
    fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.12)

    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / f'intuitive_test_prediction_grid_alloc100.{ext}', dpi=320 if ext == 'png' else None)
    plt.close(fig)
    print(OUT / 'intuitive_test_prediction_grid_alloc100.png')

if __name__ == '__main__':
    main()
