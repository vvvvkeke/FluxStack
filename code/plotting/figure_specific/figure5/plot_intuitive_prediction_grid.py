from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

OUT = Path("/home/huangjiesheng/flux_sampling/Synechocystis sp/4class/image")
PRED_CSV = OUT / "fig4_split161_final_grid_predictions.csv"
REPORT_METRICS_CSV = Path("/home/huangjiesheng/flux_sampling/final/FluxStack/data/source_data/fig5_final_four_class_model_progression_split161.csv")
METHODS = ["FBA", "light-aware kdFBA", "FCL", "FluxStack"]
COLS = ["True", *METHODS]
METHOD_LABELS = {method: method for method in METHODS}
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


def load_test():
    df = pd.read_csv(PRED_CSV)
    df = df[df["split"] == "test"].copy()
    return df


def load_reporting_metrics():
    report = pd.read_csv(REPORT_METRICS_CSV)
    report["method"] = report["display_method"].map(REPORT_METHOD_LABELS)
    report = report.dropna(subset=["method"]).set_index("method").loc[METHODS].reset_index()
    report.to_csv(OUT / "intuitive_prediction_grid_reporting_metrics.csv", index=False)
    return report


def build_gene_table(df):
    base = df[df['method'] == METHODS[0]][['gene_id', 'class', 'y']].copy()
    base = base.rename(columns={'class': 'True'})
    for method in METHODS:
        sub = df[df['method'] == method][['gene_id', 'pred', 'correct']].copy()
        sub = sub.rename(columns={'pred': method, 'correct': f'{method}_correct'})
        base = base.merge(sub, on='gene_id', how='left')
    base['class_order'] = base['True'].map({c: i for i, c in enumerate(SHORT)})
    base["fluxstack_correct"] = base["FluxStack_correct"].astype(int)
    # Group by true class, then put FluxStack-correct genes first for readability.
    base = base.sort_values(['class_order', 'fluxstack_correct', 'gene_id'], ascending=[True, False, True]).reset_index(drop=True)
    base.drop(columns=['class_order', 'fluxstack_correct']).to_csv(OUT / 'intuitive_prediction_grid_source.csv', index=False)
    return base


def plot_overall(ax, df):
    report = load_reporting_metrics()
    m = report.set_index("method")[["accuracy_mean", "macro_f1_mean"]]
    m = m.rename(columns={"accuracy_mean": "accuracy", "macro_f1_mean": "macro_f1"}).loc[METHODS]
    m.to_csv(OUT / "intuitive_prediction_grid_metrics.csv")
    x = np.arange(len(METHODS))
    width = 0.35
    ax.bar(x - width/2, m["accuracy"], width, color="#4477AA", edgecolor="black", linewidth=0.4, label="Accuracy")
    ax.bar(x + width/2, m["macro_f1"], width, color="#CC6677", edgecolor="black", linewidth=0.4, label="Macro-F1")
    for i, method in enumerate(METHODS):
        ax.text(i - width/2, m.loc[method, "accuracy"] + 0.018, f"{m.loc[method, 'accuracy']:.2f}", ha="center", fontsize=8)
        ax.text(i + width/2, m.loc[method, "macro_f1"] + 0.018, f"{m.loc[method, 'macro_f1']:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, [METHOD_LABELS[m] for m in METHODS], rotation=15)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Held-out test score")
    ax.set_title("Overall performance (split161 reporting mean)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.2)


def plot_prediction_distribution(ax, table):
    rows = []
    group_centers = {}
    y = 0.0
    row_gap = 0.82
    group_gap = 0.54
    bar_height = 0.50

    for true_cls in SHORT:
        sub = table[table["True"] == true_cls]
        total = len(sub)
        start_y = y
        for method in METHODS:
            counts = sub[method].value_counts().reindex(SHORT, fill_value=0)
            correct = int(counts[true_cls])
            left = 0.0
            for pred_cls in SHORT:
                count = int(counts[pred_cls])
                frac = count / total if total else 0.0
                rows.append({
                    "true_class": true_cls,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "pred_class": pred_cls,
                    "count": count,
                    "total": total,
                    "fraction": frac,
                    "correct": correct,
                })
                if count:
                    ax.barh(y, frac, left=left, height=bar_height,
                            color=COLORS[pred_cls], edgecolor="white", linewidth=0.55)
                    if frac >= 0.16:
                        ax.text(left + frac / 2, y, str(count), ha="center", va="center",
                                fontsize=6.6, color="0.15")
                left += frac
            ax.add_patch(Rectangle((0, y - bar_height / 2), 1.0, bar_height,
                                   facecolor="none", edgecolor="0.30", linewidth=0.45))
            ax.text(-0.035, y, METHOD_LABELS[method], ha="right", va="center", fontsize=7.0)
            ax.text(1.04, y, f"{correct}/{total}", ha="left", va="center", fontsize=7.0, color="0.20")
            y += row_gap
        group_centers[true_cls] = start_y + row_gap * (len(METHODS) - 1) / 2
        y += group_gap

    pd.DataFrame(rows).to_csv(OUT / "intuitive_prediction_grid_distribution.csv", index=False)

    for true_cls, center in group_centers.items():
        total = int((table["True"] == true_cls).sum())
        ax.text(-0.31, center, f"True {true_cls}\n(n={total})", ha="right", va="center",
                fontsize=7.4, color="0.20", linespacing=1.15)

    for boundary in range(1, len(SHORT)):
        y_sep = boundary * (len(METHODS) * row_gap + group_gap) - group_gap / 2 - row_gap / 2
        ax.hlines(y_sep, -0.34, 1.16, color="0.82", linewidth=0.65)

    ax.text(1.04, -0.82, "correct", ha="left", va="center", fontsize=7.0, color="0.25")
    ax.set_xlim(-0.36, 1.18)
    ax.set_ylim(-0.55, y - group_gap + 0.45)
    ax.invert_yaxis()
    ax.set_xlabel("Fraction of genes in each true class")
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.50, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", alpha=0.16)
    ax.set_title("Predicted-class distribution by true class (model_seed=1)", pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)

def plot_class_gain(ax, df):
    # Very simple: how many test genes each method gets right within each true class.
    rows = []
    for method in METHODS:
        sub = df[df['method'] == method]
        for cls in SHORT:
            s = sub[sub['class'] == cls]
            rows.append({'method': method, 'class': cls, 'correct': int(s['correct'].sum()), 'total': len(s), 'recall': s['correct'].mean()})
    rec = pd.DataFrame(rows)
    rec.to_csv(OUT / 'intuitive_prediction_grid_class_recall.csv', index=False)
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
    plot_prediction_distribution(ax_grid, table)

    handles = [Patch(facecolor=COLORS[c], edgecolor='black', label=c) for c in SHORT]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.61, 0.015), title='Class color')

    for label, ax in zip(['a', 'b', 'c'], [ax_perf, ax_class, ax_grid]):
        ax.text(-0.13, 1.08, label, transform=ax.transAxes, fontsize=13, fontweight='bold', va='top')

    fig.suptitle('FluxStack improves split161 held-out four-class calls', fontsize=13, fontweight='bold', y=0.985)
    fig.text(0.5, 0.952, 'Overall scores use split161 reporting means; class panels use representative model_seed=1 gene calls.', ha='center', fontsize=8.5, color='0.25')
    fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.08)

    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / f'intuitive_test_prediction_grid.{ext}', dpi=320 if ext == 'png' else None)
    plt.close(fig)
    print(OUT / 'intuitive_test_prediction_grid.png')

if __name__ == '__main__':
    main()
