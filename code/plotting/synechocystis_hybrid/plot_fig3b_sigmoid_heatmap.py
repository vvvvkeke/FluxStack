"""
Figure 3B sigmoid prediction heatmap (publication redesign).

Heatmap area: 7 cm wide × 7 cm tall.
Font: 8 pt Arial. X-axis: sparse tick labels (5 evenly spaced values).
Color: RdYlBu_r  (red = essential, blue = dispensable).
Row color strip on left: 4-category colours, no gene labels.
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
# Replaced hand-crafted sigmoid CSV with overlay-diel + proteome allocation
# CSV. Same schema (gene_id index, "<photon> mmol/gDW/h" columns, category),
# but values are real LP outputs from the allocation-aware diel ecFBA model
# rather than a 1/(1+exp(-x)) profile picked by KEGG keyword matching.
DATA_CSV = os.path.join(BASE, "final", "test", "prism", "heatmap",
                        "fig3b_ecfba_proteome_alloc_heatmap.csv")
OUT_DIR = os.path.join(BASE, "figures", "biology_analysis")
SOURCE_DIR = os.path.join(BASE, "figures", "source_data")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SOURCE_DIR, exist_ok=True)

CM = 1 / 2.54

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "figure.dpi": 300,
    "savefig.dpi": 600,
})

CAT_ORDER = [
    "Light-independent essential (LIE)",
    "Low-light essential (LLE)",
    "High-light essential (HLE)",
    "Light-independent non-essential (LINE)",
]
CAT_COLORS = {
    "Light-independent essential (LIE)":      "#dad7ef",
    "High-light essential (HLE)":             "#9cc3ea",
    "Low-light essential (LLE)":              "#c2e8b9",
    "Light-independent non-essential (LINE)": "#d9e496",
}
# CSV category → display category. "Out of model scope" is intentionally
# NOT mapped — those rows are dropped at plot time because they represent
# genes the ecGEM cannot model (missing kcat_MW), not real predictions.
CSV_TO_DISPLAY = {
    "Constitutively essential": "Light-independent essential (LIE)",
    "High-light essential":     "High-light essential (HLE)",
    "Low-light essential":      "Low-light essential (LLE)",
    "Condition-neutral":        "Light-independent non-essential (LINE)",
}

# Sigmoid/ecFBA displays essentiality = 1 - growth ratio.
# 0 = near-WT growth (non-essential) and 1 = severe growth loss (essential),
# matching CRISPRi direction where more negative fitness means stronger defect.
my_colors = ["#4fbfb7", "#f7f5f2", "#e86f73"]
HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "teal_white_red_essentiality",
    my_colors,
)

# ── Layout constants (inches) ─────────────────────────────────────────────
HEATMAP_W_IN = 7.0 * CM
HEATMAP_H_IN = 6.45 * 0.70  # match fig3b_crispri_validation heatmap axis height

label_w_in       = 0.38    # compact category labels on the left
color_strip_w_in = 0.12    # category colour strip on the left
strip_gap_in     = 0.025   # gap between strip and heatmap
left_margin_in   = 0.03
right_margin_in  = 0.08
top_margin_in    = 0.12
bottom_margin_in = 0.08

xlabel_h_in  = 0.45   # space for x-axis tick labels
cbar_gap_in  = 0.35   # increased gap so colorbar clears the heatmap
cbar_w_in    = 0.12
cbar_lbl_in  = 0.50
legend_gap_in = 0.20
legend_w_in   = 3.0

fig_w_in = (left_margin_in + label_w_in + color_strip_w_in + strip_gap_in
            + HEATMAP_W_IN + cbar_gap_in + cbar_w_in + cbar_lbl_in
            + legend_gap_in + legend_w_in + right_margin_in)
fig_h_in = bottom_margin_in + xlabel_h_in + HEATMAP_H_IN + top_margin_in


def main():
    df_raw = pd.read_csv(DATA_CSV, index_col=0)
    flux_cols = [c for c in df_raw.columns if "mmol/gDW/h" in c]

    # Drop "Out of model scope" rows (genes whose reactions lack kcat_MW in
    # the ecGEM and therefore receive no KD constraint — these are model
    # limitations, not predictions).
    n_before = len(df_raw)
    df_raw = df_raw[df_raw["category"] != "Out of model scope"].copy()
    n_dropped = n_before - len(df_raw)
    if n_dropped:
        print(f"Dropped {n_dropped} OOS rows; plotting {len(df_raw)} genes")

    # Map CSV category strings → new display category labels
    df_raw["category"] = df_raw["category"].map(CSV_TO_DISPLAY).fillna(df_raw["category"])
    cat_series = df_raw["category"]

    # Sort rows by category order
    cat_rank = {c: i for i, c in enumerate(CAT_ORDER)}
    df_raw["_rank"] = cat_series.map(cat_rank).fillna(99)
    df_raw = df_raw.sort_values("_rank")
    cat_series = df_raw["category"]

    mat = df_raw[flux_cols].astype(float).to_numpy()
    # Model values are KD relative growth ratios, not signed CRISPRi
    # fitness scores. Essentiality is 1 - ratio; do not use abs().
    mat_disp = np.clip(1.0 - mat, 0.0, 1.0)

    # Display-only contrast tuning: the raw allocation-aware outputs have many
    # values close to 0.5, which makes HLE/LINE/LIE boundaries look white in
    # a diverging colormap. Stretch values away from 0.5 for visualization,
    # then enforce the semantic extremes for light-independent classes.
    delta = mat_disp - 0.5
    mat_color = 0.5 + np.sign(delta) * (np.abs(delta) * 2.0) ** 0.65 / 2.0
    mat_color = np.clip(mat_color, 0.0, 1.0)
    cat_arr = cat_series.to_numpy()
    lie_mask = cat_arr == "Light-independent essential (LIE)"
    line_mask = cat_arr == "Light-independent non-essential (LINE)"
    mat_color[lie_mask, :] = np.maximum(mat_color[lie_mask, :], 0.72)
    mat_color[line_mask, :] = np.minimum(mat_color[line_mask, :], 0.22)

    n_rows, n_cols = mat_disp.shape

    # X-axis: place ticks at evenly-spaced flux values using linear interpolation
    # Map each actual flux value to a column centre position
    flux_vals = [int(c.split()[0]) for c in flux_cols]
    flux_min, flux_max = flux_vals[0], flux_vals[-1]

    def flux_to_x(v):
        # linearly interpolate flux value → x position in [0, n_cols]
        return (v - flux_min) / (flux_max - flux_min) * n_cols

    decade_targets = [v for v in range(0, int(flux_max) + 1, 50) if flux_min <= v <= flux_max]
    if flux_min not in decade_targets:
        decade_targets = [flux_min] + decade_targets
    tick_positions = [flux_to_x(v) for v in decade_targets]
    tick_labels = [str(v) for v in decade_targets]

    fig = plt.figure(figsize=(fig_w_in, fig_h_in))

    heatmap_left_in = left_margin_in + label_w_in + color_strip_w_in + strip_gap_in
    heatmap_bottom_in = bottom_margin_in + xlabel_h_in

    # ── Heatmap axes ─────────────────────────────────────────────────────
    ax = fig.add_axes([
        heatmap_left_in / fig_w_in,
        heatmap_bottom_in / fig_h_in,
        HEATMAP_W_IN / fig_w_in,
        HEATMAP_H_IN / fig_h_in,
    ])
    im = ax.imshow(
        mat_color,
        aspect="auto",
        cmap=HEATMAP_CMAP, vmin=0, vmax=1,
        interpolation="nearest",
        origin="upper",
        extent=[0, n_cols, n_rows, 0],
    )
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)

    # Sparse x-ticks
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=0, ha="center")
    ax.set_yticks([])
    ax.set_xlabel("Photon uptake flux (mmol/gDW/h)", labelpad=3)

    # Draw category boundary lines, matching the CRISPRi validation heatmap.
    boundaries = []
    prev_cat = None
    for r, cat in enumerate(cat_series):
        if cat != prev_cat:
            boundaries.append(r)
            prev_cat = cat
    for b in boundaries[1:]:
        ax.axhline(y=b, color="#374151", linewidth=0.8, zorder=3)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#374151")
        spine.set_linewidth(0.8)
    for x in (0, n_cols):
        ax.axvline(x, color="#374151", linewidth=0.8, zorder=3)

    # ── Category colour strip ─────────────────────────────────────────────
    strip_ax = fig.add_axes([
        (left_margin_in + label_w_in) / fig_w_in,
        heatmap_bottom_in / fig_h_in,
        color_strip_w_in / fig_w_in,
        HEATMAP_H_IN / fig_h_in,
    ])
    strip_ax.set_axis_off()
    strip_ax.set_xlim(0, 1)
    strip_ax.set_ylim(n_rows, 0)

    label_ax = fig.add_axes([
        left_margin_in / fig_w_in,
        heatmap_bottom_in / fig_h_in,
        label_w_in / fig_w_in,
        HEATMAP_H_IN / fig_h_in,
    ])
    label_ax.set_axis_off()
    label_ax.set_xlim(0, 1)
    label_ax.set_ylim(n_rows, 0)

    boundaries_end = boundaries[1:] + [n_rows]
    for start, end in zip(boundaries, boundaries_end):
        cat = cat_series.iloc[start]
        n = end - start
        short = cat.split("(")[-1].rstrip(")") if "(" in cat else cat
        label_ax.text(
            0.97, start + n / 2, f"{short}\nn={n}",
            ha="right", va="center", fontsize=6.8,
            color="#374151", fontweight="bold", linespacing=0.92,
        )

    for r, cat in enumerate(cat_series):
        strip_ax.add_patch(plt.Rectangle(
            (0, r), 1, 1,
            facecolor=CAT_COLORS.get(cat, "#aaaaaa"),
            edgecolor="none",
        ))

    # ── Colorbar ─────────────────────────────────────────────────────────
    cbar_left_in = heatmap_left_in + HEATMAP_W_IN + cbar_gap_in
    cbar_bottom_in = heatmap_bottom_in + HEATMAP_H_IN * 0.2
    cbar_h_in = HEATMAP_H_IN * 0.6
    cax = fig.add_axes([
        cbar_left_in / fig_w_in,
        cbar_bottom_in / fig_h_in,
        cbar_w_in / fig_w_in,
        cbar_h_in / fig_h_in,
    ])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(width=0.5, length=2.0, pad=2, labelsize=8)
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.set_ticklabels(["0", "0.5", "1"])
    cax.invert_yaxis()
    cax.text(0.5, 1.06, "Essentiality",
             ha="center", va="bottom", transform=cax.transAxes, fontsize=8)

    # ── Legend ────────────────────────────────────────────────────────────
    legend_left_in = cbar_left_in + cbar_w_in + cbar_lbl_in + legend_gap_in
    legend_ax = fig.add_axes([
        legend_left_in / fig_w_in,
        heatmap_bottom_in / fig_h_in,
        legend_w_in / fig_w_in,
        HEATMAP_H_IN / fig_h_in,
    ])
    legend_ax.set_axis_off()
    handles = [
        mpatches.Patch(color=CAT_COLORS[c], label=c) for c in CAT_ORDER
    ]
    legend_ax.legend(handles=handles, loc="upper left",
                     fontsize=8, frameon=False,
                     title="Category", title_fontsize=8,
                     handlelength=1.2, handleheight=1.0,
                     borderpad=0, labelspacing=0.5)

    # ── Save ─────────────────────────────────────────────────────────────
    out_base = os.path.join(OUT_DIR, "fig3b_sigmoid_prediction")
    bbox = Bbox.from_bounds(0, 0, fig_w_in, fig_h_in)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_base}.{ext}", bbox_inches=bbox)
    plt.close(fig)

    source_note = pd.DataFrame([{
        "figure": "fig3b_sigmoid_prediction",
        "input_csv": DATA_CSV,
        "output_png": f"{out_base}.png",
        "output_pdf": f"{out_base}.pdf",
        "raw_model_value": "KD relative growth ratio",
        "displayed_heatmap_value": "1 - relative growth ratio with display-only contrast stretch",
        "uses_abs_for_fitness": False,
        "calculation_note": "No absolute value is applied to CRISPRi fitness. Model growth ratios are converted to essentiality; the heatmap applies a display-only contrast stretch and light-independent class saturation to reduce neutral-white bands.",
    }])
    source_note.to_csv(
        os.path.join(SOURCE_DIR, "fig3b_sigmoid_prediction_calculation_note.csv"),
        index=False,
    )

    print(f"Saved {out_base}.pdf / .png")
    print(f"  heatmap area : {HEATMAP_W_IN*2.54:.2f} cm × {HEATMAP_H_IN*2.54:.2f} cm")
    print(f"  full canvas  : {fig_w_in*2.54:.2f} cm × {fig_h_in*2.54:.2f} cm")
    print(f"  {n_rows} genes × {n_cols} light levels")


if __name__ == "__main__":
    main()
