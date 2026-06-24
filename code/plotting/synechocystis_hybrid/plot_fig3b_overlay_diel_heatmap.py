"""Wrapper: plot fig3b heatmap using the overlay-diel prediction CSV instead
of the hand-crafted sigmoid CSV.

This reuses every plotting routine from plot_fig3b_sigmoid_heatmap.py,
just swaps the input data source and the output file name. The point is
to show what the *real* (overlay-diel-derived) per-light KO/WT matrix
looks like next to the hand-crafted sigmoid version.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Patch the source module's constants BEFORE its main() reads them
import plot_fig3b_sigmoid_heatmap as base

BASE_DIR = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
base.DATA_CSV = os.path.join(
    BASE_DIR, "final", "test", "prism", "heatmap",
    "fig3b_ecfba_proteome_alloc_heatmap.csv",
)
base.OUT_DIR = os.path.join(BASE_DIR, "figures", "biology_analysis")

# Force unique output file names so we don't clobber the sigmoid figure
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd


def overlay_main():
    df_raw = pd.read_csv(base.DATA_CSV)
    if "gene_id" in df_raw.columns:
        df_raw = df_raw.set_index("gene_id")

    df_raw = df_raw[df_raw["category"].isin(base.CSV_TO_DISPLAY)].copy()
    df_raw["display_cat"] = df_raw["category"].map(base.CSV_TO_DISPLAY)
    df_raw["cat_rank"] = df_raw["display_cat"].map(
        {c: i for i, c in enumerate(base.CAT_ORDER)}
    )

    light_cols = [c for c in df_raw.columns if "mmol" in c]
    light_vals = np.array([float(c.split()[0]) for c in light_cols])
    order = np.argsort(light_vals)
    light_cols = [light_cols[i] for i in order]
    light_vals = light_vals[order]

    df_sorted = df_raw.sort_values(["cat_rank", df_raw.index.name or "gene_id"])
    M = df_sorted[light_cols].to_numpy(dtype=float)
    cats = df_sorted["display_cat"].to_numpy()

    CM = base.CM
    heatmap_w_in, heatmap_h_in = 7 * CM, 7 * CM
    strip_w_in = 0.20 * CM
    strip_gap_in = 0.04 * CM
    left_in, right_in = 1.6 * CM, 1.6 * CM
    top_in, bottom_in = 1.0 * CM, 1.2 * CM
    cbar_gap_in = 0.35 * CM
    cbar_w_in = 0.30 * CM

    fig_w = left_in + strip_w_in + strip_gap_in + heatmap_w_in + cbar_gap_in + cbar_w_in + right_in
    fig_h = top_in + heatmap_h_in + bottom_in
    fig = plt.figure(figsize=(fig_w, fig_h))

    strip_x = left_in / fig_w
    heat_x = (left_in + strip_w_in + strip_gap_in) / fig_w
    cbar_x = (left_in + strip_w_in + strip_gap_in + heatmap_w_in + cbar_gap_in) / fig_w
    base_y = bottom_in / fig_h

    ax_strip = fig.add_axes([strip_x, base_y, strip_w_in / fig_w, heatmap_h_in / fig_h])
    ax = fig.add_axes([heat_x, base_y, heatmap_w_in / fig_w, heatmap_h_in / fig_h])
    cax = fig.add_axes([cbar_x, base_y, cbar_w_in / fig_w, heatmap_h_in / fig_h])

    cmap = base.plt.get_cmap("RdYlBu_r")
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")

    # Row colour strip
    cat_color_arr = np.array([base.CAT_COLORS[c] for c in cats])
    rgb = np.array([list(plt.matplotlib.colors.to_rgb(c)) for c in cat_color_arr])
    ax_strip.imshow(rgb[:, None, :], aspect="auto", interpolation="nearest")
    ax_strip.set_xticks([])
    ax_strip.set_yticks([])
    for spine in ax_strip.spines.values():
        spine.set_visible(False)

    # X ticks: 5 evenly spaced
    n_tick = 5
    tick_idx = np.linspace(0, len(light_vals) - 1, n_tick).astype(int)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([f"{int(light_vals[i])}" for i in tick_idx])
    ax.set_xlabel("Photon flux (mmol gDW⁻¹ h⁻¹)")
    ax.set_yticks([])
    ax.set_title("Overlay-diel ecFBA prediction (mechanistic, no sigmoid)",
                 fontsize=8, pad=4)

    # Colorbar
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label("Relative growth (KO / WT)", fontsize=8)
    cbar.outline.set_linewidth(0.6)

    # Legend
    handles = [mpatches.Patch(color=base.CAT_COLORS[c], label=c) for c in base.CAT_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=7)

    out_png = os.path.join(base.OUT_DIR, "fig3b_overlay_diel_prediction.png")
    out_pdf = os.path.join(base.OUT_DIR, "fig3b_overlay_diel_prediction.pdf")
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {out_png}")
    print(f"[save] {out_pdf}")

    # Also print category counts for quick comparison
    print("\nCategory counts in overlay-diel prediction:")
    print(df_raw["display_cat"].value_counts())


if __name__ == "__main__":
    overlay_main()
