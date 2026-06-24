#!/usr/bin/env python3
"""
Combine the CRISPRi four-class scatter plot with the intuitive prediction grid.

The script also exports the CRISPRi scatter source data to the image/prism
folder for GraphPad Prism.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("/home/huangjiesheng/flux_sampling")
IMAGE_DIR = ROOT / "Synechocystis sp" / "4class" / "image"
PRISM_DIR = IMAGE_DIR / "prism"
SCATTER_PNG = ROOT / "Synechocystis sp" / "figures" / "biology_analysis" / "fig3b_crispri_scatter_4class.png"
GRID_PNG = IMAGE_DIR / "intuitive_test_prediction_grid.png"
SCATTER_SOURCE = ROOT / "Synechocystis sp" / "figures" / "source_data" / "fig3b_essentiality_heatmap.csv"

COLORS = {
    "Constitutively essential": "#c0392b",
    "High-light essential": "#e67e22",
    "Low-light essential": "#27ae60",
    "Condition-neutral": "#2980b9",
}
CAT_TO_CLASS = {
    "Constitutively essential": "LIE",
    "High-light essential": "HLE",
    "Low-light essential": "LLE",
    "Condition-neutral": "LINE",
}


def export_prism_data() -> None:
    PRISM_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SCATTER_SOURCE)
    df["fitness_hl"] = df["fitness_HC, HL"].astype(float)
    df["fitness_ll"] = df["fitness_HC, LL"].astype(float)
    df["class"] = df["dynamic_category"].map(CAT_TO_CLASS)
    df["color"] = df["dynamic_category"].map(COLORS)
    df["hl_minus_ll"] = df["fitness_hl"] - df["fitness_ll"]
    df["ll_minus_hl"] = df["fitness_ll"] - df["fitness_hl"]
    df["more_essential_condition"] = np.select(
        [df["fitness_hl"] < df["fitness_ll"], df["fitness_ll"] < df["fitness_hl"]],
        ["High light", "Low light"],
        default="Tie",
    )

    scatter_cols = [
        "gene_id",
        "dynamic_category",
        "class",
        "fitness_ll",
        "fitness_hl",
        "hl_minus_ll",
        "ll_minus_hl",
        "more_essential_condition",
        "mean_fitness",
        "fitness_std",
        "color",
    ]
    df[scatter_cols].to_csv(PRISM_DIR / "crispri_scatter_4class_source_long.csv", index=False)

    wide = df.pivot_table(
        index="gene_id",
        columns="class",
        values=["fitness_ll", "fitness_hl"],
        aggfunc="first",
    )
    wide.columns = [f"{metric}_{cls}" for metric, cls in wide.columns]
    wide.reset_index().to_csv(PRISM_DIR / "crispri_scatter_4class_source_wide.csv", index=False)

    summary = (
        df.groupby(["dynamic_category", "class"], as_index=False)
        .agg(
            n_genes=("gene_id", "count"),
            mean_fitness_ll=("fitness_ll", "mean"),
            mean_fitness_hl=("fitness_hl", "mean"),
            mean_hl_minus_ll=("hl_minus_ll", "mean"),
            median_hl_minus_ll=("hl_minus_ll", "median"),
        )
    )
    summary.to_csv(PRISM_DIR / "crispri_scatter_4class_summary.csv", index=False)

    pd.DataFrame(
        [{"dynamic_category": k, "class": CAT_TO_CLASS[k], "color": v} for k, v in COLORS.items()]
    ).to_csv(PRISM_DIR / "crispri_scatter_4class_color_legend.csv", index=False)


def get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    ]:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def combine_images() -> None:
    scatter = Image.open(SCATTER_PNG).convert("RGBA")
    grid = Image.open(GRID_PNG).convert("RGBA")

    target_w = max(scatter.width, grid.width)

    def resize_to_width(im: Image.Image, width: int) -> Image.Image:
        if im.width == width:
            return im
        height = int(round(im.height * width / im.width))
        return im.resize((width, height), Image.Resampling.LANCZOS)

    scatter = resize_to_width(scatter, target_w)
    grid = resize_to_width(grid, target_w)

    label_h = 86
    gap = 34
    margin = 36
    canvas = Image.new("RGBA", (target_w + 2 * margin, scatter.height + grid.height + 2 * label_h + gap + 2 * margin), "white")
    draw = ImageDraw.Draw(canvas)
    font = get_font(42)

    y = margin
    draw.text((margin, y), "A  CRISPRi light-dependent fitness landscape", fill="#111111", font=font)
    y += label_h
    canvas.alpha_composite(scatter, (margin, y))
    y += scatter.height + gap
    draw.text((margin, y), "B  Held-out test prediction grid", fill="#111111", font=font)
    y += label_h
    canvas.alpha_composite(grid, (margin, y))

    out_png = IMAGE_DIR / "combined_crispri_scatter_prediction_grid.png"
    out_pdf = IMAGE_DIR / "combined_crispri_scatter_prediction_grid.pdf"
    rgb = canvas.convert("RGB")
    rgb.save(out_png, dpi=(300, 300))

    fig_w = rgb.width / 300
    fig_h = rgb.height / 300
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.imshow(rgb)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(out_pdf, dpi=300)
    plt.close(fig)
    print(f"Saved {out_png}")
    print(f"Saved {out_pdf}")


def main() -> None:
    export_prism_data()
    combine_images()
    print(f"Exported Prism files to {PRISM_DIR}")


if __name__ == "__main__":
    main()
