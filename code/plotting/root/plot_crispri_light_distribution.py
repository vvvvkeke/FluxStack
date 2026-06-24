import os
import warnings
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
SRC_XLSX = os.path.join(BASE, "figures", "source_data", "Supplementary Material 1 dataset information.xlsx")
OUT_DIR = os.path.join(BASE, "figures", "biology_analysis")
SRC_DIR = os.path.join(BASE, "figures", "source_data")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SRC_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})


def save_fig(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"))
    plt.close(fig)


def main():
    df = pd.read_excel(SRC_XLSX, sheet_name="Synechocystis")
    df = df.copy()
    df["light"] = df["light"].astype(str)
    df["ori"] = df["ori"].astype(str)
    df["coding"] = df["coding"].astype(bool)

    # Export source data used for plotting
    plot_df = df[["guide_rna", "fitness", "ori", "light", "coding"]].copy()
    plot_df.to_csv(os.path.join(SRC_DIR, "synechocystis_crispri_light_fitness_distribution.csv"), index=False)

    order = ["100", "300", "0/300"]
    palette = {"100": "#56B4E9", "300": "#D55E00", "0/300": "#009E73"}

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    sns.violinplot(
        data=plot_df,
        x="light",
        y="fitness",
        order=order,
        palette=palette,
        inner=None,
        cut=0,
        linewidth=0.8,
        ax=ax,
    )
    sns.boxplot(
        data=plot_df,
        x="light",
        y="fitness",
        order=order,
        width=0.22,
        showcaps=True,
        showfliers=False,
        boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 0.9, "zorder": 3},
        whiskerprops={"color": "black", "linewidth": 0.9},
        capprops={"color": "black", "linewidth": 0.9},
        medianprops={"color": "black", "linewidth": 1.0},
        ax=ax,
    )

    summary = plot_df.groupby("light")["fitness"].median().reindex(order)
    counts = plot_df.groupby("light").size().reindex(order)
    for idx, light in enumerate(order):
        ax.text(idx, 4.95, f"n={int(counts[light])}", ha="center", va="top", fontsize=8)
        ax.text(idx, summary[light] + 0.18, f"med={summary[light]:.2f}", ha="center", va="bottom", fontsize=8)

    ax.axhline(0, color="#666666", linestyle="--", linewidth=1)
    ax.set_xlabel("Light condition")
    ax.set_ylabel("CRISPRi fitness")
    ax.set_title("Synechocystis CRISPRi fitness distribution across light conditions")
    ax.set_ylim(-7.6, 5.2)
    sns.despine(ax=ax)
    ax.grid(axis="y", linestyle="--", alpha=0.2)

    save_fig(fig, "bio8_crispri_light_fitness_distribution")
    print("Saved bio8_crispri_light_fitness_distribution")


if __name__ == "__main__":
    main()
