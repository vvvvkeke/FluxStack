from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch


BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR / "1-s2.0-S2211124718314852-mmc4.csv"
OUT_DIR = BASE_DIR / "figures" / "biology_analysis"
OUT_STEM = "proteome_allocation_bottleneck"
SUMMARY_CSV = OUT_DIR / f"{OUT_STEM}_source_data.csv"

LOW_CONDITION = "Light-60"
HIGH_CONDITION = "Light-1000"
SECTOR_MODEL_CATEGORIES = {"PSET", "LHC"}


def curved_band(ax, x0, x1, y0_low, y0_high, y1_low, y1_high, color, alpha=0.3, zorder=1):
    """Draw a smooth filled band between two stacked-bar segments."""
    dx = (x1 - x0) * 0.42
    verts = [
        (x0, y0_low),
        (x0 + dx, y0_low),
        (x1 - dx, y1_low),
        (x1, y1_low),
        (x1, y1_high),
        (x1 - dx, y1_high),
        (x0 + dx, y0_high),
        (x0, y0_high),
        (x0, y0_low),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    patch = PathPatch(
        MplPath(verts, codes),
        facecolor=color,
        edgecolor="none",
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def gradient_band(ax, x0, x1, y0_low, y0_high, y1_low, y1_high, left_color, right_color, alpha=0.3):
    """Draw a smooth band filled with a left-to-right color transition."""
    clip = curved_band(
        ax,
        x0,
        x1,
        y0_low,
        y0_high,
        y1_low,
        y1_high,
        color="none",
        alpha=0.0,
        zorder=1.1,
    )

    n = 512
    left = np.array(to_rgba(left_color))
    right = np.array(to_rgba(right_color))
    rgba = left + (right - left) * np.linspace(0, 1, n)[:, None]
    rgba[:, 3] = alpha
    image = np.tile(rgba[None, :, :], (2, 1, 1))
    im = ax.imshow(
        image,
        extent=[x0, x1, 0, 100],
        origin="lower",
        aspect="auto",
        interpolation="bicubic",
        zorder=1.1,
    )
    im.set_clip_path(clip)
    return im


def load_real_allocation():
    """Compute PSET+LHC proteome-sector fractions from the Jahn et al. table."""
    df = pd.read_csv(DATA_CSV)
    required = {"condition", "model.category", "mean_massfraction"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {DATA_CSV}: {sorted(missing)}")

    df = df[df["condition"].isin([LOW_CONDITION, HIGH_CONDITION])].copy()
    df["mean_massfraction"] = pd.to_numeric(df["mean_massfraction"], errors="coerce").fillna(0.0)
    df["is_light_sector"] = df["model.category"].isin(SECTOR_MODEL_CATEGORIES)

    rows = []
    for condition in [LOW_CONDITION, HIGH_CONDITION]:
        sub = df[df["condition"].eq(condition)]
        total = float(sub["mean_massfraction"].sum())
        sector = float(sub.loc[sub["is_light_sector"], "mean_massfraction"].sum())
        pct = 100.0 * sector / total if total else np.nan
        rows.append(
            {
                "condition": condition,
                "light": int(str(condition).split("-")[1]),
                "sector_definition": "model.category in {PSET, LHC}",
                "sector_mass_fraction": sector,
                "total_mass_fraction": total,
                "light_sector_percent": pct,
                "other_proteome_percent": 100.0 - pct,
            }
        )

    summary = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_CSV, index=False)
    return summary


def make_figure():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.labelsize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    summary = load_real_allocation()
    labels = ["Low Light\n(60 umol photons)", "High Light\n(1000 umol photons)"]
    x = np.array([0.0, 1.0])
    width = 0.34

    light_sector = summary["light_sector_percent"].to_numpy(dtype=float)
    other_sector = summary["other_proteome_percent"].to_numpy(dtype=float)

    teal = "#49B7AE"
    pale_low = "#DDE8DC"
    pale_high = "#E8ECEF"
    accent = "#F2A65A"
    ink = "#263238"
    grid = "#D9DEE2"

    fig, ax = plt.subplots(figsize=(7.8, 5.1), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    left_edge = x[0] + width / 2
    right_edge = x[1] - width / 2

    curved_band(
        ax,
        left_edge,
        right_edge,
        0,
        light_sector[0],
        0,
        light_sector[1],
        teal,
        alpha=0.30,
        zorder=1,
    )
    gradient_band(
        ax,
        left_edge,
        right_edge,
        light_sector[0],
        100,
        light_sector[1],
        100,
        pale_low,
        pale_high,
        alpha=0.34,
    )

    ax.bar(
        x,
        light_sector,
        width=width,
        color=teal,
        edgecolor="white",
        linewidth=1.3,
        zorder=3,
    )
    ax.bar(
        x,
        other_sector,
        bottom=light_sector,
        width=width,
        color=[pale_low, pale_high],
        edgecolor="white",
        linewidth=1.3,
        zorder=3,
    )

    for xpos, bottom_pct, top_pct in zip(x, light_sector, other_sector):
        ax.text(
            xpos,
            bottom_pct / 2,
            f"{bottom_pct:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=12,
            fontweight="bold",
            zorder=4,
        )
        ax.text(
            xpos,
            bottom_pct + top_pct / 2,
            f"{top_pct:.1f}%",
            ha="center",
            va="center",
            color=ink,
            fontsize=12,
            fontweight="bold",
            zorder=4,
        )

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=teal, edgecolor="none"),
        plt.Rectangle((0, 0), 1, 1, facecolor=pale_high, edgecolor="none"),
    ]
    ax.legend(
        legend_handles,
        [
            "PSET + LHC sector",
            "Other proteome",
        ],
        loc="upper left",
        bbox_to_anchor=(0.02, 1.02),
        frameon=False,
        fontsize=11,
        handlelength=1.2,
        handletextpad=0.5,
        borderaxespad=0,
    )

    ax.annotate(
        "$E_{\\mathit{pool}}$",
        xy=(x[1] + 0.35, 50),
        ha="left",
        va="center",
        fontsize=14,
        color=ink,
    )
    ax.annotate(
        "",
        xy=(x[1] + 0.30, 100),
        xytext=(x[1] + 0.30, 0),
        arrowprops=dict(arrowstyle="<->", color=ink, lw=1.4, shrinkA=0, shrinkB=0),
    )

    ax.set_title("Proteome Allocation Across Light Conditions", color=ink, pad=14, fontweight="bold")
    ax.set_ylabel(r"Proteome allocation (% of $E_{\mathit{pool}}$)", color=ink)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=ink)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)], color=ink)
    ax.set_ylim(0, 112)
    ax.set_xlim(-0.68, 1.58)
    ax.grid(axis="y", color=grid, linewidth=0.9, alpha=0.65)
    ax.set_axisbelow(True)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#9AA5AA")
    ax.spines["bottom"].set_color("#9AA5AA")
    ax.tick_params(axis="both", length=0)

    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT_DIR / f"{OUT_STEM}.{ext}", dpi=600, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    make_figure()
