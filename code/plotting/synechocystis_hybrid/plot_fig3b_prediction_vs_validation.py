import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch
import numpy as np
import pandas as pd
from collections import Counter
from scipy import stats

# 设置字体
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "font.size": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "text.usetex": False,
})

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
SRC_DIR = os.path.join(BASE, "figures", "source_data")
OUT_DIR = os.path.join(BASE, "figures", "biology_analysis")
HYBRID_LABEL_CSV = os.path.join(
    BASE, "yao2020_crispri", "hybrid_threshold_m1p5_fluxstack_labels.csv"
)
os.makedirs(OUT_DIR, exist_ok=True)

# 颜色：二分类
C_ESS = "#dad7ef"      # 紫灰 (Essential)
C_NONESS = "#d9e496"   # 浅蓝 (Non-essential)

# 颜色：四分类 (SE紫灰, CE蓝, EP浅蓝, RN浅蓝绿)
C_RN = "#d9e496"   # 浅蓝绿 (Robust Neutral / Condition-neutral)
C_EP = "#c2e8b9"   # 浅蓝 (Engineering Potential / Low-light essential)
C_CE = "#9cc3ea"   # 蓝 (Conditional Essential / High-light essential)
C_SE = "#dad7ef"   # 紫灰 (Static Essential / Constitutively essential)
C_GREY = "#D5D8DC"
C_AMB = "#b8bec8"

# 堆叠顺序：从下到上 LIE(紫灰) -> LLE(浅蓝) -> HLE(蓝) -> LINE(浅蓝绿) -> AMB(灰)
FOUR_LABELS = ["LIE", "LLE", "HLE", "LINE"]
FOUR_COLORS = [C_SE, C_EP, C_CE, C_RN]
CRISPRI_LABELS = ["LIE", "LLE", "HLE", "LINE"]
CRISPRI_COLORS = [C_SE, C_EP, C_CE, C_RN]
BIN_LABELS = ["Essential", "Non-essential"]
BIN_COLORS = [C_ESS, C_NONESS]


def draw_sigmoid_band(ax, x0, x1, y0_left, h_left, y0_right, h_right, color, alpha=0.3):
    n = 50
    t = np.linspace(0, 1, n)
    s = 1 / (1 + np.exp(-10 * (t - 0.5)))
    x = x0 + (x1 - x0) * t
    top = (y0_left + h_left) + ((y0_right + h_right) - (y0_left + h_left)) * s
    bot = y0_left + (y0_right - y0_left) * s
    verts = list(zip(x, top)) + list(zip(x[::-1], bot[::-1]))
    ax.add_patch(Polygon(verts, closed=True, facecolor=color, alpha=alpha, edgecolor="none", zorder=2))


def draw_column(ax, x, counts, colors, labels, width=0.04, total_h=0.75, gap=0.01, show_labels=True, label_side="center"):
    """从下到上堆叠，返回每个类别的 (y_start, height)，顺序与输入一致。"""
    total = sum(counts)
    if total == 0:
        return [(0, 0)] * len(counts)

    positions = []
    current_y = (1.0 - total_h) / 2

    for i, (count, color, label) in enumerate(zip(counts, colors, labels)):
        h = (count / total) * total_h
        rect = FancyBboxPatch((x - width / 2, current_y), width, max(h, 0.001),
                              boxstyle="round,pad=0.002", facecolor=color,
                              edgecolor="white", linewidth=0.6, zorder=3)
        ax.add_patch(rect)
        positions.append((current_y, h))

        if show_labels and h > 0.025:
            if label_side == "left":
                ax.text(x - width / 2 - 0.01, current_y + h / 2,
                        f"{label} ({count})", ha="right", va="center",
                        fontsize=8, color="black")
            elif label_side == "right":
                ax.text(x + width / 2 + 0.01, current_y + h / 2,
                        f"{label} ({count})", ha="left", va="center",
                        fontsize=8, color="black")
            else:
                ax.text(x, current_y + h / 2, f"{label}\n({count})",
                        ha="center", va="center", fontsize=8, color="black")
        current_y += h + gap

    return positions


def load_real_data():
    """Load real data using Hybrid m1.5 CRISPRi four-class labels."""
    ess = set(l.strip() for l in open(f'{BASE}/essential_genes.txt') if l.strip())
    noness = set(l.strip() for l in open(f'{BASE}/non_essential_genes.txt') if l.strip())
    model_data = json.load(open(os.path.join(BASE, "ecGEM_irr_enz_constraint.json")))
    model_gene_ids = {g['id'] for g in model_data['genes']}
    valid_genes = sorted([g for g in list(ess) + list(noness) if g in model_gene_ids])

    # light-aware kdFBA 4-class: read from FBA gene knockout predictions across light gradient
    # CSV columns are flux levels (10-100 mmol/gDW/h), values are KO/WT relative biomass
    fba_csv = os.path.join(BASE, "final", "test", "prism", "heatmap",
                           "fig3b_ecfba_proteome_alloc_heatmap.csv")
    fba_df = pd.read_csv(fba_csv, index_col=0)
    cat_map = {"Constitutively essential": "LIE", "High-light essential": "HLE",
               "Condition-neutral": "LINE", "Low-light essential": "LLE"}
    sigmoid = {gid: cat_map[row['category']]
               for gid, row in fba_df.iterrows()
               if row['category'] in cat_map}

    # Hybrid threshold classes used by the current validation heatmap and
    # FluxStack four-class analysis. AMB rows are excluded from this 4-class view.
    crispri_cats = pd.read_csv(HYBRID_LABEL_CSV, index_col="gene_id")
    crispri = {
        gid: str(row["threshold_class_short"])
        for gid, row in crispri_cats.iterrows()
        if str(row["threshold_class_short"]) in CRISPRI_LABELS
    }

    overlap = sorted(set(sigmoid.keys()) & set(crispri.keys()))
    tnseq = {g: "Essential" if g in ess else "Non-essential" for g in valid_genes}

    return valid_genes, tnseq, sigmoid, crispri, overlap, ess, noness


def main():
    valid_genes, tnseq, sigmoid, crispri, overlap, ess, noness = load_real_data()

    # Counts
    tnseq_counts = [sum(1 for g in valid_genes if g in ess),
                    sum(1 for g in valid_genes if g in noness)]  # [Ess, Non-ess]
    sigmoid_counts = [sum(1 for v in sigmoid.values() if v == l) for l in FOUR_LABELS]
    ov_pred = [sum(1 for g in overlap if sigmoid[g] == l) for l in FOUR_LABELS]
    ov_actual = [sum(1 for g in overlap if crispri[g] == l) for l in CRISPRI_LABELS]
    crispri_counts = [sum(1 for v in crispri.values() if v == l) for l in CRISPRI_LABELS]
    crispri_bin = [sum(1 for v in crispri.values() if v != "LINE"),
                   sum(1 for v in crispri.values() if v == "LINE")]  # [Ess-like, Non-ess-like]

    # Flow matrix: overlap pred -> overlap actual
    flow_matrix = np.zeros((len(FOUR_LABELS), len(CRISPRI_LABELS)), dtype=int)
    for gid in overlap:
        s = FOUR_LABELS.index(sigmoid[gid])
        c = CRISPRI_LABELS.index(crispri[gid])
        flow_matrix[s, c] += 1

    source_rows = []
    for gid in overlap:
        source_rows.append({
            "gene_id": gid,
            "kdFBA_prediction": sigmoid[gid],
            "hybrid_crispri_class": crispri[gid],
            "agreement": sigmoid[gid] == crispri[gid],
        })
    pd.DataFrame(source_rows).to_csv(
        os.path.join(SRC_DIR, "fig3b_prediction_vs_validation.csv"),
        index=False,
    )

    # === Figure ===
    fig, ax = plt.subplots(figsize=(18/2.54, 12/2.54))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1.08)
    ax.axis("off")

    # X positions: 重点拉大 overlap 间距
    # Tn-seq | Sigmoid | --- Overlap Pred --- Overlap Actual --- | CRISPRi | CRISPRi-bin
    xs = [0.06, 0.22, 0.42, 0.62, 0.82, 0.96]
    bw = 0.035

    # Draw columns
    pos_tnseq = draw_column(ax, xs[0], tnseq_counts, BIN_COLORS, BIN_LABELS,
                            width=bw, label_side="left")
    pos_sigmoid = draw_column(ax, xs[1], sigmoid_counts, FOUR_COLORS, FOUR_LABELS,
                              width=bw, label_side="left")
    pos_ov_pred = draw_column(ax, xs[2], ov_pred, FOUR_COLORS, FOUR_LABELS,
                              width=bw * 1.3, label_side="left")
    pos_ov_actual = draw_column(ax, xs[3], ov_actual, CRISPRI_COLORS, CRISPRI_LABELS,
                                width=bw * 1.3, label_side="right")
    pos_crispri = draw_column(ax, xs[4], crispri_counts, CRISPRI_COLORS, CRISPRI_LABELS,
                              width=bw, label_side="right")
    pos_cbin = draw_column(ax, xs[5], crispri_bin, BIN_COLORS, BIN_LABELS,
                           width=bw, label_side="right")

    # === Core flow: Overlap Pred → Overlap Actual (最重要的对比) ===
    total_ov = len(overlap)
    pre_offsets = [0.0] * 4
    act_offsets = [0.0] * len(CRISPRI_LABELS)
    for i in range(len(FOUR_LABELS)):
        for j in range(len(CRISPRI_LABELS)):
            n = flow_matrix[i, j]
            if n == 0:
                continue
            h = (n / total_ov) * 0.75
            y_pre = pos_ov_pred[i][0] + pre_offsets[i]
            y_act = pos_ov_actual[j][0] + act_offsets[j]
            color = FOUR_COLORS[i] if i == j else C_GREY
            alpha = 0.55 if i == j else 0.18
            draw_sigmoid_band(ax, xs[2] + bw * 0.7, xs[3] - bw * 0.7,
                              y_pre, h, y_act, h, color, alpha)
            pre_offsets[i] += h
            act_offsets[j] += h

    # === Background flows (lighter, less important) ===
    # Tn-seq → Sigmoid (diagonal-ish)
    total_tn = sum(tnseq_counts)
    total_sig = sum(sigmoid_counts)
    tn_offsets = [0.0, 0.0]
    sig_offsets = [0.0] * 4
    # Restrict to genes that have BOTH a Tn-seq classification AND an FBA prediction.
    # The overlay-diel CSV covers 323 CRISPRi-labeled genes; some valid_genes
    # from the old essential/non_essential_genes.txt are not in that set.
    flow_genes = [g for g in valid_genes if g in sigmoid]
    flow_tn_sig = np.zeros((2, 4), dtype=int)
    for gid in flow_genes:
        b = 0 if tnseq[gid] == "Essential" else 1
        f = FOUR_LABELS.index(sigmoid[gid])
        flow_tn_sig[b, f] += 1

    tn_off = [0.0, 0.0]
    sig_off = [0.0] * 4
    for i in range(2):
        for j in range(4):
            n = flow_tn_sig[i, j]
            if n == 0: continue
            h_l = (n / total_tn) * 0.75
            h_r = (n / total_sig) * 0.75
            y_l = pos_tnseq[i][0] + tn_off[i]
            y_r = pos_sigmoid[j][0] + sig_off[j]
            draw_sigmoid_band(ax, xs[0] + bw / 2, xs[1] - bw / 2,
                              y_l, h_l, y_r, h_r, FOUR_COLORS[j], alpha=0.25)
            tn_off[i] += h_l
            sig_off[j] += h_r

    # Sigmoid → Overlap Pred (filtering, diagonal)
    for i in range(4):
        if ov_pred[i] == 0: continue
        h_l = (ov_pred[i] / total_sig) * 0.75
        h_r = (ov_pred[i] / total_ov) * 0.75
        draw_sigmoid_band(ax, xs[1] + bw / 2, xs[2] - bw * 0.7,
                          pos_sigmoid[i][0], h_l, pos_ov_pred[i][0], h_r,
                          FOUR_COLORS[i], alpha=0.25)

    # Overlap Actual → CRISPRi (filtering, diagonal)
    total_cri = sum(crispri_counts)
    for i in range(len(CRISPRI_LABELS)):
        if ov_actual[i] == 0: continue
        h_l = (ov_actual[i] / total_ov) * 0.75
        h_r = (ov_actual[i] / total_cri) * 0.75
        draw_sigmoid_band(ax, xs[3] + bw * 0.7, xs[4] - bw / 2,
                          pos_ov_actual[i][0], h_l, pos_crispri[i][0], h_r,
                          CRISPRI_COLORS[i], alpha=0.25)

    # CRISPRi 4-class → binary
    total_cbin = sum(crispri_bin)
    cri_off = [0.0] * len(CRISPRI_LABELS)
    bin_off = [0.0, 0.0]
    for i, label in enumerate(CRISPRI_LABELS):
        j = 1 if label == "LINE" else 0
        n = crispri_counts[i]
        if n == 0: continue
        h_l = (n / total_cri) * 0.75
        h_r = (n / total_cbin) * 0.75
        y_l = pos_crispri[i][0] + cri_off[i]
        y_r = pos_cbin[j][0] + bin_off[j]
        draw_sigmoid_band(ax, xs[4] + bw / 2, xs[5] - bw / 2,
                          y_l, h_l, y_r, h_r, CRISPRI_COLORS[i], alpha=0.25)
        cri_off[i] += h_l
        bin_off[j] += h_r

    # === Headers ===
    headers = [
        (xs[0], "Tn-seq\n(binary)", f"n={sum(tnseq_counts)}"),
        (xs[1], "light-aware\nkdFBA", f"n={sum(sigmoid_counts)}"),
        (xs[2], "Overlap\n(Simulated)", f"n={total_ov}"),
        (xs[3], "Overlap\n(Experimental)", f"n={total_ov}"),
        (xs[4], "CRISPRi\n(4-class)", f"n={sum(crispri_counts)}"),
        (xs[5], "CRISPRi\n(binary)", f"n={total_cbin}"),
    ]
    for x, title, subtitle in headers:
        ax.text(x, 0.97, title, ha="center", va="bottom", fontsize=8, color="black")
        ax.text(x, 0.93, subtitle, ha="center", va="bottom", fontsize=8, color="black")

    # Highlight the overlap comparison zone
    ax.axvspan(xs[2] - 0.06, xs[3] + 0.06, alpha=0.04, color="#F0B27A", zorder=0)
    ax.text((xs[2] + xs[3]) / 2, 1.04, f"Model-experiment overlap ({total_ov} genes)",
            ha="center", fontsize=8, color="black")

    stat_total = len(overlap)
    stat_pred = ov_pred
    stat_actual = ov_actual
    chi2, p_val = stats.chisquare(stat_pred, f_exp=stat_actual)
    tvd = 0.5 * sum(abs(a / stat_total - b / stat_total) for a, b in zip(stat_pred, stat_actual))
    ax.text((xs[2] + xs[3]) / 2, 0.06,
            f"TVD = {tvd:.3f} | $\\chi^2$ p = {p_val:.3f}",
            ha="center", fontsize=8, color="black",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#D5D8DC"))

    # Title
    fig.suptitle("Multi-stage data flow: Tn-seq → light-aware kdFBA → Model-experiment overlap ← CRISPRi 4-class ← CRISPRi binary",
                 fontsize=8, y=0.98, color="black")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig3b_prediction_vs_validation.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3b_prediction_vs_validation.pdf / .png")


if __name__ == "__main__":
    main()
