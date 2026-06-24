"""
Build genome-scale ecGEM labels using 2023 CRISPRi as high-confidence anchors
and Yao 2020 CRISPRi as the expanded network-scale label source.

Priority:
  1. If a gene has a 2023 Fig. 3B class, use that as final_hybrid_label.
  2. Otherwise, if Yao 2020 has both L100/L300 mean fitness, use F < -2.0
     to assign LIE/HLE/LLE/LINE.
  3. Otherwise, keep the gene as UNLABELED.
"""
import os
import numpy as np
import pandas as pd

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
YAO_DIR = os.path.join(BASE, "yao2020_crispri")

ECGEM_ALL = os.path.join(YAO_DIR, "yao2020_ecgem_all_genes_with_yao_labels.csv")
MIAO_2023 = os.path.join(BASE, "figures", "source_data", "fig3b_essentiality_heatmap.csv")

OUT_LABELS = os.path.join(YAO_DIR, "hybrid_2023_primary_2020_expanded_ecgem_labels.csv")
OUT_SUMMARY = os.path.join(YAO_DIR, "hybrid_2023_primary_2020_expanded_ecgem_summary.csv")
OUT_CROSSTAB = os.path.join(YAO_DIR, "hybrid_2023_primary_2020_expanded_overlap_crosstab.csv")

F_CUTOFF = -2.0

MIAO_TO_SHORT = {
    "Constitutively essential": "LIE",
    "High-light essential": "HLE",
    "Low-light essential": "LLE",
    "Condition-neutral": "LINE",
}

LABEL_ORDER = ["LIE", "HLE", "LLE", "LINE", "UNLABELED"]


def classify_yao_f2(row):
    f100 = row.get("fitness_L100_mean")
    f300 = row.get("fitness_L300_mean")
    if pd.isna(f100) or pd.isna(f300):
        return "MISSING"
    e100 = f100 < F_CUTOFF
    e300 = f300 < F_CUTOFF
    if e100 and e300:
        return "LIE"
    if e100 and not e300:
        return "LLE"
    if not e100 and e300:
        return "HLE"
    return "LINE"


def main():
    ecgem = pd.read_csv(ECGEM_ALL)
    miao = pd.read_csv(MIAO_2023)

    miao_map = (
        miao[["gene_id", "dynamic_category"]]
        .drop_duplicates("gene_id")
        .assign(label_2023=lambda d: d["dynamic_category"].map(MIAO_TO_SHORT))
    )

    df = ecgem.merge(miao_map, on="gene_id", how="left")
    for col in ["fitness_L100_mean", "fitness_L300_mean"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["label_2020_F2"] = df.apply(classify_yao_f2, axis=1)
    df["has_2023_label"] = df["label_2023"].isin(["LIE", "HLE", "LLE", "LINE"])
    df["has_2020_F2_label"] = df["label_2020_F2"].isin(["LIE", "HLE", "LLE", "LINE"])

    df["final_hybrid_label"] = np.where(
        df["has_2023_label"],
        df["label_2023"],
        np.where(df["has_2020_F2_label"], df["label_2020_F2"], "UNLABELED"),
    )
    df["final_label_source"] = np.where(
        df["has_2023_label"],
        "2023_primary",
        np.where(df["has_2020_F2_label"], "2020_expanded_F2", "unlabeled_no_valid_2020"),
    )
    df["final_label_confidence"] = np.where(
        df["has_2023_label"],
        "high_2023",
        np.where(df["has_2020_F2_label"], "medium_2020", "unlabeled"),
    )

    df.to_csv(OUT_LABELS, index=False)

    summary_rows = []
    total = len(df)
    labeled = int(df["final_hybrid_label"].ne("UNLABELED").sum())
    for label in LABEL_ORDER:
        sub = df[df["final_hybrid_label"] == label]
        row = {
            "final_hybrid_label": label,
            "n": len(sub),
            "pct_of_ecgem_816": 100 * len(sub) / total,
            "pct_of_labeled": 100 * len(sub) / labeled if label != "UNLABELED" and labeled else np.nan,
            "n_from_2023_primary": int((sub["final_label_source"] == "2023_primary").sum()),
            "n_from_2020_expanded_F2": int((sub["final_label_source"] == "2020_expanded_F2").sum()),
            "n_unlabeled": int((sub["final_label_source"] == "unlabeled_no_valid_2020").sum()),
        }
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_SUMMARY, index=False)

    overlap = df[df["has_2023_label"] & df["has_2020_F2_label"]].copy()
    crosstab = pd.crosstab(overlap["label_2023"], overlap["label_2020_F2"]).reindex(
        index=["LIE", "HLE", "LLE", "LINE"],
        columns=["LIE", "HLE", "LLE", "LINE"],
        fill_value=0,
    )
    crosstab.to_csv(OUT_CROSSTAB)

    print(f"Saved {OUT_LABELS}")
    print(f"Saved {OUT_SUMMARY}")
    print(f"Saved {OUT_CROSSTAB}")
    print("\nFinal hybrid counts:")
    print(summary.to_string(index=False, formatters={
        "pct_of_ecgem_816": "{:.2f}".format,
        "pct_of_labeled": "{:.2f}".format,
    }))
    print("\nOverlap 2023 x 2020 F2 labels:")
    print(crosstab.to_string())
    print("\nCoverage:")
    print({
        "ecgem_total": total,
        "has_2023_label": int(df["has_2023_label"].sum()),
        "has_2020_F2_label": int(df["has_2020_F2_label"].sum()),
        "final_labeled": labeled,
        "unlabeled": int(df["final_hybrid_label"].eq("UNLABELED").sum()),
    })


if __name__ == "__main__":
    main()
