#!/usr/bin/env python3
"""Export hybrid CRISPRi labels in the format expected by FluxStack scripts."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE = Path("/home/huangjiesheng/flux_sampling")
IN_CSV = BASE / "Synechocystis sp/yao2020_crispri/hybrid_threshold_m1p5_ecgem_labels.csv"
OUT_CSV = BASE / "Synechocystis sp/yao2020_crispri/hybrid_threshold_m1p5_fluxstack_labels.csv"
SUMMARY_CSV = BASE / "Synechocystis sp/yao2020_crispri/hybrid_threshold_m1p5_fluxstack_label_summary.csv"

CLASS_ORDER = ["LIE", "LLE", "HLE", "LINE"]
SHORT_TO_LONG = {
    "LIE": "Light-independent essential",
    "LLE": "Low-light essential",
    "HLE": "High-light essential",
    "LINE": "Light-independent non-essential",
}


def main() -> None:
    df = pd.read_csv(IN_CSV)
    labels = df[df["threshold_m1p5_label"].isin(CLASS_ORDER)].copy()
    labels["threshold_class_short"] = labels["threshold_m1p5_label"]
    labels["category_short"] = labels["threshold_m1p5_label"]
    labels["threshold_class_long"] = labels["threshold_class_short"].map(SHORT_TO_LONG)

    cols = [
        "gene_id",
        "refseq_old_locus_tag",
        "old_locus_tag",
        "threshold_class_short",
        "category_short",
        "threshold_class_long",
        "threshold_label_source",
        "plot_low_fitness",
        "plot_high_fitness",
        "plot_low_source_condition",
        "plot_high_source_condition",
        "threshold_LL_state",
        "threshold_HL_state",
        "threshold_pattern_raw_LL_to_HL",
        "plot_delta_high_minus_low",
        "plot_mean_fitness",
        "plot_absmax_fitness",
    ]
    labels = labels[[c for c in cols if c in labels.columns]].copy()
    labels["threshold_class_short"] = pd.Categorical(
        labels["threshold_class_short"], categories=CLASS_ORDER, ordered=True
    )
    labels = labels.sort_values(["threshold_class_short", "gene_id"]).reset_index(drop=True)
    labels["threshold_class_short"] = labels["threshold_class_short"].astype(str)
    labels["category_short"] = labels["threshold_class_short"]

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(OUT_CSV, index=False)

    summary = (
        labels.groupby(["threshold_class_short", "threshold_label_source"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
    )
    summary.to_csv(SUMMARY_CSV, index=False)

    print(f"[save] {OUT_CSV}")
    print(f"[save] {SUMMARY_CSV}")
    print(labels["threshold_class_short"].value_counts().reindex(CLASS_ORDER).to_string())


if __name__ == "__main__":
    main()
