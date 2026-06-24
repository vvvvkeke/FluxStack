#!/usr/bin/env python3
"""Export Supplementary Table S2: Hybrid CRISPRi labels."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

BASE = Path("/home/huangjiesheng/flux_sampling/Synechocystis sp")
YAO_DIR = BASE / "yao2020_crispri"
OUT_DIR = BASE / "figures" / "source_data"
SRC = YAO_DIR / "hybrid_threshold_m1p5_ecgem_labels.csv"
CSV_OUT = OUT_DIR / "supplementary_table_s2_hybrid_crispri_labels.csv"
SUMMARY_OUT = OUT_DIR / "supplementary_table_s2_hybrid_crispri_label_summary.csv"
XLSX_OUT = OUT_DIR / "Supplementary Table S2 Hybrid CRISPRi labels.xlsx"

CLASS_LONG = {
    "LIE": "Light-independent essential",
    "LLE": "Low-light essential",
    "HLE": "High-light essential",
    "LINE": "Light-independent non-essential",
    "AMB": "Borderline / ambiguous",
    "UNLABELED": "Unlabeled",
}
SOURCE_LONG = {
    "2023_LL_HL": "2023 CRISPRi HC/LL and HC/HL evidence",
    "2020_L100_L300": "Yao 2020 pooled CRISPRi L100 and L300 evidence",
    "unlabeled_no_low_high": "No paired low/high-light evidence available",
}
ORDER = ["LIE", "LLE", "HLE", "LINE", "AMB", "UNLABELED"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SRC)
    cols = [
        "gene_id", "model_gene_name", "refseq_locus_tag", "refseq_old_locus_tag",
        "old_locus_tag", "refseq_name", "in_ecgem", "threshold_m1p5_label",
        "threshold_label_source", "plot_low_source_condition", "plot_high_source_condition",
        "plot_low_fitness", "plot_high_fitness", "plot_delta_high_minus_low",
        "plot_mean_fitness", "plot_absmax_fitness", "threshold_LL_state",
        "threshold_HL_state", "threshold_pattern_raw_LL_to_HL", "fitness_HC, LL",
        "fitness_HC, HL", "fitness_HC, IL", "fitness_L100_mean", "fitness_L300_mean",
        "n_sgrna_quantified", "n_valid_L100", "n_valid_L300", "label_two_sgRNA",
        "label_long", "dynamic_category",
    ]
    cols = [c for c in cols if c in df.columns]
    s2 = df[cols].copy()
    s2.insert(0, "supplementary_table", "S2")
    s2.insert(1, "table_description", "Hybrid CRISPRi LL/HL threshold labels for Synechocystis sp. PCC 6803 ecGEM genes")
    s2["threshold_m1p5_label_long"] = s2["threshold_m1p5_label"].map(CLASS_LONG).fillna(s2["threshold_m1p5_label"])
    s2["threshold_label_source_description"] = s2["threshold_label_source"].map(SOURCE_LONG).fillna(s2["threshold_label_source"])
    s2["included_in_four_class_model_evaluation"] = s2["threshold_m1p5_label"].isin(["LIE", "LLE", "HLE", "LINE"])
    s2["retained_in_validation_heatmap"] = s2["threshold_m1p5_label"].isin(["LIE", "LLE", "HLE", "LINE", "AMB"])
    s2["defect_cutoff"] = -2.5
    s2["survive_cutoff"] = -1.5
    s2["label_rule_note"] = "D: fitness < -2.5; B: -2.5 <= fitness < -1.5; S: fitness >= -1.5; labels assigned from LL-to-HL D/B/S pattern."
    s2["_order"] = s2["threshold_m1p5_label"].map({c: i for i, c in enumerate(ORDER)}).fillna(99)
    s2 = s2.sort_values(["_order", "threshold_label_source", "gene_id"]).drop(columns="_order").reset_index(drop=True)

    summary = df.groupby(["threshold_m1p5_label", "threshold_label_source"], dropna=False).size().reset_index(name="n_genes")
    summary["threshold_m1p5_label"] = pd.Categorical(summary["threshold_m1p5_label"], categories=ORDER, ordered=True)
    summary = summary.sort_values(["threshold_m1p5_label", "threshold_label_source"]).reset_index(drop=True)
    summary.insert(0, "supplementary_table", "S2")
    summary["threshold_m1p5_label_long"] = summary["threshold_m1p5_label"].astype(str).map(CLASS_LONG)
    summary["threshold_label_source_description"] = summary["threshold_label_source"].map(SOURCE_LONG).fillna(summary["threshold_label_source"])

    overall = df["threshold_m1p5_label"].value_counts().reindex(ORDER).fillna(0).astype(int).reset_index()
    overall.columns = ["threshold_m1p5_label", "n_genes"]
    overall.insert(0, "supplementary_table", "S2")
    overall["threshold_m1p5_label_long"] = overall["threshold_m1p5_label"].map(CLASS_LONG)
    overall["included_in_four_class_model_evaluation"] = overall["threshold_m1p5_label"].isin(["LIE", "LLE", "HLE", "LINE"])
    overall["retained_in_validation_heatmap"] = overall["threshold_m1p5_label"].isin(["LIE", "LLE", "HLE", "LINE", "AMB"])

    s2.to_csv(CSV_OUT, index=False)
    summary.to_csv(SUMMARY_OUT, index=False)
    with pd.ExcelWriter(XLSX_OUT, engine="openpyxl") as writer:
        s2.to_excel(writer, sheet_name="Hybrid_CRISPRi_labels", index=False)
        overall.to_excel(writer, sheet_name="Class_summary", index=False)
        summary.to_excel(writer, sheet_name="Class_by_source", index=False)
        pd.DataFrame({
            "field": ["purpose", "label_source_priority", "D_state", "B_state", "S_state", "four_class_model_evaluation", "validation_heatmap", "source_file"],
            "description": [
                "Hybrid CRISPRi LL/HL threshold labels for Synechocystis sp. PCC 6803 ecGEM genes.",
                "2023 HC/LL and HC/HL evidence is used when available; otherwise Yao 2020 L100 and L300 evidence is used.",
                "fitness < -2.5",
                "-2.5 <= fitness < -1.5",
                "fitness >= -1.5",
                "Uses LIE, LLE, HLE, and LINE only.",
                "Retains LIE, LLE, HLE, LINE, and AMB; UNLABELED genes are not plotted.",
                str(SRC),
            ],
        }).to_excel(writer, sheet_name="README", index=False)
    print(CSV_OUT)
    print(XLSX_OUT)
    print(SUMMARY_OUT)


if __name__ == "__main__":
    main()
