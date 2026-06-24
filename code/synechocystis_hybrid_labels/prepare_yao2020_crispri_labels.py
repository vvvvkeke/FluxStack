#!/usr/bin/env python3
"""Prepare Yao et al. 2020 Synechocystis CRISPRi light labels.

This script uses the downloaded Nature Communications supplementary files and
maps the paper's old Synechocystis locus tags (sll/slr/ssl/...) to the RefSeq
locus tags used by the local ecGEM model (SGL_RS...).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


BASE = Path("/home/huangjiesheng/flux_sampling/Synechocystis sp/yao2020_crispri")
PROJECT = BASE.parent
SOURCE_XLSX = BASE / "41467_2020_15491_MOESM12_Source_Data.xlsx"
CONDITION_CSV = BASE / "41467_2020_15491_MOESM7_Supplementary_Data_3.csv"
SUPP5_XLSX = BASE / "41467_2020_15491_MOESM9_Supplementary_Data_5.xlsx"
LIBRARY_TXT = BASE / "41467_2020_15491_MOESM5_Supplementary_Data_1.txt"
ECGEM_JSON = PROJECT / "ecGEM_irr_enz_constraint.json"

LIGHT_SHEET = "Fig 2,3a, Suppl Fig 3,4,7,9,11"
CONDITIONS = ("L100", "L300")
DEFAULT_F_CUTOFF = -0.5
MIN_SUPPORT_SGRNA = 2
DELTA_CUTOFF = 3.0
SENSITIVITY_CUTOFFS = (-0.25, -0.5, -0.75, -1.0, -1.5, -2.0, -2.5, -3.0)

CLASS_NAMES = {
    "LIE": "Light-independent depleted",
    "LLE": "Low-light depleted",
    "HLE": "High-light depleted",
    "LINE": "Light-condition neutral",
    "AMB": "Ambiguous or low support",
}


DOWNLOADS = [
    (
        "s41467-020-15491-7.pdf",
        "https://www.nature.com/articles/s41467-020-15491-7.pdf",
        "Article PDF",
    ),
    (
        "s41467-020-15491-7.html",
        "https://www.nature.com/articles/s41467-020-15491-7",
        "Article HTML landing page",
    ),
    (
        "41467_2020_15491_MOESM1_Supplementary_Information.pdf",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-020-15491-7/MediaObjects/41467_2020_15491_MOESM1_ESM.pdf",
        "Supplementary Information",
    ),
    (
        "41467_2020_15491_MOESM4_Additional_File_Description.docx",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-020-15491-7/MediaObjects/41467_2020_15491_MOESM4_ESM.docx",
        "Description of additional supplementary files",
    ),
    (
        "41467_2020_15491_MOESM5_Supplementary_Data_1.txt",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-020-15491-7/MediaObjects/41467_2020_15491_MOESM5_ESM.txt",
        "Supplementary Data 1: sgRNA library sequences",
    ),
    (
        "41467_2020_15491_MOESM6_Supplementary_Data_2.txt",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-020-15491-7/MediaObjects/41467_2020_15491_MOESM6_ESM.txt",
        "Supplementary Data 2: ncRNA sequences",
    ),
    (
        "41467_2020_15491_MOESM7_Supplementary_Data_3.csv",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-020-15491-7/MediaObjects/41467_2020_15491_MOESM7_ESM.csv",
        "Supplementary Data 3: growth conditions",
    ),
    (
        "41467_2020_15491_MOESM8_Supplementary_Data_4.xlsx",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-020-15491-7/MediaObjects/41467_2020_15491_MOESM8_ESM.xlsx",
        "Supplementary Data 4: lactate droplet screen enrichment",
    ),
    (
        "41467_2020_15491_MOESM9_Supplementary_Data_5.xlsx",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-020-15491-7/MediaObjects/41467_2020_15491_MOESM9_ESM.xlsx",
        "Supplementary Data 5: L300 gene fitness versus FBA essentiality",
    ),
    (
        "41467_2020_15491_MOESM10_Supplementary_Data_6.xlsx",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-020-15491-7/MediaObjects/41467_2020_15491_MOESM10_ESM.xlsx",
        "Supplementary Data 6: PCC 7942 ortholog essentiality comparison",
    ),
    (
        "41467_2020_15491_MOESM11_Supplementary_Data_7.xlsx",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-020-15491-7/MediaObjects/41467_2020_15491_MOESM11_ESM.xlsx",
        "Supplementary Data 7: primers",
    ),
    (
        "41467_2020_15491_MOESM12_Source_Data.xlsx",
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-020-15491-7/MediaObjects/41467_2020_15491_MOESM12_ESM.xlsx",
        "Source data workbook",
    ),
]


def norm_locus(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    return text.lower()


def parse_library(path: Path) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            parts = line[1:].split("|")
            current = {
                "target_old_locus_tag": parts[0] if len(parts) > 0 else np.nan,
                "target_position_in_orf": pd.to_numeric(parts[1], errors="coerce") if len(parts) > 1 else np.nan,
                "n_offtargets": pd.to_numeric(parts[2], errors="coerce") if len(parts) > 2 else np.nan,
            }
            records.append(current)
        elif current is not None:
            current["sgrna_cloning_sequence"] = line
    out = pd.DataFrame(records)
    out["old_locus_norm"] = out["target_old_locus_tag"].map(norm_locus)
    return out


def build_ecgem_mapping(path: Path) -> pd.DataFrame:
    data = json.loads(path.read_text())
    rows: list[dict[str, Any]] = []
    for gene in data.get("genes", []):
        ann = gene.get("annotation", {}) or {}
        rows.append(
            {
                "gene_id": gene.get("id"),
                "model_gene_name": gene.get("name"),
                "refseq_locus_tag": ann.get("refseq_locus_tag"),
                "refseq_old_locus_tag": ann.get("refseq_old_locus_tag"),
                "refseq_name": ann.get("refseq_name"),
                "refseq_orf_id": ann.get("refseq_orf_id"),
                "ncbigi": ann.get("ncbigi"),
            }
        )
    mapping = pd.DataFrame(rows)
    mapping["old_locus_norm"] = mapping["refseq_old_locus_tag"].map(norm_locus)
    counts = mapping.dropna(subset=["old_locus_norm"]).groupby("old_locus_norm")["gene_id"].nunique()
    mapping["n_model_genes_for_old_locus"] = mapping["old_locus_norm"].map(counts).fillna(0).astype(int)
    return mapping


def unique_ecgem_mapping(mapping: pd.DataFrame) -> pd.DataFrame:
    mapped = mapping.dropna(subset=["old_locus_norm"]).copy()
    mapped = mapped.sort_values(["old_locus_norm", "gene_id"])
    return mapped.drop_duplicates("old_locus_norm", keep="first")


def read_sgrna_light_fitness() -> pd.DataFrame:
    usecols = ["sgRNA", "locus", "condition", "induction", "fitness_score"]
    raw = pd.read_excel(SOURCE_XLSX, sheet_name=LIGHT_SHEET, header=2, usecols=usecols)
    light = raw[(raw["condition"].isin(CONDITIONS)) & (raw["induction"].eq("i"))].copy()
    light = light[["sgRNA", "locus", "condition", "fitness_score"]].drop_duplicates()
    wide = light.pivot(index=["locus", "sgRNA"], columns="condition", values="fitness_score").reset_index()
    wide = wide.rename(columns={"locus": "old_locus_tag", "L100": "fitness_L100", "L300": "fitness_L300"})
    wide["old_locus_norm"] = wide["old_locus_tag"].map(norm_locus)
    sgrna_parts = wide["sgRNA"].astype(str).str.rsplit("_", n=1, expand=True)
    wide["sgrna_short"] = sgrna_parts[0]
    wide["sgrna_index_or_position"] = pd.to_numeric(sgrna_parts[1], errors="coerce")
    wide["delta_L300_minus_L100"] = wide["fitness_L300"] - wide["fitness_L100"]
    wide["is_depleted_L100_F0p5"] = wide["fitness_L100"] <= DEFAULT_F_CUTOFF
    wide["is_depleted_L300_F0p5"] = wide["fitness_L300"] <= DEFAULT_F_CUTOFF
    wide["delta3_sgrna_state"] = np.select(
        [
            wide["delta_L300_minus_L100"] <= -DELTA_CUTOFF,
            wide["delta_L300_minus_L100"] >= DELTA_CUTOFF,
        ],
        ["HLE", "LLE"],
        default="LINE",
    )
    cols = [
        "old_locus_tag",
        "old_locus_norm",
        "sgRNA",
        "sgrna_short",
        "sgrna_index_or_position",
        "fitness_L100",
        "fitness_L300",
        "delta_L300_minus_L100",
        "is_depleted_L100_F0p5",
        "is_depleted_L300_F0p5",
        "delta3_sgrna_state",
    ]
    return wide[cols].sort_values(["old_locus_tag", "sgRNA"])


def condition_state(n_valid: int, n_depleted: int) -> str:
    if n_valid < MIN_SUPPORT_SGRNA:
        return "B"
    if n_depleted >= MIN_SUPPORT_SGRNA:
        return "D"
    if n_depleted == 0:
        return "S"
    return "B"


def state_label(low_state: str, high_state: str) -> str:
    mapping = {
        ("D", "D"): "LIE",
        ("D", "S"): "LLE",
        ("S", "D"): "HLE",
        ("S", "S"): "LINE",
    }
    return mapping.get((low_state, high_state), "AMB")


def delta_label(n_hle: int, n_lle: int) -> str:
    if n_hle >= MIN_SUPPORT_SGRNA and n_lle >= MIN_SUPPORT_SGRNA:
        return "AMB"
    if n_hle >= MIN_SUPPORT_SGRNA:
        return "HLE"
    if n_lle >= MIN_SUPPORT_SGRNA:
        return "LLE"
    return "LINE"


def aggregate_gene_fitness(sgrna: pd.DataFrame, f_cutoff: float) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    labeled_sgrna = sgrna.dropna(subset=["old_locus_tag"]).copy()
    for locus, sub in labeled_sgrna.groupby("old_locus_tag", sort=True, dropna=False):
        n_valid_l100 = int(sub["fitness_L100"].notna().sum())
        n_valid_l300 = int(sub["fitness_L300"].notna().sum())
        n_depleted_l100 = int((sub["fitness_L100"] <= f_cutoff).sum())
        n_depleted_l300 = int((sub["fitness_L300"] <= f_cutoff).sum())
        n_delta_hle = int((sub["delta_L300_minus_L100"] <= -DELTA_CUTOFF).sum())
        n_delta_lle = int((sub["delta_L300_minus_L100"] >= DELTA_CUTOFF).sum())
        l100_state = condition_state(n_valid_l100, n_depleted_l100)
        l300_state = condition_state(n_valid_l300, n_depleted_l300)
        label = state_label(l100_state, l300_state)
        f100 = sub["fitness_L100"].dropna()
        f300 = sub["fitness_L300"].dropna()
        delta = sub["delta_L300_minus_L100"].dropna()
        records.append(
            {
                "old_locus_tag": locus,
                "old_locus_norm": norm_locus(locus),
                "n_sgrna_quantified": int(sub["sgRNA"].nunique()),
                "n_valid_L100": n_valid_l100,
                "n_valid_L300": n_valid_l300,
                "fitness_L100_mean": f100.mean() if not f100.empty else np.nan,
                "fitness_L100_median": f100.median() if not f100.empty else np.nan,
                "fitness_L100_min": f100.min() if not f100.empty else np.nan,
                "fitness_L100_max": f100.max() if not f100.empty else np.nan,
                "fitness_L300_mean": f300.mean() if not f300.empty else np.nan,
                "fitness_L300_median": f300.median() if not f300.empty else np.nan,
                "fitness_L300_min": f300.min() if not f300.empty else np.nan,
                "fitness_L300_max": f300.max() if not f300.empty else np.nan,
                "delta_L300_minus_L100_mean": delta.mean() if not delta.empty else np.nan,
                "delta_L300_minus_L100_median": delta.median() if not delta.empty else np.nan,
                "delta_L300_minus_L100_min": delta.min() if not delta.empty else np.nan,
                "delta_L300_minus_L100_max": delta.max() if not delta.empty else np.nan,
                "fitness_cutoff": f_cutoff,
                "n_depleted_L100": n_depleted_l100,
                "n_depleted_L300": n_depleted_l300,
                "L100_state": l100_state,
                "L300_state": l300_state,
                "label_F0p5_two_sgRNA": label if f_cutoff == DEFAULT_F_CUTOFF else np.nan,
                "label_two_sgRNA": label,
                "label_long": CLASS_NAMES[label],
                "is_high_confidence_four_class": label != "AMB",
                "delta_cutoff": DELTA_CUTOFF,
                "n_delta_HLE_sgRNA": n_delta_hle,
                "n_delta_LLE_sgRNA": n_delta_lle,
                "label_delta3_paperlike": delta_label(n_delta_hle, n_delta_lle),
            }
        )
    return pd.DataFrame(records)


def read_supplementary_data5() -> pd.DataFrame:
    supp = pd.read_excel(SUPP5_XLSX)
    supp = supp.rename(
        columns={
            "locus": "old_locus_tag",
            "NCBI ID": "paper_ncbi_id",
            "#sgRNA in library": "paper_n_sgrna_in_library",
            "#sgRNA identified in data": "paper_n_sgrna_identified",
            "essential according to L300 data": "paper_L300_depleted_sgrna_count",
        }
    )
    keep = [
        "old_locus_tag",
        "paper_ncbi_id",
        "paper_n_sgrna_in_library",
        "paper_n_sgrna_identified",
        "paper_L300_depleted_sgrna_count",
    ]
    supp = supp[keep].dropna(subset=["old_locus_tag"])
    supp["old_locus_norm"] = supp["old_locus_tag"].map(norm_locus)
    supp["paper_L300_depleted_sgrna_count"] = pd.to_numeric(
        supp["paper_L300_depleted_sgrna_count"], errors="coerce"
    )
    supp["paper_L300_any_depleted"] = supp["paper_L300_depleted_sgrna_count"] >= 1
    supp["paper_L300_both_depleted"] = supp["paper_L300_depleted_sgrna_count"] >= 2
    return supp.drop_duplicates("old_locus_norm")


def attach_mapping(gene: pd.DataFrame, ecgem: pd.DataFrame, supp5: pd.DataFrame) -> pd.DataFrame:
    mapped = gene.merge(unique_ecgem_mapping(ecgem), on="old_locus_norm", how="left")
    mapped = mapped.merge(
        supp5.drop(columns=["old_locus_tag"], errors="ignore"),
        on="old_locus_norm",
        how="left",
    )
    mapped["in_ecgem"] = mapped["gene_id"].notna()
    mapped["old_locus_matches_refseq_old_locus_tag"] = (
        mapped["old_locus_norm"] == mapped["refseq_old_locus_tag"].map(norm_locus)
    )
    ordered_front = [
        "old_locus_tag",
        "gene_id",
        "model_gene_name",
        "refseq_locus_tag",
        "refseq_old_locus_tag",
        "refseq_name",
        "in_ecgem",
        "old_locus_matches_refseq_old_locus_tag",
    ]
    rest = [c for c in mapped.columns if c not in ordered_front]
    return mapped[ordered_front + rest].sort_values(["in_ecgem", "old_locus_tag"], ascending=[False, True])


def threshold_sensitivity(sgrna: pd.DataFrame, supp5: pd.DataFrame, ecgem_norms: set[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cutoff in SENSITIVITY_CUTOFFS:
        gene = aggregate_gene_fitness(sgrna, cutoff)
        for scope_name, scope_df in [
            ("all_yao_orfs", gene),
            ("ecgem_overlap", gene[gene["old_locus_norm"].isin(ecgem_norms)]),
        ]:
            counts = scope_df["label_two_sgRNA"].value_counts().to_dict()
            rows.append(
                {
                    "scope": scope_name,
                    "fitness_cutoff": cutoff,
                    "n_genes": int(len(scope_df)),
                    "LIE": int(counts.get("LIE", 0)),
                    "LLE": int(counts.get("LLE", 0)),
                    "HLE": int(counts.get("HLE", 0)),
                    "LINE": int(counts.get("LINE", 0)),
                    "AMB": int(counts.get("AMB", 0)),
                    "high_confidence_four_class_total": int((scope_df["label_two_sgRNA"] != "AMB").sum()),
                }
            )
        pred = gene[["old_locus_norm", "n_depleted_L300"]].copy()
        comp = supp5.dropna(subset=["paper_L300_depleted_sgrna_count"]).merge(
            pred, on="old_locus_norm", how="inner"
        )
        if not comp.empty:
            predicted = comp["n_depleted_L300"].clip(upper=2).astype(int)
            observed = comp["paper_L300_depleted_sgrna_count"].astype(int)
            rows.append(
                {
                    "scope": "supp_data5_L300_count_comparison",
                    "fitness_cutoff": cutoff,
                    "n_genes": int(len(comp)),
                    "LIE": np.nan,
                    "LLE": np.nan,
                    "HLE": np.nan,
                    "LINE": np.nan,
                    "AMB": np.nan,
                    "high_confidence_four_class_total": np.nan,
                    "paper_L300_count_accuracy": float((predicted == observed).mean()),
                    "paper_L300_count_MAE": float((predicted - observed).abs().mean()),
                }
            )
    return pd.DataFrame(rows)


def label_summary(mapped: pd.DataFrame, ecgem: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    scopes = {
        "all_yao_orfs": mapped,
        "ecgem_overlap": mapped[mapped["in_ecgem"]],
    }
    for scope, df in scopes.items():
        for scheme_col in ["label_F0p5_two_sgRNA", "label_delta3_paperlike"]:
            counts = df[scheme_col].fillna("NA").value_counts().to_dict()
            for label in ["LIE", "LLE", "HLE", "LINE", "AMB", "NA"]:
                rows.append(
                    {
                        "scope": scope,
                        "label_scheme": scheme_col,
                        "label": label,
                        "n_genes": int(counts.get(label, 0)),
                    }
                )
    ecgem_norms = set(ecgem["old_locus_norm"].dropna())
    yao_norms = set(mapped["old_locus_norm"].dropna())
    rows.extend(
        [
            {"scope": "mapping", "label_scheme": "ecgem", "label": "ecgem_genes_total", "n_genes": int(len(ecgem))},
            {
                "scope": "mapping",
                "label_scheme": "ecgem",
                "label": "ecgem_genes_with_old_locus_tag",
                "n_genes": int(ecgem["old_locus_norm"].notna().sum()),
            },
            {
                "scope": "mapping",
                "label_scheme": "overlap",
                "label": "ecgem_old_locus_tags_in_yao_light_data",
                "n_genes": int(len(ecgem_norms & yao_norms)),
            },
            {
                "scope": "mapping",
                "label_scheme": "overlap",
                "label": "yao_orfs_in_ecgem",
                "n_genes": int(mapped["in_ecgem"].sum()),
            },
        ]
    )
    return pd.DataFrame(rows)


def write_readme(summary: dict[str, Any]) -> None:
    readme = f"""# Yao et al. 2020 CRISPRi light-label preparation

Source paper: Yao et al., Nature Communications 2020, DOI 10.1038/s41467-020-15491-7.
Title: Pooled CRISPRi screening of the cyanobacterium Synechocystis sp PCC 6803 for enhanced industrial phenotypes.

The downloaded raw files are kept in this directory. The key parsed source for light labels is `41467_2020_15491_MOESM12_Source_Data.xlsx`, sheet `{LIGHT_SHEET}`. The paper's light conditions are:

- `L100`: 100 umol photons m^-2 s^-1, constant light, induced CRISPRi.
- `L300`: 300 umol photons m^-2 s^-1, constant light, induced CRISPRi.

Fitness convention: lower fitness score means stronger sgRNA depletion and stronger growth defect after repression. The label script keeps continuous fitness values and adds two derived label schemes.

## Label schemes

1. `label_delta3_paperlike`: closest to the paper's stated differential-light rule. `delta = F_L300 - F_L100`. A gene is `HLE` when at least two sgRNAs have `delta <= -3`; `LLE` when at least two sgRNAs have `delta >= 3`; otherwise `LINE`. This scheme is for light-dependent response and does not define constitutive essentiality (`LIE`).

2. `label_F0p5_two_sgRNA`: operational four-class condition-depletion label. For each condition, state is `D` if at least two valid sgRNAs have `F <= -0.5`, `S` if at least two valid sgRNAs are present and none are depleted, and `B` for one-sgRNA support, one depleted sgRNA, or low valid support. `(L100,L300)` states are mapped as `(D,D)->LIE`, `(D,S)->LLE`, `(S,D)->HLE`, `(S,S)->LINE`; anything involving `B` is `AMB`. Exclude `AMB` for high-confidence four-class training.

The `-0.5` cutoff is intentionally recorded as an operational threshold, not as a paper-defined essentiality cutoff. See `yao2020_label_threshold_sensitivity.csv` for alternative cutoffs and comparison to Supplementary Data 5 L300 depletion counts.

## Outputs

- `yao2020_download_manifest.csv`: downloaded raw-file manifest.
- `yao2020_conditions.csv`: normalized condition table from Supplementary Data 3.
- `yao2020_sgrna_library_parsed.csv`: parsed designed sgRNA library from Supplementary Data 1.
- `ecgem_old_locus_tag_map.csv`: ecGEM `gene_id` to `annotation.refseq_old_locus_tag` map.
- `yao2020_sgrna_light_fitness_induced.csv`: induced L100/L300 sgRNA fitness and delta.
- `yao2020_gene_light_fitness_mapped.csv`: gene-level L100/L300 fitness, labels, and old-locus mapping.
- `yao2020_ecgem_gene_light_labels_F0p5.csv`: ecGEM-overlap subset with four-class labels.
- `yao2020_ecgem_all_genes_with_yao_labels.csv`: all ecGEM genes left-joined to Yao labels.
- `yao2020_label_summary.csv`: label and mapping counts.
- `yao2020_label_threshold_sensitivity.csv`: threshold sensitivity table.
- `yao2020_processing_summary.json`: machine-readable summary.

## Run summary

```json
{json.dumps(summary, indent=2, sort_keys=True)}
```
"""
    (BASE / "README_yao2020_labels.md").write_text(readme)


def main() -> None:
    BASE.mkdir(parents=True, exist_ok=True)

    manifest = pd.DataFrame(DOWNLOADS, columns=["filename", "url", "description"])
    manifest["exists_locally"] = manifest["filename"].map(lambda x: (BASE / x).exists())
    manifest.to_csv(BASE / "yao2020_download_manifest.csv", index=False)

    conditions = pd.read_csv(CONDITION_CSV)
    conditions.to_csv(BASE / "yao2020_conditions.csv", index=False)

    library = parse_library(LIBRARY_TXT)
    library.to_csv(BASE / "yao2020_sgrna_library_parsed.csv", index=False)

    ecgem = build_ecgem_mapping(ECGEM_JSON)
    ecgem.to_csv(BASE / "ecgem_old_locus_tag_map.csv", index=False)

    sgrna = read_sgrna_light_fitness()
    sgrna.to_csv(BASE / "yao2020_sgrna_light_fitness_induced.csv", index=False)

    supp5 = read_supplementary_data5()
    supp5.to_csv(BASE / "yao2020_supplementary_data5_L300_counts_normalized.csv", index=False)

    gene = aggregate_gene_fitness(sgrna, DEFAULT_F_CUTOFF)
    mapped = attach_mapping(gene, ecgem, supp5)
    mapped.to_csv(BASE / "yao2020_gene_light_fitness_mapped.csv", index=False)

    ecgem_overlap = mapped[mapped["in_ecgem"]].copy()
    ecgem_overlap.to_csv(BASE / "yao2020_ecgem_gene_light_labels_F0p5.csv", index=False)

    ecgem_all = ecgem.merge(
        mapped.drop(
            columns=[
                "gene_id",
                "model_gene_name",
                "refseq_locus_tag",
                "refseq_old_locus_tag",
                "refseq_name",
                "refseq_orf_id",
                "ncbigi",
                "n_model_genes_for_old_locus",
            ],
            errors="ignore",
        ),
        on="old_locus_norm",
        how="left",
    )
    ecgem_all["has_yao2020_light_fitness"] = ecgem_all["old_locus_tag"].notna()
    ecgem_all.to_csv(BASE / "yao2020_ecgem_all_genes_with_yao_labels.csv", index=False)

    ecgem_norms = set(ecgem["old_locus_norm"].dropna())
    sensitivity = threshold_sensitivity(sgrna, supp5, ecgem_norms)
    sensitivity.to_csv(BASE / "yao2020_label_threshold_sensitivity.csv", index=False)

    summary_df = label_summary(mapped, ecgem)
    summary_df.to_csv(BASE / "yao2020_label_summary.csv", index=False)

    summary = {
        "paper": "Yao et al. 2020 Nature Communications",
        "doi": "10.1038/s41467-020-15491-7",
        "raw_downloads_present": int(manifest["exists_locally"].sum()),
        "raw_downloads_expected": int(len(manifest)),
        "library_sgrnas_designed_parsed": int(len(library)),
        "sgrnas_in_induced_L100_L300_fitness": int(len(sgrna)),
        "sgrnas_without_old_locus_tag": int(sgrna["old_locus_tag"].isna().sum()),
        "yao_orf_loci_with_light_fitness": int(mapped["old_locus_tag"].nunique()),
        "ecgem_genes_total": int(len(ecgem)),
        "ecgem_genes_with_old_locus_tag": int(ecgem["old_locus_norm"].notna().sum()),
        "ecgem_old_locus_tags_overlapping_yao_light_data": int(len(set(mapped["old_locus_norm"].dropna()) & ecgem_norms)),
        "yao_light_loci_mapped_to_ecgem": int(mapped["in_ecgem"].sum()),
        "default_fitness_cutoff": DEFAULT_F_CUTOFF,
        "min_support_sgrna": MIN_SUPPORT_SGRNA,
        "delta_cutoff": DELTA_CUTOFF,
        "default_label_counts_all_yao": mapped["label_F0p5_two_sgRNA"].value_counts().to_dict(),
        "default_label_counts_ecgem_overlap": ecgem_overlap["label_F0p5_two_sgRNA"].value_counts().to_dict(),
        "delta3_label_counts_all_yao": mapped["label_delta3_paperlike"].value_counts().to_dict(),
        "delta3_label_counts_ecgem_overlap": ecgem_overlap["label_delta3_paperlike"].value_counts().to_dict(),
    }
    (BASE / "yao2020_processing_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    write_readme(summary)

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
