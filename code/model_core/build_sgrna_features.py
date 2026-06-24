"""Build per-gene sgRNA features from Miao 2023 supplementary data set 1.

Sources from `Synechocystis sp/tpc.23.00192Supplemental Data Set 1.xlsx`:
  - Sheet `sgRNA sequences`: FASTA-style records, header `>locus|offset` (offset
    = position from gene start), payload = 80nt sequence containing the 20bp
    spacer in a fixed cassette.
  - Sheet `Full list of fitness scores`: not used here (it's the label source
    we already have via fig3b_essentiality_heatmap.csv).

Per-gene aggregation features (independent of fitness, no leakage):
  - n_sgRNA: number of sgRNAs targeting this gene
  - offset stats: mean/std/min/max position within gene
  - GC% stats of the 20bp spacer: mean/std/min/max
  - homopolymer run count: max length of A-run, T-run, G-run, C-run (mean/max)
  - Tm proxy (Wallace rule on spacer): mean/std
  - melting GC stretch (any GGGG / CCCC presence)
  - end-base preference (3' end of spacer = AGG/NGG-1 region)

The ecGEM uses SGL_RS gene IDs while Miao uses legacy `sll/slr`; we map
through the ecGEM JSON's `annotation.refseq_old_locus_tag` field.

Output: data/synechocystis_crispri_full/syn_323_sgrna.npz with keys
  X: (n_genes, n_feat) float32
  gene_order: array of SGL_RS IDs
  feat_names: list of feature names
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SUPP_XLSX = "Synechocystis sp/tpc.23.00192Supplemental Data Set 1.xlsx"
MODEL_JSON = "Synechocystis sp/ecGEM_irr_enz_constraint.json"
LABEL_CSV = "Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv"
OUT_NPZ = "data/synechocystis_crispri_full/syn_323_sgrna.npz"

SPACER_LEN = 20      # CRISPR spacer length
CASSETTE_LEFT = 24   # bases of dCas9 scaffold prefix in the 80bp sequence


def parse_sgrna_fasta(xlsx_path: str) -> pd.DataFrame:
    """Parse the 'sgRNA sequences' sheet (FASTA-like in single column)."""
    df = pd.read_excel(xlsx_path, sheet_name="sgRNA sequences", skiprows=1,
                       header=None, names=["line"])
    records = []
    cur_header = None
    for line in df["line"].astype(str):
        if line.startswith(">"):
            cur_header = line[1:].strip()   # e.g. "sll1677|130"
        elif cur_header and line and line.upper().startswith(("ACGT")[0:1] +
                                                              "ACGT" +
                                                              "ACGT"):
            # generic check — record sequence regardless
            pass
        if cur_header is not None and not line.startswith(">"):
            seq = line.strip().upper()
            if all(c in "ACGTN" for c in seq) and len(seq) > 30:
                if "|" in cur_header:
                    locus, offset = cur_header.rsplit("|", 1)
                    try:
                        offset = int(offset)
                    except ValueError:
                        offset = -1
                    records.append({"locus": locus, "offset": offset, "seq": seq})
                cur_header = None   # consume after one seq
    return pd.DataFrame(records)


def extract_spacer(seq: str) -> str:
    """The 80bp record contains the dCas9 scaffold; the 20bp spacer sits in
    the middle. Empirically (looking at the data) the spacer starts at a
    fixed offset. We locate it by finding the conserved scaffold prefix
    'CAGTGATAGAGATACTGGGAGCTA' (24bp from one of the seqs).

    If we can't find the prefix, fall back to seq[24:44].
    """
    SCAFFOLD = "CAGTGATAGAGATACTGGGAGCTA"
    idx = seq.find(SCAFFOLD)
    if idx >= 0:
        start = idx + len(SCAFFOLD)
    else:
        start = 24
    return seq[start:start + SPACER_LEN]


def gc_pct(s: str) -> float:
    if not s:
        return 0.0
    return (s.count("G") + s.count("C")) / len(s)


def wallace_tm(s: str) -> float:
    """Wallace rule Tm: 2*(A+T) + 4*(G+C). Rough but fitness-independent."""
    return 2.0 * (s.count("A") + s.count("T")) + 4.0 * (s.count("G") + s.count("C"))


def max_homopolymer(s: str, base: str) -> int:
    """Longest run of `base` in s."""
    best = cur = 0
    for c in s:
        if c == base:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def has_quad_run(s: str) -> int:
    return int(any(b * 4 in s for b in "ACGT"))


def featurize_one_gene(spacers: list[str], offsets: list[int]) -> dict:
    """Aggregate sgRNA-level numeric stats to gene-level features."""
    n = len(spacers)
    if n == 0:
        return {}
    gc = np.array([gc_pct(s) for s in spacers])
    tm = np.array([wallace_tm(s) for s in spacers])
    homA = np.array([max_homopolymer(s, "A") for s in spacers])
    homT = np.array([max_homopolymer(s, "T") for s in spacers])
    homG = np.array([max_homopolymer(s, "G") for s in spacers])
    homC = np.array([max_homopolymer(s, "C") for s in spacers])
    quad = np.array([has_quad_run(s) for s in spacers], dtype=np.float32)
    off = np.array([o for o in offsets if o >= 0], dtype=np.float32)

    out = {
        "n_sgRNA": n,
        "gc_mean": float(gc.mean()), "gc_std": float(gc.std()),
        "gc_min": float(gc.min()), "gc_max": float(gc.max()),
        "tm_mean": float(tm.mean()), "tm_std": float(tm.std()),
        "tm_min": float(tm.min()), "tm_max": float(tm.max()),
        "homA_mean": float(homA.mean()), "homA_max": float(homA.max()),
        "homT_mean": float(homT.mean()), "homT_max": float(homT.max()),
        "homG_mean": float(homG.mean()), "homG_max": float(homG.max()),
        "homC_mean": float(homC.mean()), "homC_max": float(homC.max()),
        "quad_run_frac": float(quad.mean()),
    }
    if len(off) > 0:
        out.update({
            "offset_mean": float(off.mean()), "offset_std": float(off.std()),
            "offset_min": float(off.min()), "offset_max": float(off.max()),
            "offset_range": float(off.max() - off.min()),
        })
    else:
        out.update({"offset_mean": 0, "offset_std": 0, "offset_min": 0,
                    "offset_max": 0, "offset_range": 0})
    return out


def main():
    print(f"[load] sgRNA FASTA from {SUPP_XLSX}")
    sg = parse_sgrna_fasta(SUPP_XLSX)
    print(f"[load] {len(sg)} sgRNA records")
    sg["spacer"] = sg["seq"].apply(extract_spacer)
    print(f"[load] sample spacers: {sg['spacer'].head(3).tolist()}")
    spacer_lens = sg["spacer"].str.len().value_counts()
    print(f"[load] spacer length distribution: {dict(spacer_lens.head(5))}")

    # Build SGL_RS → legacy locus map from ecGEM
    raw = json.load(open(MODEL_JSON))
    sgl_to_legacy = {}
    for g in raw["genes"]:
        ann = g.get("annotation", {})
        legacy = ann.get("refseq_old_locus_tag", "")
        if legacy:
            sgl_to_legacy[g["id"]] = legacy
    print(f"[map] {len(sgl_to_legacy)} SGL_RS → legacy mappings from ecGEM")

    # Bridge: legacy_locus → sgRNA_target (gene name used in sgRNA sheet)
    miao_fit = pd.read_excel(SUPP_XLSX,
                             sheet_name="Full list of fitness scores",
                             skiprows=2, header=0)
    locus_to_target = dict(zip(miao_fit["locus"].astype(str),
                               miao_fit["sgRNA_target"].astype(str)))
    print(f"[bridge] {len(locus_to_target)} legacy → sgRNA_target maps from Miao fitness sheet")

    # Aggregate per sgRNA_target (= sg sheet's locus column)
    by_locus = defaultdict(lambda: {"spacers": [], "offsets": []})
    for _, row in sg.iterrows():
        by_locus[row["locus"]]["spacers"].append(row["spacer"])
        by_locus[row["locus"]]["offsets"].append(row["offset"])
    print(f"[agg] {len(by_locus)} unique sgRNA-sheet loci")

    # Project onto the 322 CRISPRi-labeled genes
    labels = pd.read_csv(LABEL_CSV)
    target_genes = sorted(labels["gene_id"].unique())

    gene_features = {}
    n_matched = 0
    for sgl in target_genes:
        legacy = sgl_to_legacy.get(sgl)
        if not legacy:
            continue
        sgrna_key = locus_to_target.get(legacy)
        if not sgrna_key or sgrna_key not in by_locus:
            continue
        d = by_locus[sgrna_key]
        gene_features[sgl] = featurize_one_gene(d["spacers"], d["offsets"])
        n_matched += 1
    print(f"[match] {n_matched}/{len(target_genes)} target genes matched to Miao sgRNA library")

    # Build matrix
    if not gene_features:
        raise RuntimeError("No gene matched - check ID mapping")
    feat_names = sorted(next(iter(gene_features.values())).keys())
    X = np.zeros((len(target_genes), len(feat_names)), dtype=np.float32)
    for i, sgl in enumerate(target_genes):
        if sgl in gene_features:
            for j, k in enumerate(feat_names):
                X[i, j] = gene_features[sgl].get(k, 0.0)
    print(f"[feat] X shape: {X.shape}, feat names: {feat_names}")

    Path(OUT_NPZ).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, X=X,
                        gene_order=np.array(target_genes),
                        feat_names=np.array(feat_names))
    print(f"[save] {OUT_NPZ}")
    print(f"  density (mean nonzero per gene): "
          f"{(X != 0).sum() / max(len(target_genes), 1):.1f}")
    # Coverage by class for sanity
    label_map = dict(zip(labels["gene_id"], labels["dynamic_category"]))
    cov = defaultdict(int); total = defaultdict(int)
    for sgl in target_genes:
        cat = label_map.get(sgl, "?")
        total[cat] += 1
        if sgl in gene_features:
            cov[cat] += 1
    print("[coverage by class]")
    for cat in sorted(total):
        print(f"  {cat:<28s} {cov[cat]}/{total[cat]}")


if __name__ == "__main__":
    main()
