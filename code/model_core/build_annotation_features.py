"""Build per-gene annotation features from ecGEM JSON.

For each gene, aggregates the annotation of its associated reactions into:
  - Reaction-name keyword counts (LL/HL phrases) — same vocabulary used by
    the existing run_ecfba_hybrid_prediction.py BUT used as features, not
    as a label rule.
  - EC top-class counts (1.x, 2.x, ..., 7.x) — coarse functional category.
  - EC sub-class counts (e.g. 1.18 = ferredoxin oxidoreductase) on a
    fixed top-K vocabulary built from the model.
  - KEGG pathway membership flags (one-hot over a fixed vocabulary built
    from KEGG R-numbers found in the model annotations) → top-K most
    frequent pathways.
  - Reaction count, reversibility ratio.

Output: (n_genes, D) dense float matrix and a dump of feature names.

Important: these features come ONLY from the ecGEM annotation, which is a
standard BiGG/KEGG dump independent of the CRISPRi experiment. Using them as
features (vs. as a label rule like run_ecfba_hybrid_prediction.py does)
avoids label leakage.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


# Same keyword vocab as run_ecfba_hybrid_prediction.py — but here used as
# *count features* rather than as classification rules.
LL_KEYWORDS = [
    "cytochrome", "photosystem", "oxygen evolving", "plastoquinone",
    "thylakoid", "phycobil", "chlorophyll", "carotenoid",
    "nadh", "nadph dehydrogenase", "ferredoxin", "psi", "psii",
]
HL_KEYWORDS = [
    "atp synthase", "synthetase", "udpglucose", "diacylglycerol",
    "glucosyltransferase", "abc system", "uptake",
    "transaminase", "ribosom", "trna", "translation",
    "nucleotide", "purine", "pyrimidine", "alanyl",
    "calvin", "rubisco", "carboxy", "ribulose",
    "amino acid", "peptidyl",
]

EC_TOP_CLASSES = ["1", "2", "3", "4", "5", "6", "7"]


# Additional broader keyword categories beyond the LL/HL split, useful as
# pathway proxies. These come from biological domain knowledge — not from
# CRISPRi fitness data.
PATHWAY_KEYWORDS = {
    "transport":       ["transport", "translocas", "permease", "abc", "porter", "uniport", "antiport", "symport"],
    "redox":           ["dehydrogenase", "reductase", "oxidase", "oxidoreduc", "peroxidase", "catalase"],
    "biosynthesis":    ["synthase", "synthetase", "lyase", "kinase", "phosphatase"],
    "amino_acid":      ["alanine", "aspartate", "glutamate", "glycine", "valine", "leucine", "lysine", "phenylalanine", "tyrosine", "tryptophan", "amino acid"],
    "nucleotide":      ["purine", "pyrimidine", "nucleotide", "adenosine", "guanosine"],
    "lipid":           ["fatty acid", "lipid", "phospholipid", "glycerol", "diacyl"],
    "carbohydrate":    ["glucose", "fructose", "sucrose", "glycogen", "starch", "ribose", "phosphate", "calvin", "rubisco"],
    "energy":          ["atp", "adp", "nadh", "nadph", "nadp", "fad"],
    "photosynthesis":  ["photo", "psii", "psi", "thylakoid", "chlorophyll", "cytochrome b6", "phycobil"],
    "protein_synth":   ["ribosom", "trna", "translation", "peptide", "tRNA"],
    "cofactor":        ["coenzyme", "cofactor", "biotin", "thiamine", "riboflavin", "folate", "heme", "vitamin"],
    "tca":             ["citrate", "succinate", "fumarate", "malate", "isocitrate", "alpha-ketoglutarate"],
}


def gene_to_rxns(model_json: str):
    raw = json.load(open(model_json))
    g_rxns = {}
    for r in raw["reactions"]:
        gpr = r.get("gene_reaction_rule", "")
        if not gpr:
            continue
        for g in raw["genes"]:
            if g["id"] in gpr:
                g_rxns.setdefault(g["id"], []).append(r)
    return raw, g_rxns


def collect_kegg_vocab(g_rxns: dict, top_k: int = 30) -> list[str]:
    """Top-K most frequent KEGG reaction IDs across all sampled gene-rxns."""
    cnt = Counter()
    for gid, rxns in g_rxns.items():
        for r in rxns:
            kr = r.get("annotation", {}).get("kegg.reaction")
            if isinstance(kr, list):
                cnt.update(kr)
            elif kr:
                cnt[kr] += 1
    return [k for k, _ in cnt.most_common(top_k)]


def collect_ec_subclass_vocab(g_rxns: dict, top_k: int = 30) -> list[str]:
    """Top-K EC sub-classes (e.g. "1.18", "2.7") across all gene-rxns."""
    cnt = Counter()
    for gid, rxns in g_rxns.items():
        for r in rxns:
            ec_list = r.get("annotation", {}).get("ec-code", [])
            if isinstance(ec_list, str):
                ec_list = [ec_list]
            for ec in ec_list:
                parts = ec.split(".")
                if len(parts) >= 2:
                    cnt[".".join(parts[:2])] += 1
    return [k for k, _ in cnt.most_common(top_k)]


def build_gene_features(gene_order: list[str],
                        model_json: str,
                        kegg_top_k: int = 30,
                        ec_sub_top_k: int = 30):
    raw, g_rxns = gene_to_rxns(model_json)
    kegg_vocab = collect_kegg_vocab(g_rxns, top_k=kegg_top_k)
    ec_sub_vocab = collect_ec_subclass_vocab(g_rxns, top_k=ec_sub_top_k)

    feat_names = []
    feat_names += [f"kw_LL_{k}" for k in LL_KEYWORDS]
    feat_names += [f"kw_HL_{k}" for k in HL_KEYWORDS]
    feat_names += [f"path_{p}" for p in PATHWAY_KEYWORDS]
    feat_names += [f"ec_top_{c}" for c in EC_TOP_CLASSES]
    feat_names += [f"ec_sub_{c}" for c in ec_sub_vocab]
    feat_names += [f"kegg_{k}" for k in kegg_vocab]
    feat_names += ["n_rxns", "rev_frac", "name_word_count",
                   "n_metabolites_mean", "n_complexes",
                   "frac_with_kcat", "frac_with_ec"]

    n_feat = len(feat_names)
    X = np.zeros((len(gene_order), n_feat), dtype=np.float32)

    for i, gid in enumerate(gene_order):
        rxns = g_rxns.get(gid, [])
        if not rxns:
            continue

        col = 0
        # Keyword counts (LL)
        for kw in LL_KEYWORDS:
            c = 0
            for r in rxns:
                txt = (r.get("name") or "").lower() + " " + r.get("id", "").lower()
                if kw in txt:
                    c += 1
            X[i, col] = c
            col += 1
        # Keyword counts (HL)
        for kw in HL_KEYWORDS:
            c = 0
            for r in rxns:
                txt = (r.get("name") or "").lower() + " " + r.get("id", "").lower()
                if kw in txt:
                    c += 1
            X[i, col] = c
            col += 1

        # Pathway-keyword counts (broader vocabulary)
        for p_name, p_keys in PATHWAY_KEYWORDS.items():
            c = 0
            for r in rxns:
                txt = (r.get("name") or "").lower() + " " + r.get("id", "").lower()
                for kw in p_keys:
                    if kw in txt:
                        c += 1
                        break
            X[i, col] = c
            col += 1

        # EC top-class counts
        for c_str in EC_TOP_CLASSES:
            cnt = 0
            for r in rxns:
                ec_list = r.get("annotation", {}).get("ec-code", [])
                if isinstance(ec_list, str):
                    ec_list = [ec_list]
                for ec in ec_list:
                    if ec.split(".")[0] == c_str:
                        cnt += 1
            X[i, col] = cnt
            col += 1

        # EC sub-class counts
        for sub in ec_sub_vocab:
            cnt = 0
            for r in rxns:
                ec_list = r.get("annotation", {}).get("ec-code", [])
                if isinstance(ec_list, str):
                    ec_list = [ec_list]
                for ec in ec_list:
                    if ec.startswith(sub + ".") or ec == sub:
                        cnt += 1
            X[i, col] = cnt
            col += 1

        # KEGG pathway membership
        for kr in kegg_vocab:
            present = 0
            for r in rxns:
                ann = r.get("annotation", {}).get("kegg.reaction")
                if isinstance(ann, list):
                    if kr in ann:
                        present = 1
                        break
                elif ann == kr:
                    present = 1
                    break
            X[i, col] = present
            col += 1

        # Generic stats
        n_rxns = len(rxns)
        n_rev = sum(1 for r in rxns if r.get("lower_bound", 0) < 0)
        name_words = sum(len((r.get("name") or "").split()) for r in rxns)
        n_mets = [len(r.get("metabolites", {})) for r in rxns]
        # Approximate complex size: count AND clauses in GPR rules
        n_complexes = 0
        for r in rxns:
            gpr = r.get("gene_reaction_rule", "")
            if " and " in gpr.lower():
                n_complexes += 1
        n_with_kcat = sum(1 for r in rxns if r.get("kcat_MW"))
        n_with_ec = sum(1 for r in rxns if r.get("annotation", {}).get("ec-code"))
        X[i, col] = n_rxns; col += 1
        X[i, col] = n_rev / max(n_rxns, 1); col += 1
        X[i, col] = name_words / max(n_rxns, 1); col += 1
        X[i, col] = float(np.mean(n_mets)) if n_mets else 0; col += 1
        X[i, col] = n_complexes / max(n_rxns, 1); col += 1
        X[i, col] = n_with_kcat / max(n_rxns, 1); col += 1
        X[i, col] = n_with_ec / max(n_rxns, 1); col += 1

    return X, feat_names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_json",
                    default="Synechocystis sp/ecGEM_irr_enz_constraint.json")
    ap.add_argument("--label_csv",
                    default="Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv")
    ap.add_argument("--out_npz", default="data/synechocystis_crispri_full/syn_323_annotation.npz")
    ap.add_argument("--kegg_top_k", type=int, default=30)
    ap.add_argument("--ec_sub_top_k", type=int, default=30)
    args = ap.parse_args()

    labels = pd.read_csv(args.label_csv)
    raw = json.load(open(args.model_json))
    in_model = {g["id"] for g in raw["genes"]}
    gene_order = sorted([g for g in labels["gene_id"] if g in in_model])
    print(f"[load] {len(gene_order)} genes")

    X, names = build_gene_features(gene_order, args.model_json,
                                   kegg_top_k=args.kegg_top_k,
                                   ec_sub_top_k=args.ec_sub_top_k)
    print(f"[feat] X.shape = {X.shape}, n_feat = {len(names)}")

    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, X=X,
                        gene_order=np.array(gene_order),
                        feat_names=np.array(names))
    print(f"[save] {args.out_npz}")
    print(f"\nFirst 8 feat names: {names[:8]}")
    print(f"Last 5 feat names:  {names[-5:]}")
    print(f"Feature density (mean nonzero per gene): "
          f"{(X != 0).sum() / len(gene_order):.1f}")


if __name__ == "__main__":
    main()
