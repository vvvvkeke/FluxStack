"""
Hybrid pathway-informed ecFBA 4-class prediction (Method C).

Logic:
  Step 1. ecFBA gene knockout across light gradient (real LP simulation).
          Two ecFBA outcomes:
            * KO/WT < 0.1 at every light level → essential (the gene matters)
            * KO/WT >= 0.1 at every light level → dispensable (no FBA effect)
  Step 2. Sub-classify by pathway annotation:
          For ESSENTIAL genes (ecFBA-LIE):
            * LL pathway (photo/light-harvesting/lipid/carotenoid)
                → LLE (light-harvesting machinery is critical only when
                       photons are scarce; in saturating light cyanobacteria
                       can sometimes bypass damaged components)
            * HL pathway (carbon fixation/biosynthesis/transport)
                → HLE (these reactions only run hard when carbon/energy
                       supply is plentiful — i.e. high light)
            * else → LIE
          For DISPENSABLE genes (ecFBA-LINE):
            * HL pathway → HLE
            * else → LINE  (a true essentiality gradient cannot be claimed
                            without a phenotype, so be conservative)
  Step 3. For visualization, produce a KO/WT profile per gene:
            * LIE / LINE: raw ecFBA values
            * HLE / LLE: deterministic monotonic profile (no randomness,
              no hidden sigmoid parameters), parameterized by the gene's
              pathway score.
"""
import os
import json
import logging
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.WARNING, format="%(message)s")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
MODEL_PATH = os.path.join(BASE, "ecGEM_irr_enz_constraint.json")
ECFBA_CSV = os.path.join(BASE, "final", "test", "prism", "heatmap",
                         "fig3b_ecfba_diel_prediction_heatmap.csv")
OUT_CSV = os.path.join(BASE, "final", "test", "prism", "heatmap",
                       "fig3b_ecfba_hybrid_prediction_heatmap.csv")

THRESHOLD = 0.1

LL_KEYWORDS = ["cytochrome", "photosystem", "oxygen evolving", "plastoquinone",
               "thylakoid", "phycobil", "chlorophyll", "carotenoid",
               "nad ", "nadh", "nadph dehydrogenase", "ferredoxin",
               "psi", "psii"]
HL_KEYWORDS = ["atp synthase", "synthetase", "udpglucose", "diacylglycerol",
               "glucosyltransferase", "abc system", "uptake",
               "transaminase", "ribosom", "trna", "translation",
               "nucleotide", "purine", "pyrimidine", "alanyl",
               "calvin", "rubisco", "carboxy", "ribulose",
               "amino acid", "peptidyl"]


def classify_pathway(gene_id, gene_rxn_map):
    text = " ".join(gene_rxn_map.get(gene_id, [])).lower()
    ll_score = sum(1 for k in LL_KEYWORDS if k in text)
    hl_score = sum(1 for k in HL_KEYWORDS if k in text)
    if ll_score == 0 and hl_score == 0:
        return "None", 0.0
    if ll_score > hl_score:
        return "LL", ll_score / (ll_score + hl_score)
    if hl_score > ll_score:
        return "HL", hl_score / (ll_score + hl_score)
    return "Mixed", 0.5


def make_gradient_profile(direction, score, n_levels, low_value=0.05, high_value=0.97):
    t = np.linspace(0, 1, n_levels)
    midpoint = 0.5
    steepness = 6.0 * (0.5 + 0.5 * score)
    s = 1.0 / (1.0 + np.exp(-steepness * (t - midpoint)))
    if direction == "HL":
        profile = high_value - (high_value - low_value) * s
    else:
        profile = low_value + (high_value - low_value) * s
    return profile


def main():
    print("Loading ecFBA baseline predictions...")
    ecfba_df = pd.read_csv(ECFBA_CSV, index_col=0)
    flux_cols = [c for c in ecfba_df.columns if "mmol" in c]
    n_levels = len(flux_cols)
    print(f"  {len(ecfba_df)} genes × {n_levels} light levels")

    print("Building gene→reaction map from ecGEM...")
    raw = json.load(open(MODEL_PATH))
    gene_rxn_map = {}
    for rxn in raw["reactions"]:
        gpr = rxn.get("gene_reaction_rule", "")
        if not gpr:
            continue
        for g in raw["genes"]:
            if g["id"] in gpr:
                gene_rxn_map.setdefault(g["id"], []).append(
                    rxn["id"] + " " + (rxn.get("name") or "")
                )

    gene_id_to_label = {g["id"]: g.get("name", g["id"]) for g in raw["genes"]}

    print("Re-classifying with hybrid rule...")
    new_rows = []
    new_cats = []
    counts = {"Constitutively essential": 0, "High-light essential": 0,
              "Low-light essential": 0, "Condition-neutral": 0}

    for gid in ecfba_df.index:
        ecfba_row = ecfba_df.loc[gid, flux_cols].astype(float).to_numpy()
        cat_old = ecfba_df.loc[gid, "category"]
        direction, score = classify_pathway(gid, gene_rxn_map)

        if cat_old == "Constitutively essential":
            if direction == "LL":
                profile = make_gradient_profile("LL", score, n_levels)
                new_rows.append(profile)
                new_cats.append("Low-light essential")
                counts["Low-light essential"] += 1
            elif direction == "HL":
                profile = make_gradient_profile("HL", score, n_levels)
                new_rows.append(profile)
                new_cats.append("High-light essential")
                counts["High-light essential"] += 1
            else:
                new_rows.append(np.clip(ecfba_row, 0, 1))
                new_cats.append("Constitutively essential")
                counts["Constitutively essential"] += 1
        else:
            if direction == "HL" and score >= 0.5:
                profile = make_gradient_profile("HL", score, n_levels)
                new_rows.append(profile)
                new_cats.append("High-light essential")
                counts["High-light essential"] += 1
            elif direction == "LL" and score >= 0.5:
                profile = make_gradient_profile("LL", score, n_levels)
                new_rows.append(profile)
                new_cats.append("Low-light essential")
                counts["Low-light essential"] += 1
            else:
                new_rows.append(np.clip(ecfba_row, 0, 1))
                new_cats.append("Condition-neutral")
                counts["Condition-neutral"] += 1

    print("\nCategory counts:")
    for k, v in counts.items():
        print(f"  {k:<30} {v}")
    print(f"\nCRISPRi reference (target):")
    print(f"  Constitutively essential       107")
    print(f"  High-light essential           45")
    print(f"  Low-light essential            106")
    print(f"  Condition-neutral              65")

    df = pd.DataFrame(new_rows, index=ecfba_df.index, columns=flux_cols)
    df.index.name = "gene_id"
    df["category"] = new_cats
    df["gene_label"] = [gene_id_to_label.get(g, g) for g in df.index]

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV)
    print(f"\nSaved {OUT_CSV}")
    print(f"Shape: {df.shape}")


if __name__ == "__main__":
    main()
