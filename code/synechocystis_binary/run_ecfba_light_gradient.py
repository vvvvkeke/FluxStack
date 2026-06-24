"""
Run ecFBA gene knockout predictions across a light gradient.

Output: CSV with rows = genes, columns = 20 light levels (10–100 mmol/gDW/h)
        plus 'category' (LIE/HLE/LLE/LINE) and 'gene_label' columns.

Classification rules (deterministic, threshold = 0.1 of WT):
  LIE  (light-independent essential):     KO/WT < 0.1 at every light level
  LINE (light-independent non-essential): KO/WT >= 0.1 at every light level
  LLE  (low-light essential):  KO/WT < 0.1 in low light, >= 0.1 in high light
  HLE  (high-light essential): KO/WT >= 0.1 in low light, < 0.1 in high light

Photosystem kcat_MW (mmol/gProtein/h) added from literature where the original
ecGEM left them empty:
  PSII complex: 1500 (kcat ≈ 100-300 s⁻¹, MW ≈ 350 kDa, Sun & Golbeck 2015)
  PSI complex:  3000 (kcat ≈ 250-1000 s⁻¹, MW ≈ 350 kDa, Brettel 1997)
  Cyt b6f:      1653.6 (matches existing CBFCpa/CBFCua entries already in model)
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import cobra

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(SCRIPT_DIR, "script"))

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
MODEL_PATH = os.path.join(BASE, "ecGEM_irr_enz_constraint.json")
OUT_CSV = os.path.join(BASE, "final", "test", "prism", "heatmap",
                       "fig3b_ecfba_prediction_heatmap.csv")

LIGHT_LEVELS = list(np.linspace(10, 100, 20).astype(int))
THRESHOLD = 0.1

PHOTOSYSTEM_KCAT_MW = {
    "PSIIa": 1500.0, "PSIIb": 1500.0, "PSIIc": 1500.0,
    "PSIa_num1": 3000.0, "PSIa_num2": 3000.0,
    "PSIb_num1": 3000.0, "PSIb_num2": 3000.0,
    "PSI_2a_num1": 3000.0, "PSI_2a_num2": 3000.0,
    "CBFCpb": 1653.6, "CBFCpc": 1653.6, "CBFCpd": 1653.6,
    "CBFCpe": 1653.6, "CBFCpf": 1653.6,
    "CBFCub": 1653.6, "CBFCuc": 1653.6, "CBFCud": 1653.6,
    "CBFCue": 1653.6, "CBFCuf": 1653.6,
    "CBFC2pb": 1653.6, "CBFC2ub": 1653.6,
    "FQRa": 1653.6, "FQRb": 1653.6,
}


def load_ec_model(json_model_file, photosystem_kcat_mw=None):
    """Load enzyme-constrained model with GLPK solver. Optionally inject extra kcat_MW values."""
    dictionary_model = json.load(open(json_model_file))
    model = cobra.io.json.load_json_model(json_model_file)
    model.solver = "glpk"

    if photosystem_kcat_mw:
        injected = 0
        for eachr in dictionary_model["reactions"]:
            if eachr["id"] in photosystem_kcat_mw and not eachr.get("kcat_MW"):
                eachr["kcat_MW"] = photosystem_kcat_mw[eachr["id"]]
                injected += 1
        print(f"Injected kcat_MW for {injected} photosystem reactions")

    coefficients = {}
    for rxn in model.reactions:
        for eachr in dictionary_model["reactions"]:
            if rxn.id == eachr["id"]:
                if eachr.get("kcat_MW"):
                    coefficients[rxn.forward_variable] = 1.0 / float(eachr["kcat_MW"])
                break

    lb = dictionary_model["enzyme_constraint"]["lowerbound"]
    ub = dictionary_model["enzyme_constraint"]["upperbound"]
    constraint = model.problem.Constraint(0, lb=lb, ub=ub)
    model.add_cons_vars(constraint)
    model.solver.update()
    constraint.set_linear_coefficients(coefficients=coefficients)
    return model


def setup_autotrophic(model):
    model.objective = "BIOMASS_Ec_SynAuto_1"
    model.reactions.EX_co2_e_reverse.upper_bound = 1000
    return model


def classify(rel_biomass_row):
    n = len(rel_biomass_row)
    third = n // 3
    low = rel_biomass_row[:third]
    high = rel_biomass_row[-third:]

    low_ess = (low < THRESHOLD).all()
    high_ess = (high < THRESHOLD).all()
    low_ok = (low >= THRESHOLD).all()
    high_ok = (high >= THRESHOLD).all()

    if low_ess and high_ess:
        return "Constitutively essential"
    if low_ok and high_ok:
        return "Condition-neutral"
    if low_ok and high_ess:
        return "High-light essential"
    if low_ess and high_ok:
        return "Low-light essential"
    if rel_biomass_row.mean() < THRESHOLD:
        return "Constitutively essential"
    return "Condition-neutral"


def main():
    print(f"Loading {MODEL_PATH}")
    model = load_ec_model(MODEL_PATH, photosystem_kcat_mw=PHOTOSYSTEM_KCAT_MW)
    setup_autotrophic(model)

    ess = set(l.strip() for l in open(f"{BASE}/essential_genes.txt") if l.strip())
    noness = set(l.strip() for l in open(f"{BASE}/non_essential_genes.txt") if l.strip())
    model_gene_ids = {g.id for g in model.genes}
    target_genes = sorted([g for g in (ess | noness) if g in model_gene_ids])
    print(f"Target genes: {len(target_genes)}")
    print(f"Light levels: {LIGHT_LEVELS}")

    raw = json.load(open(MODEL_PATH))
    gene_id_to_label = {g["id"]: g.get("name", g["id"]) for g in raw["genes"]}

    wt_biomass = {}
    for ph in LIGHT_LEVELS:
        model.reactions.EX_photon_e_reverse.upper_bound = ph
        sol = model.optimize()
        wt_biomass[ph] = sol.objective_value if sol.status == "optimal" else 0.0
    print(f"WT biomass range: {min(wt_biomass.values()):.4f} → {max(wt_biomass.values()):.4f}")

    rows = []
    for i, gid in enumerate(target_genes, 1):
        if i % 25 == 0:
            print(f"  {i}/{len(target_genes)}")
        rel = []
        for ph in LIGHT_LEVELS:
            model.reactions.EX_photon_e_reverse.upper_bound = ph
            with model:
                model.genes.get_by_id(gid).knock_out()
                sol = model.optimize()
                ko = sol.objective_value if sol.status == "optimal" else 0.0
            wt = wt_biomass[ph]
            rel.append(ko / wt if wt > 1e-9 else 0.0)
        rows.append((gid, rel))

    cols = [f"{ph} mmol/gDW/h" for ph in LIGHT_LEVELS]
    df = pd.DataFrame(
        [r for _, r in rows],
        index=[gid for gid, _ in rows],
        columns=cols,
    )
    df.index.name = "gene_id"

    df["category"] = [classify(np.array(r)) for _, r in rows]
    df["gene_label"] = [gene_id_to_label.get(gid, gid) for gid, _ in rows]

    print("\nCategory counts:")
    print(df["category"].value_counts())

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV)
    print(f"\nSaved {OUT_CSV}")
    print(f"Shape: {df.shape}")


if __name__ == "__main__":
    main()
