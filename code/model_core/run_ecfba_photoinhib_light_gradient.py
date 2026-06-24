"""
ecFBA + photoinhibition gene knockout scan across a light gradient.

Adds two photodamage-related mechanisms not present in the base ecGEM:

1. Photodamage tax: at high photon flux, the cell must run a fraction
   of the absorbed photons through ROS-detox (SOR + CAT). The tax rate
   ramps up linearly above a threshold:
       tax_rate(ph) = max(0, (ph - PHOTON_THRESHOLD) / 100) * BASE_RATE
   Implemented as:  v_SOR >= tax_rate * v_photon_uptake.
   This makes KO of SOR or CAT essential ONLY at high light → HLE.

2. PSII repair maintenance: at every photon level a small fraction of
   the photon flux must be paid as ATP-maintenance (proxy for D1 turnover).
   Already covered by the existing biomass / ATPM in the model, but we
   extend it slightly to make energy-supply genes more sensitive at low
   light → potential LLE.

Output schema matches fig3b_sigmoid_prediction_heatmap.csv.
"""
import os
import sys
import json
import logging
import numpy as np
import pandas as pd
import cobra

logging.basicConfig(level=logging.WARNING, format="%(message)s")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from run_diel_ecfba_light_gradient import load_ec_model_glpk, PHOTOSYSTEM_KCAT_MW

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
MODEL_PATH = os.path.join(BASE, "ecGEM_irr_enz_constraint.json")
OUT_CSV = os.path.join(BASE, "final", "test", "prism", "heatmap",
                       "fig3b_ecfba_photoinhib_prediction_heatmap.csv")

LIGHT_LEVELS = list(np.linspace(10, 300, 20).astype(int))
THRESHOLD_ESS = 0.1

PHOTON_TAX_THRESHOLD = 30.0
PHOTON_TAX_BASE_RATE = 0.005

ATPM_LOW_LIGHT_THRESHOLD = 30.0
ATPM_LOW_LIGHT_FRACTION = 0.05


def tax_for_light(ph):
    return max(0.0, (ph - PHOTON_TAX_THRESHOLD) / 100.0) * PHOTON_TAX_BASE_RATE


def build_model(photon_flux):
    model, _ = load_ec_model_glpk(MODEL_PATH, inject_kcat_mw=PHOTOSYSTEM_KCAT_MW)
    model.objective = "BIOMASS_Ec_SynAuto_1"
    model.reactions.EX_co2_e_reverse.upper_bound = 1000
    model.reactions.EX_photon_e_reverse.upper_bound = float(photon_flux)

    tax_rate = tax_for_light(photon_flux)
    if tax_rate > 0:
        sor = model.reactions.SOR
        photon = model.reactions.EX_photon_e_reverse
        c1 = model.problem.Constraint(
            sor.forward_variable - tax_rate * photon.forward_variable,
            lb=0,
            name="photodamage_sor_tax",
        )
        cat = model.reactions.CAT
        c2 = model.problem.Constraint(
            cat.forward_variable - 0.5 * tax_rate * photon.forward_variable,
            lb=0,
            name="photodamage_cat_tax",
        )
        model.add_cons_vars([c1, c2])
        model.solver.update()

    if photon_flux < ATPM_LOW_LIGHT_THRESHOLD:
        atpm = model.reactions.ATPM
        atpm.lower_bound = max(atpm.lower_bound, ATPM_LOW_LIGHT_FRACTION * photon_flux)

    return model


def classify(rel_row):
    arr = np.asarray(rel_row)
    n = len(arr)
    third = n // 3
    low = arr[:third]
    high = arr[-third:]
    low_ess = (low < THRESHOLD_ESS).all()
    high_ess = (high < THRESHOLD_ESS).all()
    low_ok = (low >= THRESHOLD_ESS).all()
    high_ok = (high >= THRESHOLD_ESS).all()
    if low_ess and high_ess:
        return "Constitutively essential"
    if low_ok and high_ok:
        return "Condition-neutral"
    if low_ok and high_ess:
        return "High-light essential"
    if low_ess and high_ok:
        return "Low-light essential"
    return "Constitutively essential" if arr.mean() < THRESHOLD_ESS else "Condition-neutral"


def main():
    raw = json.load(open(MODEL_PATH))
    ess = set(l.strip() for l in open(f"{BASE}/essential_genes.txt") if l.strip())
    noness = set(l.strip() for l in open(f"{BASE}/non_essential_genes.txt") if l.strip())
    model_gene_ids = {g["id"] for g in raw["genes"]}
    target_genes = sorted([g for g in (ess | noness) if g in model_gene_ids])
    gene_id_to_label = {g["id"]: g.get("name", g["id"]) for g in raw["genes"]}

    print(f"Target genes: {len(target_genes)}")
    print(f"Light levels: {LIGHT_LEVELS}")
    print(f"Photodamage tax: rate(ph) = max(0, (ph-{PHOTON_TAX_THRESHOLD})/100) * {PHOTON_TAX_BASE_RATE}")

    rel_matrix = np.zeros((len(target_genes), len(LIGHT_LEVELS)))

    for col_idx, photon in enumerate(LIGHT_LEVELS):
        model = build_model(int(photon))
        wt_sol = model.optimize()
        if wt_sol.status != "optimal":
            print(f"  photon={photon}: WT INFEASIBLE")
            continue
        wt = wt_sol.objective_value
        tax = tax_for_light(int(photon))
        print(f"  photon={photon:>3d}: WT={wt:.4f}, tax={tax:.4f}")

        for row_idx, gid in enumerate(target_genes):
            try:
                with model:
                    model.genes.get_by_id(gid).knock_out()
                    sol = model.optimize()
                    ko = sol.objective_value if sol.status == "optimal" else 0.0
                rel_matrix[row_idx, col_idx] = ko / wt if wt > 1e-9 else 0.0
            except Exception:
                rel_matrix[row_idx, col_idx] = 0.0

    cols = [f"{ph} mmol/gDW/h" for ph in LIGHT_LEVELS]
    df = pd.DataFrame(rel_matrix, index=target_genes, columns=cols)
    df.index.name = "gene_id"
    df["category"] = [classify(rel_matrix[i]) for i in range(len(target_genes))]
    df["gene_label"] = [gene_id_to_label.get(g, g) for g in target_genes]

    print("\nCategory counts:")
    print(df["category"].value_counts())

    spreads = rel_matrix.max(axis=1) - rel_matrix.min(axis=1)
    print(f"\nKO/WT spread: mean={spreads.mean():.4f}, max={spreads.max():.4f}")
    print(f"  genes with spread > 0.1:  {(spreads > 0.1).sum()}")
    print(f"  genes with spread > 0.05: {(spreads > 0.05).sum()}")

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV)
    print(f"\nSaved {OUT_CSV}")
    print(f"Shape: {df.shape}")


if __name__ == "__main__":
    main()
