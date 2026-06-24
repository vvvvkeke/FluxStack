"""
Diel ecFBA gene knockout scan across a photon-flux gradient.

Generates a per-gene × per-light-level relative growth matrix using the
two-phase coupled diel model (12h light / 12h dark with glycogen pool).
Output mimics fig3b_sigmoid_prediction_heatmap.csv schema so the plotting
script can consume it directly.

Why diel: steady-state ecFBA cannot produce HLE/LLE because KO/WT ratios
are scale-invariant w.r.t. photon flux. Diel mode introduces a real
asymmetry (glycogen storage + night maintenance) that can make a gene
matter only at low light (insufficient glycogen for the night) or only
at high light (over-reduction / over-flux through specific routes).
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

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
MODEL_PATH = os.path.join(BASE, "ecGEM_irr_enz_constraint.json")
OUT_CSV = os.path.join(BASE, "final", "test", "prism", "heatmap",
                       "fig3b_ecfba_diel_prediction_heatmap.csv")

LIGHT_LEVELS = list(np.linspace(10, 300, 20).astype(int))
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


def load_ec_model_glpk(json_model_file, inject_kcat_mw=None):
    """GLPK-compatible loader matching the API used by DielModelBuilder."""
    model_dict = json.load(open(json_model_file))
    if inject_kcat_mw:
        for r in model_dict["reactions"]:
            if r["id"] in inject_kcat_mw and not r.get("kcat_MW"):
                r["kcat_MW"] = inject_kcat_mw[r["id"]]
    model = cobra.io.json.load_json_model(json_model_file)
    model.solver = "glpk"

    coefficients = {}
    for rxn in model.reactions:
        kw = next((r.get("kcat_MW") for r in model_dict["reactions"] if r["id"] == rxn.id), None)
        if kw:
            coefficients[rxn.forward_variable] = 1.0 / float(kw)

    lb = model_dict["enzyme_constraint"]["lowerbound"]
    ub = model_dict["enzyme_constraint"]["upperbound"]
    constraint = model.problem.Constraint(0, lb=lb, ub=ub)
    model.add_cons_vars(constraint)
    model.solver.update()
    constraint.set_linear_coefficients(coefficients=coefficients)

    model.objective = "BIOMASS_Ec_SynAuto_1"
    return model, model_dict


def patch_diel_module():
    """Replace ECMpy-based loader in diel_ecfba with our GLPK version."""
    import diel_ecfba
    def _load_raw(path):
        m, d = load_ec_model_glpk(path, inject_kcat_mw=PHOTOSYSTEM_KCAT_MW)
        return m, d
    def _load(path):
        m, _ = load_ec_model_glpk(path, inject_kcat_mw=PHOTOSYSTEM_KCAT_MW)
        return m
    diel_ecfba.load_ec_model_raw = _load_raw
    diel_ecfba.load_ec_model = _load


def classify(rel_row):
    arr = np.asarray(rel_row)
    n = len(arr)
    third = n // 3
    low = arr[:third]
    high = arr[-third:]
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
    return "Constitutively essential" if arr.mean() < THRESHOLD else "Condition-neutral"


def main():
    patch_diel_module()
    from diel_ecfba import DielConfig, DielModelBuilder

    ess = set(l.strip() for l in open(f"{BASE}/essential_genes.txt") if l.strip())
    noness = set(l.strip() for l in open(f"{BASE}/non_essential_genes.txt") if l.strip())
    raw = json.load(open(MODEL_PATH))
    model_gene_ids = {g["id"] for g in raw["genes"]}
    target_genes = sorted([g for g in (ess | noness) if g in model_gene_ids])
    gene_id_to_label = {g["id"]: g.get("name", g["id"]) for g in raw["genes"]}

    print(f"Target genes: {len(target_genes)}")
    print(f"Light levels: {LIGHT_LEVELS}")

    base_model, model_dict = load_ec_model_glpk(MODEL_PATH, inject_kcat_mw=PHOTOSYSTEM_KCAT_MW)

    rel_matrix = np.zeros((len(target_genes), len(LIGHT_LEVELS)))

    for col_idx, photon in enumerate(LIGHT_LEVELS):
        print(f"\n--- Light {photon} mmol/gDW/h ({col_idx+1}/{len(LIGHT_LEVELS)}) ---")
        cfg = DielConfig()
        cfg.PHOTON_UPTAKE_DAY = float(photon)
        cfg.NIGHT_MAINTENANCE_FRACTION = 0.05

        bm, md = load_ec_model_glpk(MODEL_PATH, inject_kcat_mw=PHOTOSYSTEM_KCAT_MW)
        builder = DielModelBuilder(bm, md, cfg)
        diel = builder.build()
        diel.solver = "glpk"

        wt_sol = diel.optimize()
        if wt_sol.status != "optimal":
            print(f"  WT INFEASIBLE at photon={photon}")
            continue
        wt = wt_sol.objective_value
        print(f"  WT diel biomass = {wt:.4f}")

        diel_gene_ids = {g.id for g in diel.genes}
        from cobra.manipulation import knock_out_model_genes
        for row_idx, gid in enumerate(target_genes):
            if gid not in diel_gene_ids:
                rel_matrix[row_idx, col_idx] = 1.0
                continue
            try:
                with diel:
                    knock_out_model_genes(diel, [gid])
                    sol = diel.optimize()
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
    print(f"\nValue spread per gene (max-min):")
    spreads = rel_matrix.max(axis=1) - rel_matrix.min(axis=1)
    print(f"  mean spread = {spreads.mean():.4f}")
    print(f"  genes with spread > 0.1: {(spreads > 0.1).sum()}")
    print(f"  genes with spread > 0.05: {(spreads > 0.05).sum()}")

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV)
    print(f"\nSaved {OUT_CSV}")
    print(f"Shape: {df.shape}")


if __name__ == "__main__":
    main()
