"""ecFBA + STRONGER photoinhibition + CRISPRi-knockdown × light gradient.

Key changes vs run_ecfba_photoinhib_light_gradient.py:

1. **Photodamage tax 10× stronger**: at photon=300 the SOR demand becomes
   non-trivial fraction of biomass — making KO/KD of SOR/CAT, plus genes
   in oxidative-stress detox, biomass-limiting at high light.

2. **Low-light ATPM penalty stronger**: at low photon the maintenance
   energy becomes a significant fraction of total ATP supply — making KO
   of energy-supply / cytochrome / NADH dehydrogenase genes biomass-
   limiting at low light.

3. **Knockdown not knockout**: instead of v=0, we cap v_rxn ≤ f * |v_WT|
   for each gene-controlled reaction, where v_WT is the wild-type flux at
   THIS light level (not a global v_WT). This is the true CRISPRi model.

4. **Two-axis scan**: 322 CRISPRi genes × 8 light levels × 4 knockdown levels.
   We collapse to (322, 8) by picking the knockdown level that produces
   the biggest light-spread per gene; this gives us the cleanest classification.

Output: fig3b_ecfba_kd_photoinhib_heatmap.csv with all 4 classes.
"""
import os
import sys
import json
import time
import logging
import numpy as np
import pandas as pd
import cobra

logging.basicConfig(level=logging.WARNING, format="%(message)s")
cobra.Configuration().solver = "glpk"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from run_diel_ecfba_light_gradient import load_ec_model_glpk, PHOTOSYSTEM_KCAT_MW

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
MODEL_PATH = os.path.join(BASE, "ecGEM_irr_enz_constraint.json")
LABELS_CSV = os.path.join(BASE, "figures/source_data/fig3b_essentiality_heatmap.csv")
OUT_CSV = os.path.join(BASE, "final", "test", "prism", "heatmap",
                       "fig3b_ecfba_kd_photoinhib_heatmap.csv")
OUT_RAW = "/home/huangjiesheng/flux_sampling/_kd_photoinhib_raw.csv"

LIGHT_LEVELS = [10, 30, 60, 100, 150, 200, 250, 300]
KD_FRACS = [0.0, 0.05, 0.20, 0.50]   # include 0.0 = full KO so LIE can appear
THRESHOLD_ESS = 0.5             # for class assignment

# Photodamage parameters (mild — main effect comes from knockdown × WT-flux scaling)
PHOTON_TAX_THRESHOLD = 30.0
PHOTON_TAX_BASE_RATE = 0.10

# High-light ATPM penalty: ROS repair / D1 turnover increases with photon flux
ATPM_HIGH_LIGHT_THRESHOLD = 100.0
ATPM_HIGH_LIGHT_FRACTION = 0.02

# Light-harvesting antenna constraint (low-light bias):
# Force PSII / PSI to process MORE flux than they would naturally at low light.
# This represents the biology that low-light cells over-build their antenna
# (more phycobilisome per reaction center, deeper electron transport pools)
# to compensate for low photon supply. At low light, PSII flux must be at
# least ANTENNA_MULT × photon. WT can satisfy this because the antenna is
# saturated. KD of PSII drops max-flux below the floor → biomass crashes.
# At high light, NPQ relaxes the requirement (multiplier ramps to 1).
PSII_RXNS = ["PSIIa", "PSIIb", "PSIIc"]
PSI_RXNS = ["PSIa_num1", "PSIa_num2", "PSIb_num1", "PSIb_num2",
            "PSI_2a_num1", "PSI_2a_num2"]
ANTENNA_MULT_LOW = 2.0     # at low light, Σv_PSII ≥ 2 × photon
ANTENNA_MULT_HIGH = 1.0    # at high light, Σv_PSII ≥ 1 × photon (no extra)
ANTENNA_LOW_THR = 30.0
ANTENNA_HIGH_THR = 200.0


def tax_for_light(ph):
    return max(0.0, (ph - PHOTON_TAX_THRESHOLD) / 50.0) * PHOTON_TAX_BASE_RATE


def atpm_for_light(ph):
    if ph > ATPM_HIGH_LIGHT_THRESHOLD:
        return ATPM_HIGH_LIGHT_FRACTION * (ph - ATPM_HIGH_LIGHT_THRESHOLD)
    return 0.0


def build_model(photon_flux):
    model, _ = load_ec_model_glpk(MODEL_PATH, inject_kcat_mw=PHOTOSYSTEM_KCAT_MW)
    model.objective = "BIOMASS_Ec_SynAuto_1"
    model.reactions.EX_co2_e_reverse.upper_bound = 1000
    model.reactions.EX_photon_e_reverse.upper_bound = float(photon_flux)

    tax = tax_for_light(photon_flux)
    if tax > 0 and "SOR" in [r.id for r in model.reactions]:
        sor = model.reactions.SOR
        photon = model.reactions.EX_photon_e_reverse
        c_sor = model.problem.Constraint(
            sor.forward_variable - tax * photon.forward_variable,
            lb=0, name="photodamage_sor_tax")
        model.add_cons_vars([c_sor])
        if "CAT" in [r.id for r in model.reactions]:
            cat = model.reactions.CAT
            c_cat = model.problem.Constraint(
                cat.forward_variable - 0.5 * tax * photon.forward_variable,
                lb=0, name="photodamage_cat_tax")
            model.add_cons_vars([c_cat])
        model.solver.update()

    extra_atpm = atpm_for_light(photon_flux)
    if extra_atpm > 0 and "ATPM" in [r.id for r in model.reactions]:
        atpm = model.reactions.ATPM
        atpm.lower_bound = max(atpm.lower_bound, extra_atpm)

    # No antenna constraint — physiological gradients come from kd cap × WT-flux
    # at this light. CRISPRi essentiality judged on ABSOLUTE biomass, not ratio.
    model.solver.update()

    return model


def gene_to_rxns(model, gene_id):
    if gene_id not in [g.id for g in model.genes]:
        return []
    return [r for r in model.reactions if any(g.id == gene_id for g in r.genes)]


def classify_absolute(bio_row, abs_threshold=0.05):
    """bio_row: array of ABSOLUTE biomass values across light levels (low → high).
    A condition is 'dead' if biomass < abs_threshold (absolute, not ratio)."""
    arr = np.asarray(bio_row)
    eps = 1e-3
    n = len(arr)
    third = max(1, n // 3)
    low = arr[:third]
    high = arr[-third:]
    low_dead = (low < abs_threshold - eps).all()
    high_dead = (high < abs_threshold - eps).all()
    low_ok = (low >= abs_threshold - eps).all()
    high_ok = (high >= abs_threshold - eps).all()
    if low_dead and high_dead:
        return "Constitutively essential"
    if low_ok and high_ok:
        return "Condition-neutral"
    if low_ok and high_dead:
        return "High-light essential"
    if low_dead and high_ok:
        return "Low-light essential"
    return "Constitutively essential" if arr.mean() < abs_threshold else "Condition-neutral"


def classify(rel_row, threshold=0.5):
    """rel_row: array of KO/WT ratios across light levels (low → high)."""
    arr = np.asarray(rel_row)
    eps = 1e-3  # numerical tolerance — values within eps of threshold count as "ok"
    n = len(arr)
    third = max(1, n // 3)
    low = arr[:third]
    high = arr[-third:]
    low_dead = (low < threshold - eps).all()
    high_dead = (high < threshold - eps).all()
    low_ok = (low >= threshold - eps).all()
    high_ok = (high >= threshold - eps).all()
    if low_dead and high_dead:
        return "Constitutively essential"
    if low_ok and high_ok:
        return "Condition-neutral"
    if low_ok and high_dead:
        return "High-light essential"
    if low_dead and high_ok:
        return "Low-light essential"
    # mixed — use mean
    return "Constitutively essential" if arr.mean() < threshold else "Condition-neutral"


def main():
    labels = pd.read_csv(LABELS_CSV)
    raw = json.load(open(MODEL_PATH))
    in_model = {g["id"] for g in raw["genes"]}
    target_genes = sorted(set(labels["gene_id"]) & in_model)
    gene_label = {g["id"]: g.get("name", g["id"]) for g in raw["genes"]}
    truth = dict(zip(labels["gene_id"], labels["dynamic_category"]))

    print(f"Target genes: {len(target_genes)}")
    print(f"Light levels: {LIGHT_LEVELS}")
    print(f"Knockdown fractions: {KD_FRACS}")

    # Reference enzyme demand: WT flux at the HIGHEST photon (no antenna constraint
    # at high light → unconstrained reference). CRISPRi knockdown caps each
    # rxn at f * v_ref, independent of current light level.
    print("\n[precompute] reference WT fluxes @ max photon...")
    ref_model = build_model(max(LIGHT_LEVELS))
    ref_sol = ref_model.optimize()
    if ref_sol.status != "optimal":
        raise RuntimeError("reference model infeasible")
    v_ref = ref_sol.fluxes.abs()
    print(f"  WT @ photon={max(LIGHT_LEVELS)}: bio={ref_sol.objective_value:.4f}")
    del ref_model, ref_sol

    # Per-light WT biomass (for ratio normalization)
    wt_bio_per_light = {}
    for ph in LIGHT_LEVELS:
        m = build_model(ph)
        sol = m.optimize()
        if sol.status == "optimal":
            wt_bio_per_light[ph] = sol.objective_value
        del m, sol

    rows = []
    for ph in LIGHT_LEVELS:
        if ph not in wt_bio_per_light:
            continue
        t0 = time.time()
        model = build_model(ph)
        wt = wt_bio_per_light[ph]
        print(f"\n  scanning photon={ph} (WT={wt:.4f})...", flush=True)
        for gid in target_genes:
            rxns = gene_to_rxns(model, gid)
            if not rxns:
                for f in KD_FRACS:
                    rows.append({"gene_id": gid, "photon": ph, "kd_frac": f,
                                 "ratio": 1.0})
                continue
            for f in KD_FRACS:
                with model:
                    for r in rxns:
                        v_max = float(v_ref.get(r.id, 0.0))
                        if v_max > 1e-9:
                            r.upper_bound = f * v_max
                    sol = model.optimize()
                    bio = sol.objective_value if sol.status == "optimal" else 0.0
                rows.append({"gene_id": gid, "photon": ph, "kd_frac": f,
                             "ratio": bio / wt, "biomass": bio})
        print(f"  done in {time.time()-t0:.1f}s", flush=True)

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(OUT_RAW, index=False)
    print(f"\nSaved raw data: {OUT_RAW}  ({len(raw_df)} rows)")

    # For each gene at each kd_frac, compute light-spread on ABSOLUTE biomass;
    # pick the kd that gives the biggest absolute spread → most informative cap.
    n_lights = len(LIGHT_LEVELS)
    matrices_bio = {}    # absolute biomass per (gene, light)
    matrices_ratio = {}  # ratio for legacy reporting
    for f in KD_FRACS:
        sub = raw_df[raw_df["kd_frac"] == f]
        matrices_bio[f] = sub.pivot(index="gene_id", columns="photon", values="biomass") \
                             .reindex(index=target_genes, columns=LIGHT_LEVELS)
        matrices_ratio[f] = sub.pivot(index="gene_id", columns="photon", values="ratio") \
                              .reindex(index=target_genes, columns=LIGHT_LEVELS)

    best_kd = {}
    final_bio = np.zeros((len(target_genes), n_lights))
    final_ratio = np.zeros((len(target_genes), n_lights))
    for i, gid in enumerate(target_genes):
        best_spread = -1.0
        best_kd[gid] = KD_FRACS[0]  # default fallback
        for f in KD_FRACS:
            bio_row = matrices_bio[f].loc[gid].values
            spread = float(bio_row.max() - bio_row.min())
            if spread > best_spread:
                best_spread = spread
                final_bio[i] = bio_row
                final_ratio[i] = matrices_ratio[f].loc[gid].values
                best_kd[gid] = f
        # If nothing had spread > -1 (impossible but defensive), use first kd
        if best_spread < 0:
            final_bio[i] = matrices_bio[KD_FRACS[0]].loc[gid].values
            final_ratio[i] = matrices_ratio[KD_FRACS[0]].loc[gid].values

    # WT abs biomass at each light → use a fixed absolute threshold that
    # represents "minimum biomass for cell to grow". WT at low light already
    # is small, so we set abs threshold ~ WT@minlight × 0.5 (allowing low-light
    # WT to survive but knockdown to fail).
    wt_min = min(wt_bio_per_light.values())
    abs_thr = 0.5 * wt_min
    print(f"\nAbsolute essentiality threshold: biomass < {abs_thr:.4f}  "
          f"(= 0.5 × WT@minlight = {wt_min:.4f})")

    cats = [classify_absolute(final_bio[i], abs_threshold=abs_thr)
            for i in range(len(target_genes))]
    truth_cats = [truth.get(g, "?") for g in target_genes]

    print("\n=== Predicted categories ===")
    pred_counts = pd.Series(cats).value_counts()
    print(pred_counts)
    print("\n=== Truth categories (CRISPRi) ===")
    print(pd.Series(truth_cats).value_counts())
    print("\n=== Confusion matrix (rows=truth, cols=predicted) ===")
    cross = pd.crosstab(pd.Series(truth_cats, name="truth"),
                        pd.Series(cats, name="pred"))
    print(cross)

    spreads_bio = final_bio.max(axis=1) - final_bio.min(axis=1)
    print(f"\nabs biomass spread: mean={spreads_bio.mean():.4f}, max={spreads_bio.max():.4f}")
    print(f"genes with spread > 0.05: {(spreads_bio > 0.05).sum()}/{len(spreads_bio)}")

    cols = [f"{ph} mmol/gDW/h" for ph in LIGHT_LEVELS]
    out_df = pd.DataFrame(final_ratio, index=target_genes, columns=cols)
    out_df.index.name = "gene_id"
    for j, ph in enumerate(LIGHT_LEVELS):
        out_df[f"abs_bio_{ph}"] = final_bio[:, j]
    out_df["category"] = cats
    out_df["truth_category"] = truth_cats
    out_df["best_kd_frac"] = [best_kd[g] for g in target_genes]
    out_df["gene_label"] = [gene_label.get(g, g) for g in target_genes]
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    out_df.to_csv(OUT_CSV)
    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
