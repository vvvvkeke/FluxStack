"""Full 322-gene × multi-light scan using proteome allocation overlay.

Generates the per-gene × per-light KO/WT ratio matrix using the diel +
proteome-allocation overlay that produces real LLE physics (validated on
psbD/psbB/apcB/atpA/rpoA).

Output: fig3b_ecfba_proteome_alloc_heatmap.csv  (same schema as the
existing fig3b_*_heatmap.csv family — predicted category, truth category,
best_kd_frac, gene_label, plus per-light ratio columns).

Runtime expectation: ~10s build + (322 genes × 6 lights × 3 kd_fractions
× ~0.2s/LP) ≈ 20 min on GLPK single-threaded.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import cobra
cobra.Configuration().solver = "glpk"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from run_diel_ecfba_light_gradient import (
    load_ec_model_glpk, patch_diel_module, PHOTOSYSTEM_KCAT_MW,
)
from proteome_allocation_diel import (
    AllocationConfig,
    add_proteome_allocation_constraints,
    apply_crispri_kd,
    compute_native_enzyme_mass,
)

BASE = "Synechocystis sp"
MODEL_PATH = os.path.join(BASE, "ecGEM_irr_enz_constraint.json")
LABELS_CSV = os.path.join(BASE, "figures/source_data/fig3b_essentiality_heatmap.csv")
OUT_CSV = os.path.join(BASE, "final", "test", "prism", "heatmap",
                       "fig3b_ecfba_proteome_alloc_heatmap.csv")
OUT_RAW = "/home/huangjiesheng/flux_sampling/_proteome_alloc_raw.csv"

LIGHT_LEVELS = [10, 20, 30, 50, 75, 100, 130, 160, 200, 240, 280, 300]
KD_FRACS = [0.0, 0.10, 0.30]
THRESHOLD_ESS = 0.10   # ratio < THRESHOLD_ESS → "dead" at that light

patch_diel_module()
from diel_ecfba import DielConfig, DielModelBuilder


def build_diel_at_light(photon: float) -> cobra.Model:
    bm, md = load_ec_model_glpk(MODEL_PATH, inject_kcat_mw=PHOTOSYSTEM_KCAT_MW)
    cfg = DielConfig()
    cfg.PHOTON_UPTAKE_DAY = float(photon)
    cfg.NIGHT_MAINTENANCE_FRACTION = 0.05
    diel = DielModelBuilder(bm, md, cfg).build()
    diel.solver = "glpk"
    for r in diel.reactions:
        if r.upper_bound > 1000:
            r.upper_bound = 1000
        if r.lower_bound < -1000:
            r.lower_bound = -1000
    return diel


def classify(ratios, threshold=THRESHOLD_ESS, kd_frac=None, modellable=True):
    """Classify a per-light KO/WT ratio curve into the 4 CRISPRi classes.

    Strategy (priority order):
      1. condition-specific drop (spread > 0.20):
           low-high comparison → HLE (high-light drops) or LLE (low-light drops)
      2. all values < threshold → LIE
      3. all values ≥ 0.90 (essentially WT) → LINE
      4. else (intermediate flat at e.g. 0.3) → LIE if mean<0.5 else LINE
    """
    arr = np.asarray(ratios, dtype=float)
    spread = float(arr.max() - arr.min())
    n = len(arr)
    third = max(1, n // 3)
    low_mean = arr[:third].mean()
    high_mean = arr[-third:].mean()

    # 1. Condition-specific response (clear gradient across light)
    if spread > 0.20:
        if high_mean < low_mean - 0.10:
            return "High-light essential"
        if low_mean < high_mean - 0.10:
            return "Low-light essential"
        # spread > 0.20 but direction unclear → noisy intermediate
        return "Constitutively essential" if arr.mean() < 0.5 else "Condition-neutral"

    # 2. Always essential (suppressed across all lights)
    if (arr < threshold).all():
        return "Constitutively essential"

    # 3. Truly LINE only when KO is nearly invisible
    if (arr >= 0.90).all():
        return "Condition-neutral"

    # 4. Intermediate flat (e.g. all 0.3 — strong KD effect but light-independent)
    return "Constitutively essential" if arr.mean() < 0.5 else "Condition-neutral"


def main():
    raw = json.load(open(MODEL_PATH))
    kcat_mw = {r["id"]: float(r["kcat_MW"]) for r in raw["reactions"]
               if r.get("kcat_MW")}
    for rid, kw in PHOTOSYSTEM_KCAT_MW.items():
        kcat_mw.setdefault(rid, kw)

    labels = pd.read_csv(LABELS_CSV)
    in_model = {g["id"] for g in raw["genes"]}
    target_genes = sorted(set(labels["gene_id"]) & in_model)
    gene_label = {g["id"]: g.get("name", g["id"]) for g in raw["genes"]}
    truth = dict(zip(labels["gene_id"], labels["dynamic_category"]))

    print(f"Target genes : {len(target_genes)}")
    print(f"Light levels : {LIGHT_LEVELS}")
    print(f"KD fractions : {KD_FRACS}")

    cfg = AllocationConfig(
        phi_antenna_max=0.35,       # strong LLE bite at low light
        phi_antenna_min=0.0,        # floor reaches 0 at high light → KD rescuable → LLE
        ph_antenna_low=10.0,
        ph_antenna_high=200.0,
        add_npq=True,
        force_photon_uptake=False,
        add_high_light_atpm=True,
        atpm_high_light_threshold=100.0,   # back to 100 — HLE onset
        atpm_high_light_slope=0.10,        # back to 0.10 — strong enough HLE bite
    )

    # Per-light models (built once each, reused for all genes / fractions)
    print("\nBuilding diel + overlay at each light level...")
    models = {}
    wt_by_light = {}
    wt_fluxes_by_light = {}
    for ph in LIGHT_LEVELS:
        t = time.time()
        m = build_diel_at_light(ph)
        add_proteome_allocation_constraints(
            m, kcat_mw, photon_day=ph, photon_night=0.0,
            cfg=cfg, is_diel=True,
        )
        sol = m.optimize()
        wt = sol.objective_value if sol.status == "optimal" else 0.0
        if wt <= 1e-9:
            print(f"  photon={ph:>3d}: WT INFEASIBLE ({sol.status}), skipping",
                  flush=True)
            continue
        models[ph] = m
        wt_by_light[ph] = wt
        wt_fluxes_by_light[ph] = sol.fluxes.to_dict()
        print(f"  photon={ph:>3d}: WT={wt:.4f}  ({time.time()-t:.1f}s)",
              flush=True)

    if not models:
        raise RuntimeError("No viable light levels")

    available_lights = sorted(models.keys())

    # Scan
    rows = []
    t_start = time.time()
    for gi, gid in enumerate(target_genes, 1):
        for ph in available_lights:
            m = models[ph]
            wt_f = wt_fluxes_by_light[ph]
            e_native = compute_native_enzyme_mass(m, gid, kcat_mw, wt_f)
            for f in KD_FRACS:
                with m:
                    apply_crispri_kd(m, gid, f, kcat_mw,
                                     e_native=e_native, wt_fluxes=wt_f)
                    sol = m.optimize()
                    bio = sol.objective_value if sol.status == "optimal" else 0.0
                rows.append({
                    "gene_id": gid, "photon": ph, "kd_frac": f,
                    "biomass": bio, "ratio": bio / wt_by_light[ph],
                })
        if gi % 20 == 0:
            elapsed = time.time() - t_start
            eta = elapsed / gi * (len(target_genes) - gi)
            print(f"  [{gi:>3d}/{len(target_genes)}] elapsed={elapsed/60:.1f}m  "
                  f"ETA={eta/60:.1f}m", flush=True)

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(OUT_RAW, index=False)
    print(f"\nSaved raw: {OUT_RAW} ({len(raw_df)} rows)")

    # For each gene, pick the most-informative kd_frac response curve.
    #
    # Selection rule (priority order):
    #   1. If any KD level gives a CONDITION-SPECIFIC curve (light spread > 0.05),
    #      pick that kd — this captures HLE / LLE physics.
    #   2. Otherwise, if f=0.0 produces all-zero (LIE signal), pick that.
    #   3. Otherwise, fall back to the smallest f (= largest knockdown bite).
    final_rows = []
    for gid in target_genes:
        sub = raw_df[raw_df["gene_id"] == gid]
        curves = {}
        for f in KD_FRACS:
            piv = sub[sub["kd_frac"] == f].set_index("photon")["ratio"]
            curves[f] = np.array([piv.get(ph, np.nan) for ph in available_lights])

        # Strategy 1: any kd with light spread > 0.05?
        cond_specific = [(f, c) for f, c in curves.items()
                         if float(np.nanmax(c) - np.nanmin(c)) > 0.05]
        if cond_specific:
            best_f, best_ratios = max(
                cond_specific,
                key=lambda fc: float(np.nanmax(fc[1]) - np.nanmin(fc[1])),
            )
        # Strategy 2: f=0.0 all-zero → LIE
        elif 0.0 in curves and (curves[0.0] < THRESHOLD_ESS).all():
            best_f, best_ratios = 0.0, curves[0.0]
        # Strategy 3: smallest f
        else:
            best_f = min(KD_FRACS)
            best_ratios = curves[best_f]

        best_spread = float(np.nanmax(best_ratios) - np.nanmin(best_ratios))
        cat = classify(best_ratios, kd_frac=best_f)
        final_rows.append({
            "gene_id": gid,
            **{f"{ph} mmol/gDW/h": best_ratios[i]
               for i, ph in enumerate(available_lights)},
            "category": cat,
            "truth_category": truth.get(gid, "?"),
            "best_kd_frac": best_f,
            "spread": best_spread,
            "gene_label": gene_label.get(gid, gid),
        })

    out_df = pd.DataFrame(final_rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)

    print(f"\n=== Predicted vs truth ===")
    ORDER = ["Constitutively essential", "High-light essential",
             "Low-light essential", "Condition-neutral"]
    ct = pd.crosstab(out_df["truth_category"], out_df["category"]) \
        .reindex(index=ORDER, columns=ORDER, fill_value=0)
    print(ct)
    acc = (out_df["category"] == out_df["truth_category"]).mean()
    print(f"\nAccuracy: {acc:.3f}")
    for c in ORDER:
        if c in ct.index:
            total = ct.loc[c].sum()
            correct = ct.loc[c, c] if c in ct.columns else 0
            if total > 0:
                print(f"  {c[:25]:25s}: {correct}/{total} = {correct/total*100:.0f}% recall")

    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
