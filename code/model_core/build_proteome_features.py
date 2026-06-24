"""Build per-gene proteome features from Jahn 2018 supplementary mmc4.csv.

Source: Jahn et al. 2018 Cell Reports — quantitative proteome of Synechocystis
6803 across 5 light intensities (60, 100, 200, 300, 1000 µmol/m²/s) and 5
CO2 concentrations (0.15-1.0 µmol/L), 10 conditions total.

Per-gene features (CRISPRi-fitness-independent):
  - Per-condition mean abundance (10 dims, log-normalized)
  - HL/LL abundance ratio (1000 vs 60) — direct LLE/HLE signal
  - HL/ML/LL averages
  - Cross-condition std, max, min
  - Light-response slope (fit log(abundance) ~ light)
  - CO2-response slope
  - mass.fraction.norm at high light, low light, low CO2
  - psortB localization (one-hot subset for top categories)

Output: data/synechocystis_crispri_full/syn_323_proteome.npz
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

JAHN_CSV = "Synechocystis sp/1-s2.0-S2211124718314852-mmc4.csv"
MODEL_JSON = "Synechocystis sp/ecGEM_irr_enz_constraint.json"
LABEL_CSV = "Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv"
OUT_NPZ = "data/synechocystis_crispri_full/syn_323_proteome.npz"

LIGHT_CONDS = ["Light-60", "Light-100", "Light-200", "Light-300", "Light-1000"]
CO2_CONDS = ["CO2-0-15", "CO2-0-2", "CO2-0-3", "CO2-0-5", "CO2-1-0"]
ALL_CONDS = LIGHT_CONDS + CO2_CONDS

# Light values for slope fitting
LIGHT_VALS = {"Light-60": 60, "Light-100": 100, "Light-200": 200,
              "Light-300": 300, "Light-1000": 1000}
CO2_VALS = {"CO2-0-15": 0.15, "CO2-0-2": 0.20, "CO2-0-3": 0.30,
             "CO2-0-5": 0.50, "CO2-1-0": 1.00}


def main():
    print(f"[load] Jahn 2018 proteome from {JAHN_CSV}")
    df = pd.read_csv(JAHN_CSV)
    print(f"[load] {len(df)} rows, {df.protein.nunique()} unique proteins, "
          f"{df.condition.nunique()} conditions")

    # Use mean.mass.fraction.norm as the primary abundance metric:
    # it's already normalized + replicate-averaged + intensity-scaled.
    pivot_abund = df.pivot_table(index="protein", columns="condition",
                                  values="mean.mass.fraction.norm",
                                  aggfunc="mean")
    pivot_abund = pivot_abund.reindex(columns=ALL_CONDS)

    # Use mean_intensity for raw signal (log-transformed)
    pivot_int = df.pivot_table(index="protein", columns="condition",
                                values="mean_intensity", aggfunc="mean")
    pivot_int = pivot_int.reindex(columns=ALL_CONDS)
    log_int = np.log1p(pivot_int)

    # localization (psortB) - one-hot
    loc_per_protein = df.groupby("protein")["psortB_localization"].first()
    common_locs = ["Cytoplasmic", "CytoplasmicMembrane", "Periplasmic",
                    "OuterMembrane", "Extracellular", "Unknown"]

    # Build SGL_RS → legacy for projection onto CRISPRi targets
    raw = json.load(open(MODEL_JSON))
    sgl_to_legacy = {g["id"]: g.get("annotation", {}).get("refseq_old_locus_tag", "")
                     for g in raw["genes"]}
    labels = pd.read_csv(LABEL_CSV)
    target_genes = sorted(labels["gene_id"].unique())
    print(f"[target] {len(target_genes)} CRISPRi-labeled genes")

    feat_names = []
    feat_names += [f"abund_{c}" for c in ALL_CONDS]            # 10
    feat_names += [f"logint_{c}" for c in ALL_CONDS]            # 10
    feat_names += ["abund_HL_LL_ratio",                          # 1
                   "abund_HL_LL_log2fc",                         # 1
                   "abund_high_co2_low_co2_log2fc",              # 1
                   "abund_mean_light", "abund_mean_co2",         # 2
                   "abund_std_light", "abund_std_co2",           # 2
                   "abund_max_light", "abund_min_light",         # 2
                   "abund_log_slope_light",                      # 1
                   "abund_log_slope_co2",                        # 1
                   "logint_HL_LL_log2fc",                        # 1
                   "logint_mean_overall",                         # 1
                   "logint_cv"]                                   # 1
    feat_names += [f"loc_{l}" for l in common_locs]              # 6
    feat_names += ["has_proteome_data"]                          # 1
    n_feat = len(feat_names)
    print(f"[feat] {n_feat} features per gene")

    X = np.zeros((len(target_genes), n_feat), dtype=np.float32)
    n_matched = 0

    for i, sgl in enumerate(target_genes):
        legacy = sgl_to_legacy.get(sgl, "")
        if not legacy or legacy not in pivot_abund.index:
            continue

        col = 0
        # Per-condition abundance (10)
        a = pivot_abund.loc[legacy].fillna(0).values.astype(np.float32)
        X[i, col:col + len(ALL_CONDS)] = a; col += len(ALL_CONDS)

        # Per-condition log intensity (10)
        li = log_int.loc[legacy].fillna(0).values.astype(np.float32)
        X[i, col:col + len(ALL_CONDS)] = li; col += len(ALL_CONDS)

        # HL/LL ratio (using abundance)
        a_hl = pivot_abund.loc[legacy, "Light-1000"]
        a_ll = pivot_abund.loc[legacy, "Light-60"]
        ratio = (a_hl + 1e-9) / (a_ll + 1e-9) if pd.notna(a_hl) and pd.notna(a_ll) else 1.0
        X[i, col] = ratio; col += 1
        X[i, col] = np.log2(ratio + 1e-9); col += 1

        # CO2 max/min ratio
        a_lo_co2 = pivot_abund.loc[legacy, "CO2-0-15"]
        a_hi_co2 = pivot_abund.loc[legacy, "CO2-1-0"]
        if pd.notna(a_hi_co2) and pd.notna(a_lo_co2):
            X[i, col] = np.log2((a_hi_co2 + 1e-9) / (a_lo_co2 + 1e-9))
        col += 1

        # Mean / std across light vs CO2 series
        light_vals = pivot_abund.loc[legacy, LIGHT_CONDS].dropna().values
        co2_vals = pivot_abund.loc[legacy, CO2_CONDS].dropna().values
        X[i, col] = float(np.mean(light_vals)) if len(light_vals) else 0; col += 1
        X[i, col] = float(np.mean(co2_vals)) if len(co2_vals) else 0; col += 1
        X[i, col] = float(np.std(light_vals)) if len(light_vals) else 0; col += 1
        X[i, col] = float(np.std(co2_vals)) if len(co2_vals) else 0; col += 1
        X[i, col] = float(np.max(light_vals)) if len(light_vals) else 0; col += 1
        X[i, col] = float(np.min(light_vals)) if len(light_vals) else 0; col += 1

        # Light-response slope (log abundance vs log light)
        try:
            xs, ys = [], []
            for c in LIGHT_CONDS:
                v = pivot_abund.loc[legacy, c]
                if pd.notna(v) and v > 0:
                    xs.append(np.log(LIGHT_VALS[c]))
                    ys.append(np.log(v))
            if len(xs) >= 3:
                slope = np.polyfit(xs, ys, 1)[0]
                X[i, col] = slope
        except Exception:
            pass
        col += 1

        # CO2-response slope
        try:
            xs, ys = [], []
            for c in CO2_CONDS:
                v = pivot_abund.loc[legacy, c]
                if pd.notna(v) and v > 0:
                    xs.append(np.log(CO2_VALS[c]))
                    ys.append(np.log(v))
            if len(xs) >= 3:
                slope = np.polyfit(xs, ys, 1)[0]
                X[i, col] = slope
        except Exception:
            pass
        col += 1

        # log-intensity HL/LL ratio
        li_hl = log_int.loc[legacy, "Light-1000"]
        li_ll = log_int.loc[legacy, "Light-60"]
        if pd.notna(li_hl) and pd.notna(li_ll):
            X[i, col] = li_hl - li_ll  # log2 fc on log-scale
        col += 1

        # log-intensity mean & CV across all conditions
        all_li = log_int.loc[legacy].dropna().values
        if len(all_li):
            X[i, col] = float(np.mean(all_li)); col += 1
            X[i, col] = float(np.std(all_li) / (np.mean(all_li) + 1e-9)); col += 1
        else:
            col += 2

        # Localization one-hot
        loc = loc_per_protein.get(legacy, "Unknown")
        for l in common_locs:
            X[i, col] = 1.0 if loc == l else 0.0
            col += 1

        # Has proteome data flag
        X[i, col] = 1.0
        n_matched += 1

    print(f"[match] {n_matched}/{len(target_genes)} target genes have Jahn proteome data")

    Path(OUT_NPZ).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, X=X,
                        gene_order=np.array(target_genes),
                        feat_names=np.array(feat_names))
    print(f"[save] {OUT_NPZ}, shape={X.shape}")

    # Coverage by class
    label_map = dict(zip(labels["gene_id"], labels["dynamic_category"]))
    from collections import defaultdict
    cov = defaultdict(int); total = defaultdict(int)
    has_data = X[:, -1] > 0  # has_proteome_data flag
    for i, sgl in enumerate(target_genes):
        cat = label_map.get(sgl, "?")
        total[cat] += 1
        if has_data[i]:
            cov[cat] += 1
    print("[coverage by class]")
    for cat in sorted(total):
        print(f"  {cat:<28s} {cov[cat]}/{total[cat]} = {cov[cat]/total[cat]*100:.0f}%")


if __name__ == "__main__":
    main()
