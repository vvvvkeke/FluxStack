"""Hybrid-label multi-light proteome-allocation knockdown flux sampling.

This is the same sampling model as multi_light_alloc_sampling.py, but the gene
scope and labels come from the Hybrid threshold label table rather than the
old 2023-only fig3b table.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cobra
import numpy as np
import pandas as pd

cobra.Configuration().solver = "glpk"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from cobra.manipulation import knock_out_model_genes

from proteome_allocation_diel import (
    AllocationConfig,
    add_proteome_allocation_constraints,
    apply_crispri_kd,
    compute_native_enzyme_mass,
)
from run_diel_ecfba_light_gradient import (
    PHOTOSYSTEM_KCAT_MW,
    load_ec_model_glpk,
    patch_diel_module,
)


MODEL_PATH = "/home/huangjiesheng/flux_sampling/Synechocystis sp/ecGEM_irr_enz_constraint.json"
LABELS_CSV = "/home/huangjiesheng/flux_sampling/Synechocystis sp/yao2020_crispri/hybrid_threshold_m1p5_fluxstack_labels.csv"
DEFAULT_LIGHT_LEVELS = [10, 30, 50, 75, 100, 130, 160, 200, 250, 300]
DEFAULT_N_PER_LIGHT = 10
DEFAULT_OUT_DIR = "data/synechocystis_crispri_full"
DEFAULT_PREFIX = "syn_hybrid_m1p5_alloc"
SHORT = ["LIE", "LLE", "HLE", "LINE"]
CLASS_MAP = {c: i for i, c in enumerate(SHORT)}


patch_diel_module()
from diel_ecfba import DielConfig, DielModelBuilder


def add_photodamage_tax(
    model: cobra.Model,
    photon: float,
    threshold: float = 30.0,
    base_rate: float = 0.005,
    cat_factor: float = 0.5,
) -> dict:
    tax_rate = max(0.0, (float(photon) - threshold) / 100.0) * base_rate
    if tax_rate <= 0:
        return {}

    added = {}
    photon_id = "EX_photon_e_reverse_Day"
    if not model.reactions.has_id(photon_id):
        return added
    photon_var = model.reactions.get_by_id(photon_id).forward_variable

    if model.reactions.has_id("SOR_Day"):
        sor = model.reactions.get_by_id("SOR_Day")
        cons = model.problem.Constraint(
            sor.forward_variable - tax_rate * photon_var,
            lb=0,
            name="photodamage_sor_tax_Day",
        )
        model.add_cons_vars([cons])
        added["photodamage_sor_tax_Day"] = tax_rate

    if model.reactions.has_id("CAT_Day"):
        cat = model.reactions.get_by_id("CAT_Day")
        cons = model.problem.Constraint(
            cat.forward_variable - cat_factor * tax_rate * photon_var,
            lb=0,
            name="photodamage_cat_tax_Day",
        )
        model.add_cons_vars([cons])
        added["photodamage_cat_tax_Day"] = cat_factor * tax_rate

    model.solver.update()
    return added


def build_overlay_diel(
    photon: float,
    kcat_mw: dict,
    alloc_cfg: AllocationConfig,
    sink_cap: float = 1000.0,
    photodamage_threshold: float = 30.0,
    photodamage_base_rate: float = 0.005,
) -> cobra.Model:
    bm, md = load_ec_model_glpk(MODEL_PATH, inject_kcat_mw=PHOTOSYSTEM_KCAT_MW)
    cfg = DielConfig()
    cfg.PHOTON_UPTAKE_DAY = float(photon)
    cfg.NIGHT_MAINTENANCE_FRACTION = 0.05
    diel = DielModelBuilder(bm, md, cfg).build()
    diel.solver = "glpk"
    for rxn in diel.reactions:
        if rxn.upper_bound > sink_cap:
            rxn.upper_bound = sink_cap
        if rxn.lower_bound < -sink_cap:
            rxn.lower_bound = -sink_cap
    add_proteome_allocation_constraints(
        diel,
        kcat_mw,
        photon_day=photon,
        photon_night=0.0,
        cfg=alloc_cfg,
        is_diel=True,
    )
    add_photodamage_tax(
        diel,
        photon=photon,
        threshold=photodamage_threshold,
        base_rate=photodamage_base_rate,
    )
    return diel


def biomass_perturbed_fba(
    model: cobra.Model,
    rng,
    perturb_scale: float = 0.01,
    n_perturb: int = 50,
) -> np.ndarray:
    n_rxns = len(model.reactions)
    bio_day = model.reactions.get_by_id("BIOMASS_Ec_SynAuto_1_Day").forward_variable
    bio_night = model.reactions.get_by_id("BIOMASS_Ec_SynAuto_1_Night").forward_variable

    idx = rng.choice(n_rxns, size=min(n_perturb, n_rxns), replace=False)
    coeffs = rng.standard_normal(len(idx))
    coeffs *= perturb_scale / (np.linalg.norm(coeffs) + 1e-12)

    saved_obj = model.objective
    obj = model.problem.Objective(0, direction="max")
    model.objective = obj
    linear_coeffs = {bio_day: 0.5, bio_night: 0.5}
    for i, coef in zip(idx, coeffs):
        var = model.reactions[i].forward_variable
        linear_coeffs[var] = linear_coeffs.get(var, 0.0) + float(coef)
    model.objective.set_linear_coefficients(linear_coeffs)
    try:
        sol = model.optimize()
        if sol.status != "optimal":
            return np.zeros(n_rxns)
        return sol.fluxes.values
    finally:
        model.objective = saved_obj


def sample_one_gene_multi_light(
    diel_models,
    gene_id: str,
    n_per_light: int,
    seed_base: int,
    kcat_mw: dict,
    perturbation: str,
    kd_frac: float,
):
    chunks = []
    ratios = []
    gene_present_cache = None
    for li, (photon, diel, wt_bio, wt_fluxes) in enumerate(diel_models):
        rng = np.random.default_rng(seed_base + li * 1009 + 7919)
        if gene_present_cache is None:
            gene_present_cache = gene_id in {g.id for g in diel.genes}

        with diel:
            if gene_present_cache:
                if perturbation == "knockout":
                    knock_out_model_genes(diel, [gene_id])
                else:
                    e_native = compute_native_enzyme_mass(diel, gene_id, kcat_mw, wt_fluxes)
                    apply_crispri_kd(
                        diel,
                        gene_id,
                        kd_frac,
                        kcat_mw,
                        e_native=e_native,
                        wt_fluxes=wt_fluxes,
                    )
            kd_sol = diel.optimize()
            kd_bio = kd_sol.objective_value if kd_sol.status == "optimal" else 0.0
            ratio = kd_bio / wt_bio if wt_bio > 1e-9 else 0.0
            ratios.append(ratio)

            chunk = np.zeros((n_per_light, len(diel.reactions)))
            if kd_bio > 1e-9:
                for sample_i in range(n_per_light):
                    chunk[sample_i] = biomass_perturbed_fba(diel, rng)
            chunks.append(chunk)
    return np.vstack(chunks), np.asarray(ratios)


def load_hybrid_labels(labels_csv: str, max_genes: int | None, seed: int) -> pd.DataFrame:
    raw = json.load(open(MODEL_PATH))
    in_model = {g["id"] for g in raw["genes"]}
    labels = pd.read_csv(labels_csv)
    labels = labels[labels["gene_id"].isin(in_model)].copy()
    labels = labels[labels["threshold_class_short"].isin(CLASS_MAP)].copy()
    labels["y"] = labels["threshold_class_short"].map(CLASS_MAP).astype(int)
    labels = labels.sort_values(["threshold_class_short", "gene_id"]).reset_index(drop=True)
    if max_genes is not None and max_genes < len(labels):
        labels = (
            labels.groupby("threshold_class_short", group_keys=False)
            .sample(frac=1.0, random_state=seed)
            .head(max_genes)
            .sort_values(["threshold_class_short", "gene_id"])
            .reset_index(drop=True)
        )
    return labels


def subset_chunk(labels: pd.DataFrame, n_chunks: int, chunk_index: int) -> pd.DataFrame:
    if n_chunks <= 1:
        return labels
    if chunk_index < 0 or chunk_index >= n_chunks:
        raise ValueError(f"chunk_index must be in [0, {n_chunks - 1}], got {chunk_index}")
    labels = labels.reset_index(drop=True).copy()
    keep = (np.arange(len(labels)) % n_chunks) == chunk_index
    return labels.loc[keep].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels_csv", default=LABELS_CSV)
    parser.add_argument("--max_genes", type=int, default=None)
    parser.add_argument("--n_chunks", type=int, default=1)
    parser.add_argument("--chunk_index", type=int, default=0)
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--n_per_light", type=int, default=DEFAULT_N_PER_LIGHT)
    parser.add_argument("--lights", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perturbation", choices=["knockdown", "knockout"], default="knockdown")
    parser.add_argument("--kd_frac", type=float, default=0.30)
    parser.add_argument("--force_photon_uptake", action="store_true", default=True)
    parser.add_argument("--no_force_photon_uptake", dest="force_photon_uptake", action="store_false")
    parser.add_argument("--atpm_high_light_slope", type=float, default=0.05)
    parser.add_argument("--photodamage_threshold", type=float, default=30.0)
    parser.add_argument("--photodamage_base_rate", type=float, default=0.005)
    args = parser.parse_args()

    light_levels = (
        [float(x) for x in args.lights.split(",")] if args.lights else DEFAULT_LIGHT_LEVELS
    )
    total_per_gene = args.n_per_light * len(light_levels)
    print(f"[cfg] labels      = {args.labels_csv}")
    print(f"[cfg] prefix      = {args.prefix}")
    print(f"[cfg] lights      = {light_levels}")
    print(f"[cfg] n_per_light = {args.n_per_light}  (total {total_per_gene} samples / gene)")
    print(f"[cfg] perturbation = {args.perturbation}  kd_frac={args.kd_frac}")
    print(f"[cfg] force_photon_uptake = {args.force_photon_uptake}")
    print(f"[cfg] atpm_high_light_slope = {args.atpm_high_light_slope}")
    print(f"[cfg] photodamage_base_rate = {args.photodamage_base_rate}")

    labels_all = load_hybrid_labels(args.labels_csv, args.max_genes, args.seed)
    labels = subset_chunk(labels_all, args.n_chunks, args.chunk_index)
    target_genes = labels["gene_id"].tolist()
    gene_to_y = dict(zip(labels["gene_id"], labels["y"]))
    print(f"[cfg] target genes = {len(target_genes)}")
    if args.n_chunks > 1:
        print(
            f"[cfg] chunk       = {args.chunk_index + 1}/{args.n_chunks} "
            f"(full target set {len(labels_all)} genes)"
        )
    print(f"[cfg] label distribution: {labels['threshold_class_short'].value_counts().to_dict()}")

    raw = json.load(open(MODEL_PATH))
    kcat_mw = {r["id"]: float(r["kcat_MW"]) for r in raw["reactions"] if r.get("kcat_MW")}
    for rid, kw in PHOTOSYSTEM_KCAT_MW.items():
        kcat_mw.setdefault(rid, kw)

    alloc_cfg = AllocationConfig(
        phi_antenna_max=0.35,
        phi_antenna_min=0.0,
        ph_antenna_low=10.0,
        ph_antenna_high=200.0,
        add_npq=True,
        force_photon_uptake=args.force_photon_uptake,
        add_high_light_atpm=True,
        atpm_high_light_threshold=100.0,
        atpm_high_light_slope=args.atpm_high_light_slope,
    )
    print(f"\n[build] constructing {len(light_levels)} overlay-diel models...")
    diel_models = []
    build_start = time.time()
    for photon in light_levels:
        t0 = time.time()
        diel = build_overlay_diel(
            photon,
            kcat_mw,
            alloc_cfg,
            photodamage_threshold=args.photodamage_threshold,
            photodamage_base_rate=args.photodamage_base_rate,
        )
        sol = diel.optimize()
        wt_bio = sol.objective_value if sol.status == "optimal" else 0.0
        print(f"  photon={photon:>5}: WT={wt_bio:.4f}  ({time.time() - t0:.1f}s)")
        if wt_bio <= 1e-9:
            print("    [warn] infeasible, skipping")
            continue
        wt_fluxes = sol.fluxes.to_dict() if sol.status == "optimal" else {}
        diel_models.append((photon, diel, wt_bio, wt_fluxes))
    print(f"[build] total {time.time() - build_start:.1f}s  ({len(diel_models)} viable lights)")
    if not diel_models:
        raise RuntimeError("no viable lights")

    rxn_ids = [r.id for r in diel_models[0][1].reactions]
    print(f"[cfg] feature dim = {len(rxn_ids)} reactions")

    out_dir = Path(args.out_dir)
    ckpt_dirs = {}
    for class_id, short in enumerate(SHORT):
        checkpoint_dir = out_dir / f"{args.prefix}_{short}_checkpoint"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dirs[class_id] = checkpoint_dir

    labels_all.to_csv(out_dir / f"{args.prefix}_labels_used.csv", index=False)
    np.savez(
        out_dir / f"{args.prefix}_metadata.npz",
        reaction_ids=np.array(rxn_ids),
        light_levels=np.array(light_levels),
        n_per_light=args.n_per_light,
        perturbation=args.perturbation,
        kd_frac=args.kd_frac,
        force_photon_uptake=args.force_photon_uptake,
        atpm_high_light_slope=args.atpm_high_light_slope,
        photodamage_threshold=args.photodamage_threshold,
        photodamage_base_rate=args.photodamage_base_rate,
        label_source=args.labels_csv,
        class_order=np.array(SHORT),
        gene_scope="hybrid_threshold_m1p5_four_class",
    )

    ratios_log = []
    failed = []
    run_start = time.time()
    completed_existing = 0
    for gene_i, gene_id in enumerate(target_genes, 1):
        class_id = int(gene_to_y[gene_id])
        out_npz = ckpt_dirs[class_id] / f"{gene_id}.npz"
        if out_npz.exists():
            completed_existing += 1
            continue

        try:
            samples, ratios = sample_one_gene_multi_light(
                diel_models,
                gene_id,
                args.n_per_light,
                seed_base=args.seed + gene_i * 31,
                kcat_mw=kcat_mw,
                perturbation=args.perturbation,
                kd_frac=args.kd_frac,
            )
        except Exception as exc:
            print(f"[{gene_i}/{len(target_genes)}] {gene_id}: FAILED {exc}", flush=True)
            failed.append({"gene_id": gene_id, "reason": str(exc)})
            continue

        np.savez_compressed(
            out_npz,
            x=samples,
            y=np.full(samples.shape[0], class_id, dtype=int),
            z=np.array([gene_id] * samples.shape[0]),
            ratios=ratios,
        )
        ratios_log.append(
            {
                "gene_id": gene_id,
                "class": SHORT[class_id],
                "class_id": class_id,
                "perturbation": args.perturbation,
                "kd_frac": args.kd_frac if args.perturbation == "knockdown" else 0.0,
                "median_ratio": float(np.median(ratios)),
                **{f"r_ph{int(p)}": r for (p, _, _, _), r in zip(diel_models, ratios)},
            }
        )

        if gene_i % 10 == 0 or gene_i <= 5:
            elapsed = time.time() - run_start
            done_now = len(ratios_log)
            avg = elapsed / max(done_now, 1)
            remaining = len(target_genes) - gene_i
            eta = remaining * avg
            print(
                f"[{gene_i}/{len(target_genes)}] {gene_id}: class={SHORT[class_id]} "
                f"med_r={np.median(ratios):.3f} "
                f"({elapsed / 60:.1f}m elapsed, ETA {eta / 60:.1f}m)",
                flush=True,
            )

    if args.n_chunks > 1:
        ratios_path = out_dir / f"{args.prefix}_ratios_chunk{args.chunk_index:02d}of{args.n_chunks:02d}.csv"
    else:
        ratios_path = out_dir / f"{args.prefix}_ratios.csv"
    new_ratios = pd.DataFrame(ratios_log)
    if ratios_path.exists():
        old_ratios = pd.read_csv(ratios_path)
        merged = pd.concat([old_ratios, new_ratios], ignore_index=True)
        if "gene_id" in merged.columns:
            merged = merged.drop_duplicates("gene_id", keep="last")
        merged.to_csv(ratios_path, index=False)
    else:
        new_ratios.to_csv(ratios_path, index=False)

    if failed:
        pd.DataFrame(failed).to_csv(out_dir / f"{args.prefix}_failed.csv", index=False)
    print(
        f"\n[done] wrote {len(ratios_log)} new gene checkpoints "
        f"({completed_existing} already existed) in {(time.time() - run_start) / 60:.1f} min"
    )
    print(f"[save] {ratios_path}")


if __name__ == "__main__":
    main()
