#!/usr/bin/env python3
"""Hybrid-label baselines: plain FBA and label-blind NoEC-FCL sampling.

Outputs are deliberately label-neutral except for the final evaluation files.
The FCL sampling checkpoint does not store CRISPRi class labels.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path

import cobra
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

cobra.Configuration().solver = "glpk"

BASE = Path("/home/huangjiesheng/flux_sampling")
MODEL = BASE / "Synechocystis sp/ecGEM_irr_enz_constraint.json"
LABELS = BASE / "Synechocystis sp/yao2020_crispri/hybrid_threshold_m1p5_fluxstack_labels.csv"
OUT_DIR = BASE / "Synechocystis sp/final/hybrid_baselines"

SHORT = ["LIE", "LLE", "HLE", "LINE"]
CLASS_TO_ID = {c: i for i, c in enumerate(SHORT)}
ESSENTIAL_THRESHOLD = 0.10


def setup_model(model: cobra.Model) -> cobra.Model:
    model.solver = "glpk"
    for biomass_id in [
        "BIOMASS_Ec_SynAuto_1",
        "BIOMASS_Ec_SynAuto",
        "BIOMASS_Ec_SynMixo_1",
        "BIOMASS_Ec_SynHetero_1",
    ]:
        if model.reactions.has_id(biomass_id):
            model.objective = biomass_id
            break
    for rxn in model.exchanges:
        rid = rxn.id.lower()
        if "co2" in rid and "reverse" not in rid:
            rxn.lower_bound = -3.7
        if "photon" in rid and "reverse" not in rid:
            rxn.lower_bound = -1000
        if "glc" in rid and "reverse" not in rid:
            rxn.lower_bound = 0
    return model


def load_hybrid_labels() -> pd.DataFrame:
    df = pd.read_csv(LABELS)
    df = df[df["threshold_class_short"].isin(CLASS_TO_ID)].copy()
    df["y"] = df["threshold_class_short"].map(CLASS_TO_ID).astype(int)
    return df.sort_values("gene_id").reset_index(drop=True)


def score_predictions(y_true: np.ndarray, pred: np.ndarray, method: str, n_missing: int = 0) -> dict:
    per = f1_score(y_true, pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    return {
        "method": method,
        "n_genes": int(len(y_true)),
        "n_missing_genes": int(n_missing),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro", labels=[0, 1, 2, 3], zero_division=0),
        "weighted_f1": f1_score(y_true, pred, average="weighted", labels=[0, 1, 2, 3], zero_division=0),
        "f1_LIE": per[0],
        "f1_LLE": per[1],
        "f1_HLE": per[2],
        "f1_LINE": per[3],
    }


def run_plain_fba(labels: pd.DataFrame, out_dir: Path) -> None:
    pred_path = out_dir / "hybrid_plain_fba_predictions.csv"
    metrics_path = out_dir / "hybrid_plain_fba_metrics.csv"
    cm_path = out_dir / "hybrid_plain_fba_confusion.csv"
    if pred_path.exists() and metrics_path.exists():
        print(f"[fba] existing {pred_path}")
        return

    model = setup_model(cobra.io.load_json_model(str(MODEL)))
    wt = model.optimize()
    if wt.status != "optimal" or wt.objective_value <= 0:
        raise RuntimeError(f"WT FBA failed: {wt.status} {wt.objective_value}")
    wt_biomass = float(wt.objective_value)
    model_genes = {g.id for g in model.genes}

    rows = []
    for i, row in enumerate(labels.itertuples(index=False), 1):
        gene = str(row.gene_id)
        if i <= 5 or i % 50 == 0:
            print(f"[fba] {i}/{len(labels)} {gene}", flush=True)
        if gene not in model_genes:
            status = "missing_gene"
            ko_biomass = np.nan
            rel = np.nan
            binary = -1
        else:
            with model:
                model.genes.get_by_id(gene).knock_out()
                sol = model.optimize()
                status = sol.status
                ko_biomass = float(sol.objective_value) if sol.status == "optimal" else 0.0
                rel = ko_biomass / wt_biomass if wt_biomass > 0 else 0.0
                binary = 0 if rel < ESSENTIAL_THRESHOLD else 1
        pred = 0 if binary == 0 else 3
        rows.append({
            "gene_id": gene,
            "true_label": int(row.y),
            "true_class": row.threshold_class_short,
            "threshold_label_source": getattr(row, "threshold_label_source", ""),
            "fba_binary_prediction": int(binary),
            "prediction": int(pred),
            "pred_class": SHORT[int(pred)],
            "wt_biomass": wt_biomass,
            "ko_biomass": ko_biomass,
            "relative_biomass": rel,
            "essential_threshold_relative_biomass": ESSENTIAL_THRESHOLD,
            "status": status,
            "method": "Hybrid plain FBA KO mapped to LIE/LINE",
            "correct": int(row.y) == int(pred),
        })

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(pred_path, index=False)
    ok = pred_df[pred_df["fba_binary_prediction"] >= 0].copy()
    y = ok["true_label"].to_numpy(int)
    p = ok["prediction"].to_numpy(int)
    metrics = score_predictions(y, p, "Hybrid plain FBA KO mapped to LIE/LINE", int((pred_df["status"] == "missing_gene").sum()))
    metrics["wt_biomass"] = wt_biomass
    metrics["essential_threshold_relative_biomass"] = ESSENTIAL_THRESHOLD
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    cm = pd.DataFrame(
        confusion_matrix(y, p, labels=[0, 1, 2, 3]),
        index=[f"true_{c}" for c in SHORT],
        columns=[f"pred_{c}" for c in SHORT],
    )
    cm.to_csv(cm_path)
    print(pd.DataFrame([metrics]).to_string(index=False))
    print(cm.to_string())


def biomass_perturbed_fba(model: cobra.Model, rng, perturb_scale: float = 0.01, n_perturb: int = 50) -> np.ndarray:
    n_rxns = len(model.reactions)
    idx = rng.choice(n_rxns, size=min(n_perturb, n_rxns), replace=False)
    coeffs = rng.standard_normal(len(idx))
    coeffs *= perturb_scale / (np.linalg.norm(coeffs) + 1e-12)
    saved_obj = model.objective
    obj = model.problem.Objective(0, direction="max")
    model.objective = obj
    coeff_map = {}
    # Preserve the original biomass objective as the dominant term.
    for rxn, coef in saved_obj.expression.as_coefficients_dict().items():
        coeff_map[rxn] = float(coef)
    if not coeff_map:
        biomass_rxn = next(iter(model.objective.variables), None)
        if biomass_rxn is not None:
            coeff_map[biomass_rxn] = 1.0
    for i, c in zip(idx, coeffs):
        var = model.reactions[i].forward_variable
        coeff_map[var] = coeff_map.get(var, 0.0) + float(c)
    model.objective.set_linear_coefficients(coeff_map)
    try:
        sol = model.optimize()
        if sol.status != "optimal":
            return np.zeros(n_rxns, dtype=np.float32)
        return sol.fluxes.values.astype(np.float32)
    finally:
        model.objective = saved_obj


def fcl_sample_gene(base_model: cobra.Model, gene: str, n_samples: int, seed: int) -> tuple[np.ndarray, str, float]:
    rng = np.random.default_rng(seed)
    with base_model:
        if gene in {g.id for g in base_model.genes}:
            base_model.genes.get_by_id(gene).knock_out()
        sol = base_model.optimize()
        status = sol.status
        biomass = float(sol.objective_value) if sol.status == "optimal" else 0.0
        if biomass <= 1e-12:
            return np.zeros((n_samples, len(base_model.reactions)), dtype=np.float32), status, biomass
        arr = np.zeros((n_samples, len(base_model.reactions)), dtype=np.float32)
        for i in range(n_samples):
            arr[i] = biomass_perturbed_fba(base_model, rng)
        return arr, status, biomass


def run_fcl_sampling(labels: pd.DataFrame, out_dir: Path, n_samples: int, seed: int, max_genes: int | None = None) -> None:
    ckpt_dir = out_dir / "hybrid_noec_fcl_checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "hybrid_noec_fcl_gene_status.csv"
    feat_path = out_dir / "hybrid_noec_fcl_features.npz"
    meta_path = out_dir / "hybrid_noec_fcl_metadata.json"

    target = labels["gene_id"].astype(str).tolist()
    if max_genes is not None:
        target = target[:max_genes]

    model = setup_model(cobra.io.load_json_model(str(MODEL)))
    rxn_ids = [r.id for r in model.reactions]
    wt = model.optimize()
    wt_biomass = float(wt.objective_value) if wt.status == "optimal" else 0.0
    status_rows = []
    start = time.time()

    class GeneTimeout(Exception):
        pass

    def handler(signum, frame):
        raise GeneTimeout()

    signal.signal(signal.SIGALRM, handler)
    for i, gene in enumerate(target, 1):
        ckpt = ckpt_dir / f"{gene}.npz"
        if ckpt.exists():
            continue
        if i <= 5 or i % 25 == 0:
            elapsed = (time.time() - start) / 60
            print(f"[fcl] {i}/{len(target)} {gene} elapsed={elapsed:.1f}m", flush=True)
        try:
            signal.alarm(120)
            x, status, biomass = fcl_sample_gene(model, gene, n_samples=n_samples, seed=seed + i * 7919)
            signal.alarm(0)
        except GeneTimeout:
            signal.alarm(0)
            x = np.zeros((n_samples, len(rxn_ids)), dtype=np.float32)
            status = "timeout"
            biomass = 0.0
        except Exception as exc:
            signal.alarm(0)
            x = np.zeros((n_samples, len(rxn_ids)), dtype=np.float32)
            status = f"failed:{exc}"
            biomass = 0.0
        np.savez_compressed(ckpt, x=x, z=np.array([gene] * n_samples), y=np.full(n_samples, -1, dtype=int))
        status_rows.append({
            "gene_id": gene,
            "status": status,
            "ko_biomass": biomass,
            "relative_biomass": biomass / wt_biomass if wt_biomass > 0 else np.nan,
        })
        if len(status_rows) % 25 == 0:
            pd.DataFrame(status_rows).to_csv(raw_path, index=False)

    # Rebuild feature table from all checkpoints.
    genes = []
    X_rows = []
    present_status = {r["gene_id"]: r for r in status_rows}
    for gene in target:
        ckpt = ckpt_dir / f"{gene}.npz"
        if not ckpt.exists():
            continue
        d = np.load(ckpt, allow_pickle=True)
        x = d["x"].astype(np.float32)
        feat = np.concatenate([np.abs(x).mean(axis=0), x.std(axis=0)]).astype(np.float32)
        genes.append(gene)
        X_rows.append(feat)
    X = np.vstack(X_rows).astype(np.float32) if X_rows else np.zeros((0, len(rxn_ids) * 2), dtype=np.float32)
    np.savez_compressed(feat_path, X=X, gene_order=np.array(genes), reaction_ids=np.array(rxn_ids), n_samples=n_samples)

    if status_rows:
        new = pd.DataFrame(status_rows)
        if raw_path.exists():
            old = pd.read_csv(raw_path)
            new = pd.concat([old, new], ignore_index=True).drop_duplicates("gene_id", keep="last")
        new.to_csv(raw_path, index=False)
    meta = {
        "model_path": str(MODEL),
        "label_csv_used_for_gene_scope_only": str(LABELS),
        "label_blind_features": True,
        "n_target_genes": len(target),
        "n_feature_genes": len(genes),
        "n_samples_per_gene": n_samples,
        "wt_biomass": wt_biomass,
        "reaction_count": len(rxn_ids),
        "feature_dim": int(X.shape[1]) if X.size else len(rxn_ids) * 2,
        "feature_definition": "mean(abs(KO random-objective FBA flux)) + std(KO random-objective FBA flux)",
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[fcl] saved {feat_path} X={X.shape}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(OUT_DIR))
    ap.add_argument("--skip_fba", action="store_true")
    ap.add_argument("--skip_fcl", action="store_true")
    ap.add_argument("--fcl_samples", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_genes", type=int, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = load_hybrid_labels()
    labels.to_csv(out_dir / "hybrid_labels_in_scope.csv", index=False)
    print(f"[label] Hybrid genes={len(labels)} counts={labels['threshold_class_short'].value_counts().reindex(SHORT).to_dict()}")

    if not args.skip_fba:
        run_plain_fba(labels, out_dir)
    if not args.skip_fcl:
        run_fcl_sampling(labels, out_dir, n_samples=args.fcl_samples, seed=args.seed, max_genes=args.max_genes)


if __name__ == "__main__":
    main()
