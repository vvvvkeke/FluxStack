from __future__ import annotations

from pathlib import Path

import cobra
cobra.Configuration().solver = "glpk"
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

BASE = Path("/home/huangjiesheng/flux_sampling")
PROJECT = BASE / "Synechocystis sp"
MODEL = PROJECT / "ecGEM_irr_enz_constraint.json"
LABELS = PROJECT / "figures/source_data/fig3b_essentiality_heatmap.csv"
OUT_DIR = PROJECT / "figures/source_data"
LEGACY_OUT = PROJECT / "4class"

CLASSES = [
    "Constitutively essential",
    "High-light essential",
    "Low-light essential",
    "Condition-neutral",
]
SHORT = {0: "LIE", 1: "HLE", 2: "LLE", 3: "LINE"}
ESSENTIAL_THRESHOLD = 0.10


def setup(model: cobra.Model) -> cobra.Model:
    model.solver = "glpk"
    for biomass_id in [
        "BIOMASS_Ec_SynAuto_1",
        "BIOMASS_Ec_SynAuto",
        "BIOMASS_Ec_SynMixo_1",
        "BIOMASS_Ec_SynHetero_1",
    ]:
        if biomass_id in model.reactions:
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LEGACY_OUT.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(LABELS)
    cls_map = {c: i for i, c in enumerate(CLASSES)}
    labels = labels[labels["dynamic_category"].isin(cls_map)].copy()
    labels["true_label"] = labels["dynamic_category"].map(cls_map).astype(int)
    labels = labels.sort_values("gene_id")

    model = setup(cobra.io.load_json_model(str(MODEL)))
    wt = model.optimize()
    if wt.status != "optimal" or wt.objective_value <= 0:
        raise RuntimeError(f"WT FBA failed: {wt.status} {wt.objective_value}")
    wt_biomass = float(wt.objective_value)
    model_genes = {g.id for g in model.genes}

    rows = []
    for i, row in enumerate(labels.itertuples(index=False), 1):
        gene = str(row.gene_id)
        if i % 25 == 0:
            print(f"progress {i}/{len(labels)}", flush=True)

        if gene not in model_genes:
            ko_biomass = np.nan
            rel = np.nan
            binary = -1
            status = "missing_gene"
        else:
            ko_model = model.copy()
            ko_model.solver = "glpk"
            ko_model.genes.get_by_id(gene).knock_out()
            sol = ko_model.optimize()
            status = sol.status
            ko_biomass = float(sol.objective_value) if sol.status == "optimal" else 0.0
            rel = ko_biomass / wt_biomass if wt_biomass else 0.0
            binary = 0 if rel < ESSENTIAL_THRESHOLD else 1

        pred4 = 0 if binary == 0 else 3
        rows.append({
            "gene_id": gene,
            "dynamic_category": row.dynamic_category,
            "true_label": int(row.true_label),
            "true_class": SHORT[int(row.true_label)],
            "fba_binary_prediction": int(binary),
            "fba_binary_prediction_str": "Essential" if binary == 0 else "Non-essential",
            "prediction": int(pred4),
            "pred_class": SHORT[int(pred4)],
            "wt_biomass": wt_biomass,
            "ko_biomass": ko_biomass,
            "relative_biomass": rel,
            "essential_threshold_relative_biomass": ESSENTIAL_THRESHOLD,
            "status": status,
            "method": "plain FBA gene KO; binary relative biomass mapped to LIE/LINE",
            "solver": "glpk",
            "correct": int(row.true_label) == int(pred4),
        })

    df = pd.DataFrame(rows)
    pred_csv = OUT_DIR / "fig3b_crispri_323_fba_gene_knockout_predictions.csv"
    df.to_csv(pred_csv, index=False)
    df.to_csv(LEGACY_OUT / "fba_323_predictions.csv", index=False)

    ok = df[df["fba_binary_prediction"] >= 0]
    y = ok["true_label"].to_numpy(int)
    p = ok["prediction"].to_numpy(int)
    per = f1_score(y, p, average=None, labels=[0, 1, 2, 3], zero_division=0)
    metrics = pd.DataFrame([{
        "method": "plain FBA gene KO; binary relative biomass mapped to LIE/LINE",
        "n_genes": len(ok),
        "n_missing_genes": int((df["status"] == "missing_gene").sum()),
        "wt_biomass": wt_biomass,
        "essential_threshold_relative_biomass": ESSENTIAL_THRESHOLD,
        "accuracy": accuracy_score(y, p),
        "balanced_accuracy": balanced_accuracy_score(y, p),
        "macro_f1": f1_score(y, p, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, p, average="weighted", zero_division=0),
        "f1_LIE": per[0],
        "f1_HLE": per[1],
        "f1_LLE": per[2],
        "f1_LINE": per[3],
    }])
    metrics_csv = OUT_DIR / "fig3b_crispri_323_fba_gene_knockout_metrics.csv"
    metrics.to_csv(metrics_csv, index=False)
    metrics.to_csv(LEGACY_OUT / "fba_323_metrics.csv", index=False)

    cm = pd.DataFrame(
        confusion_matrix(y, p, labels=[0, 1, 2, 3]),
        index=["true_LIE", "true_HLE", "true_LLE", "true_LINE"],
        columns=["pred_LIE", "pred_HLE", "pred_LLE", "pred_LINE"],
    )
    cm_csv = OUT_DIR / "fig3b_crispri_323_fba_gene_knockout_confusion.csv"
    cm.to_csv(cm_csv)
    cm.to_csv(LEGACY_OUT / "fba_323_confusion.csv")

    print(metrics.to_string(index=False))
    print(cm.to_string())
    print(f"Saved {pred_csv}")
    print(f"Saved {metrics_csv}")
    print(f"Saved {cm_csv}")


if __name__ == "__main__":
    main()
