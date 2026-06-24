#!/usr/bin/env python3
"""Evaluate Hybrid FBA, label-blind LA-koFBA, and Hybrid FCL on one label set."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

BASE = Path("/home/huangjiesheng/flux_sampling")
OUT = BASE / "Synechocystis sp/final/hybrid_baselines"
LABELS = BASE / "Synechocystis sp/yao2020_crispri/hybrid_threshold_m1p5_fluxstack_labels.csv"
LA_FEATURES = BASE / "Synechocystis sp/final/labelblind_la_kofba/la_kofba_labelblind_features.csv"
FCL_FEATURES = OUT / "hybrid_noec_fcl_features.npz"
FBA_PRED = OUT / "hybrid_plain_fba_predictions.csv"

SHORT = ["LIE", "LLE", "HLE", "LINE"]
CLASS_TO_ID = {c: i for i, c in enumerate(SHORT)}
LA_CAT_TO_SHORT = {
    "Constitutively essential": "LIE",
    "Low-light essential": "LLE",
    "High-light essential": "HLE",
    "Condition-neutral": "LINE",
}

SEEDS = [42, 7, 2024, 99, 1234]
N_FOLDS = 5


def load_labels() -> pd.DataFrame:
    df = pd.read_csv(LABELS)
    df = df[df["threshold_class_short"].isin(CLASS_TO_ID)].copy()
    df["y"] = df["threshold_class_short"].map(CLASS_TO_ID).astype(int)
    return df.drop_duplicates("gene_id").set_index("gene_id")


def numeric_matrix(df: pd.DataFrame, genes: list[str], excluded: set[str]) -> tuple[np.ndarray, list[str]]:
    numeric_cols = [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]
    lookup = df.drop_duplicates("gene_id").set_index("gene_id")[numeric_cols]
    X = lookup.loc[genes].to_numpy(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), numeric_cols


def load_la(labels: pd.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, list[str]]:
    la = pd.read_csv(LA_FEATURES)
    genes = sorted(set(labels.index) & set(la["gene_id"].astype(str)))
    y = labels.loc[genes, "y"].to_numpy(np.int64)
    excluded = {
        "gene_id", "gene_label", "la_predicted_category", "best_spread_predicted_category",
        "best_defect_predicted_category", "best_defect50_predicted_category",
    }
    X_num, cols = numeric_matrix(la, genes, excluded)
    cats = la.drop_duplicates("gene_id").set_index("gene_id").loc[genes, "la_predicted_category"].astype(str)
    pred_direct = cats.map(lambda x: CLASS_TO_ID.get(LA_CAT_TO_SHORT.get(x, "LINE"), 3)).to_numpy(np.int64)
    # Include the mechanistic category as a one-hot covariate for the supervised LA model.
    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X_cat = enc.fit_transform(cats.to_numpy().reshape(-1, 1)).astype(np.float32)
    X_all = np.hstack([X_num, X_cat]).astype(np.float32)
    return genes, y, X_all, pred_direct, cols + [f"cat_{c}" for c in enc.categories_[0]]


def load_fcl(labels: pd.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray]:
    d = np.load(FCL_FEATURES, allow_pickle=True)
    fcl_genes = [str(g) for g in d["gene_order"].tolist()]
    genes = sorted(set(labels.index) & set(fcl_genes))
    idx = {g: i for i, g in enumerate(fcl_genes)}
    X = np.vstack([d["X"][idx[g]] for g in genes]).astype(np.float32)
    y = labels.loc[genes, "y"].to_numpy(np.int64)
    return genes, y, np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def load_fba_direct(labels: pd.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray]:
    fba = pd.read_csv(FBA_PRED)
    genes = sorted(set(labels.index) & set(fba["gene_id"].astype(str)))
    lookup = fba.drop_duplicates("gene_id").set_index("gene_id")
    y = labels.loc[genes, "y"].to_numpy(np.int64)
    pred = lookup.loc[genes, "prediction"].to_numpy(np.int64)
    return genes, y, pred


def sample_weights(y_train: np.ndarray) -> np.ndarray:
    counts = np.bincount(y_train, minlength=4).astype(float)
    weights = counts.sum() / (4 * np.maximum(counts, 1.0))
    return weights[y_train]


def make_xgb(seed: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=4,
        n_estimators=220,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.7,
        reg_lambda=1.0,
        random_state=seed,
        eval_metric="mlogloss",
        n_jobs=4,
        tree_method="hist",
    )


def make_rf(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=350,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=4,
    )


def metrics(method: str, seed: int, fold: int, y_true: np.ndarray, pred: np.ndarray) -> dict:
    per = f1_score(y_true, pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    return {
        "method": method,
        "seed": seed,
        "fold": fold,
        "n_test": int(len(y_true)),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro", labels=[0, 1, 2, 3], zero_division=0),
        "weighted_f1": f1_score(y_true, pred, average="weighted", labels=[0, 1, 2, 3], zero_division=0),
        "f1_LIE": per[0],
        "f1_LLE": per[1],
        "f1_HLE": per[2],
        "f1_LINE": per[3],
    }


def evaluate_direct(method: str, genes: list[str], y: np.ndarray, pred: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    row = metrics(method, -1, -1, y, pred)
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=[0,1,2,3]), index=[f"true_{c}" for c in SHORT], columns=[f"pred_{c}" for c in SHORT])
    return pd.DataFrame([row]), cm


def evaluate_cv(method: str, X: np.ndarray, y: np.ndarray, model_kind: str) -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(X, y), 1):
            if model_kind == "xgb":
                model = make_xgb(seed + fold)
                model.fit(X[tr], y[tr], sample_weight=sample_weights(y[tr]))
            elif model_kind == "rf":
                model = make_rf(seed + fold)
                model.fit(X[tr], y[tr])
            else:
                raise ValueError(model_kind)
            pred = model.predict(X[te])
            rows.append(metrics(method, seed, fold, y[te], pred))
        print(f"[cv] {method} seed={seed}", flush=True)
    return pd.DataFrame(rows)


def summarize(folds: pd.DataFrame) -> pd.DataFrame:
    summary = folds.groupby("method", sort=False)[["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "f1_LIE", "f1_LLE", "f1_HLE", "f1_LINE"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    return summary.reset_index()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    all_rows = []
    cms = {}

    genes_fba, y_fba, pred_fba = load_fba_direct(labels)
    fba_rows, fba_cm = evaluate_direct("Hybrid plain FBA direct", genes_fba, y_fba, pred_fba)
    all_rows.append(fba_rows)
    cms["Hybrid plain FBA direct"] = fba_cm

    genes_la, y_la, X_la, pred_la, la_cols = load_la(labels)
    la_direct_rows, la_cm = evaluate_direct("Hybrid light-aware koFBA direct rule", genes_la, y_la, pred_la)
    all_rows.append(la_direct_rows)
    cms["Hybrid light-aware koFBA direct rule"] = la_cm
    all_rows.append(evaluate_cv("Hybrid light-aware koFBA-XGB", X_la, y_la, "xgb"))
    all_rows.append(evaluate_cv("Hybrid light-aware koFBA-RF", X_la, y_la, "rf"))

    if FCL_FEATURES.exists():
        genes_fcl, y_fcl, X_fcl = load_fcl(labels)
        all_rows.append(evaluate_cv("Hybrid NoEC-FCL-XGB", X_fcl, y_fcl, "xgb"))
        all_rows.append(evaluate_cv("Hybrid NoEC-FCL-RF", X_fcl, y_fcl, "rf"))
    else:
        print(f"[warn] missing FCL features: {FCL_FEATURES}")

    folds = pd.concat(all_rows, ignore_index=True)
    folds.to_csv(OUT / "hybrid_baseline_fold_metrics.csv", index=False)
    summary = summarize(folds)
    summary.to_csv(OUT / "hybrid_baseline_summary.csv", index=False)
    for name, cm in cms.items():
        safe = name.lower().replace(" ", "_").replace("-", "_")
        cm.to_csv(OUT / f"{safe}_confusion.csv")

    coverage = {
        "hybrid_label_genes": int(len(labels)),
        "class_counts": labels["threshold_class_short"].value_counts().reindex(SHORT).fillna(0).astype(int).to_dict(),
        "fba_genes": int(len(genes_fba)),
        "la_kofba_genes": int(len(genes_la)),
        "la_kofba_features": int(X_la.shape[1]),
        "fcl_features_file_exists": FCL_FEATURES.exists(),
    }
    if FCL_FEATURES.exists():
        coverage.update({"fcl_genes": int(len(genes_fcl)), "fcl_features": int(X_fcl.shape[1])})
    (OUT / "hybrid_baseline_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")

    show_cols = ["method", "accuracy_mean", "accuracy_std", "balanced_accuracy_mean", "balanced_accuracy_std", "macro_f1_mean", "macro_f1_std", "f1_LIE_mean", "f1_LLE_mean", "f1_HLE_mean", "f1_LINE_mean"]
    print(summary[show_cols].to_string(index=False))
    print(f"[save] {OUT}")


if __name__ == "__main__":
    main()
