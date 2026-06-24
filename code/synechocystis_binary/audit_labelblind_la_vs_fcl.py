from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold


BASE = Path("/home/huangjiesheng/flux_sampling")
OUT_DIR = BASE / "Synechocystis sp/final/labelblind_la_kofba/fair_fcl_audit"

LABEL_CSV = BASE / "Synechocystis sp/figures/source_data/fig4_crispri_threshold_state_heatmap_row_order.csv"
LA_FEATURES = BASE / "Synechocystis sp/final/labelblind_la_kofba/la_kofba_labelblind_features.csv"
LA_METADATA = BASE / "Synechocystis sp/final/labelblind_la_kofba/la_kofba_labelblind_metadata.json"
FCL_DIR = BASE / "Synechocystis sp/4class/noec_fcl_323/final"
FCL_METADATA = FCL_DIR / "merge_summary.json"

SHORT_LIST = ["LIE", "LLE", "HLE", "LINE"]
CLASS_TO_ID = {s: i for i, s in enumerate(SHORT_LIST)}
SEEDS = [11, 22, 33, 42, 55, 66, 77, 88, 99, 123]
N_FOLDS = 5


def load_labels() -> pd.DataFrame:
    labels = pd.read_csv(LABEL_CSV)
    labels = labels[labels["threshold_class_short"].isin(CLASS_TO_ID)].copy()
    labels["y"] = labels["threshold_class_short"].map(CLASS_TO_ID).astype(int)
    labels["class"] = labels["threshold_class_short"]
    return labels[["gene_id", "y", "class"]].drop_duplicates("gene_id")


def load_noec_per_gene() -> dict[str, np.ndarray]:
    per_gene: dict[str, np.ndarray] = {}
    for suffix in ["essential", "nonessential"]:
        path = FCL_DIR / f"noec_323_1x_{suffix}.npz"
        data = np.load(path, allow_pickle=True)
        z = data["z"].astype(str)
        x = data["x"].astype(np.float32)
        for gene in np.unique(z):
            per_gene[str(gene)] = x[z == gene]
    return per_gene


def fcl_feature_matrix(per_gene: dict[str, np.ndarray], gene_order: list[str]) -> np.ndarray:
    rows = []
    for gene in gene_order:
        x = per_gene[gene]
        rows.append(np.concatenate([np.abs(x).mean(axis=0), x.std(axis=0)]))
    return np.asarray(rows, dtype=np.float32)


def la_feature_matrix(gene_order: list[str], la_features: Path = LA_FEATURES) -> tuple[np.ndarray, list[str]]:
    feat = pd.read_csv(la_features)
    excluded = {"gene_id", "gene_label", "la_predicted_category", "best_spread_predicted_category", "best_defect_predicted_category", "best_defect50_predicted_category"}
    numeric_cols = [
        c for c in feat.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(feat[c])
    ]
    lookup = feat.set_index("gene_id")[numeric_cols]
    missing = [g for g in gene_order if g not in lookup.index]
    if missing:
        raise RuntimeError(f"missing LA features for {len(missing)} genes, e.g. {missing[:10]}")
    X = lookup.loc[gene_order].to_numpy(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), numeric_cols


def make_rf(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=800,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=4,
    )


def make_xgb(seed: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=4,
        n_estimators=600,
        max_depth=8,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.7,
        reg_lambda=1.0,
        random_state=seed,
        eval_metric="mlogloss",
        n_jobs=4,
        tree_method="hist",
    )


def sample_weights(y_train: np.ndarray) -> np.ndarray:
    counts = np.bincount(y_train, minlength=4).astype(float)
    weights = counts.sum() / (4 * np.maximum(counts, 1.0))
    return weights[y_train]


def eval_probs(method: str, seed: int, fold: int, y_true: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(axis=1)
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


def run_cv(X_by_method: dict[str, np.ndarray], y: np.ndarray) -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(next(iter(X_by_method.values())), y), 1):
            for method, X in X_by_method.items():
                if method.endswith("XGB"):
                    model = make_xgb(seed + fold)
                    model.fit(X[tr], y[tr], sample_weight=sample_weights(y[tr]))
                else:
                    model = make_rf(seed + fold)
                    model.fit(X[tr], y[tr])
                probs = model.predict_proba(X[te])
                rows.append(eval_probs(method, seed, fold, y[te], probs))
            print(f"[cv] seed={seed} fold={fold}/{N_FOLDS}", flush=True)
    return pd.DataFrame(rows)


def write_audit(gene_order: list[str], X_fcl: np.ndarray, X_la: np.ndarray, la_cols: list[str]) -> None:
    la_meta = json.loads(LA_METADATA.read_text()) if LA_METADATA.exists() else {}
    fcl_meta = json.loads(FCL_METADATA.read_text()) if FCL_METADATA.exists() else {}
    audit = {
        "common_gene_count": len(gene_order),
        "class_order": SHORT_LIST,
        "label_csv": str(LABEL_CSV),
        "label_source": "threshold_class_short from fig4 CRISPRi threshold-state table",
        "labelblind_la": {
            "features_csv": str(LA_FEATURES),
            "metadata_json": str(LA_METADATA),
            "n_features": int(X_la.shape[1]),
            "metadata": la_meta,
            "numeric_columns_used": la_cols,
            "audit_note": "Feature scan is label-blind if metadata label_blind_gene_selection and labels_merged_after_scan_only are true. The classifier still uses labels only during supervised training/evaluation.",
        },
        "fcl_rf_noec": {
            "feature_dir": str(FCL_DIR),
            "metadata_json": str(FCL_METADATA),
            "n_features": int(X_fcl.shape[1]),
            "metadata": fcl_meta,
            "audit_note": "Current local provenance only shows merged noec_323_1x essential/nonessential NPZ files and downstream use in plotting scripts. The original checkpoint-generation script was not found by local grep, so this source is not as auditable as LabelBlind-LA.",
        },
        "cv": {
            "seeds": SEEDS,
            "n_folds": N_FOLDS,
            "models": {
                "FCL-RF NoEC": "RandomForest on no-EC flux sampling mean(abs(flux))+std features",
                "LabelBlind-LA-RF": "RandomForest on label-blind LA-KO-FBA curve summary features",
                "LabelBlind-LA-XGB": "XGBoost on label-blind LA-KO-FBA curve summary features",
            },
        },
    }
    (OUT_DIR / "audit_notes.json").write_text(json.dumps(audit, indent=2))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    noec = load_noec_per_gene()
    gene_order = sorted([g for g in labels["gene_id"].astype(str) if g in noec])
    labels = labels.set_index("gene_id").loc[gene_order].reset_index()
    y = labels["y"].to_numpy(np.int64)

    X_fcl = fcl_feature_matrix(noec, gene_order)
    X_la, la_cols = la_feature_matrix(gene_order)
    X_by_method = {
        "FCL-RF NoEC": X_fcl,
        "LabelBlind-LA-RF": X_la,
        "LabelBlind-LA-XGB": X_la,
    }

    print(f"[load] genes={len(gene_order)} FCL={X_fcl.shape} LA={X_la.shape}", flush=True)
    print("[load] classes:", labels["class"].value_counts().reindex(SHORT_LIST).to_dict(), flush=True)

    write_audit(gene_order, X_fcl, X_la, la_cols)
    labels.to_csv(OUT_DIR / "common_gene_labels.csv", index=False)

    fold_metrics = run_cv(X_by_method, y)
    fold_metrics.to_csv(OUT_DIR / "fair_cv_fold_metrics.csv", index=False)
    summary = (
        fold_metrics
        .groupby("method", sort=False)
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join([str(x) for x in col if x]).rstrip("_")
        if isinstance(col, tuple) else str(col)
        for col in summary.columns
    ]
    summary.to_csv(OUT_DIR / "fair_cv_summary.csv", index=False)

    show_cols = [
        "method",
        "accuracy_mean", "accuracy_std",
        "balanced_accuracy_mean", "balanced_accuracy_std",
        "macro_f1_mean", "macro_f1_std",
        "f1_LIE_mean", "f1_LLE_mean", "f1_HLE_mean", "f1_LINE_mean",
    ]
    print("\n=== Fair multi-seed 5-fold CV ===")
    print(summary[show_cols].to_string(index=False))
    print(f"\n[save] {OUT_DIR}")


if __name__ == "__main__":
    main()
