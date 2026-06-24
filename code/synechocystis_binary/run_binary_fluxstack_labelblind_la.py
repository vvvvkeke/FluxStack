from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE = Path("/home/huangjiesheng/flux_sampling")
DATA_DIR = BASE / "Synechocystis sp"
LA_FEATURES = BASE / "Synechocystis sp/final/labelblind_la_kofba/la_kofba_labelblind_features.csv"
LA_METADATA = BASE / "Synechocystis sp/final/labelblind_la_kofba/la_kofba_labelblind_metadata.json"

DEFAULT_OUT = BASE / "Synechocystis sp/final/labelblind_la_kofba/binary_fluxstack_la"

MODEL_SPECS = {
    "gnn_mfg": {
        "feature": "p_gnn_mfg",
        "path": DATA_DIR / "lstm_gnn_matched5_mfg_predictions.csv",
        "method": "GNN(sage)+w+mfg",
    },
    "gnn_fcorr": {
        "feature": "p_gnn_fcorr",
        "path": DATA_DIR / "lstm_gnn_matched5_fcorr_predictions.csv",
        "method": "GNN(sage)+w+fcorr",
    },
    "xgb": {
        "feature": "p_xgb",
        "path": DATA_DIR / "ml_predictions.csv",
        "method": "XGBoost",
    },
    "svm": {
        "feature": "p_svm",
        "path": DATA_DIR / "ml_predictions.csv",
        "method": "SVM",
    },
    "lstm": {
        "feature": "p_lstm",
        "path": DATA_DIR / "ml_predictions.csv",
        "method": "LSTM",
    },
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT))
    ap.add_argument("--include_models", default="gnn_mfg,gnn_fcorr,xgb,svm,lstm")
    ap.add_argument("--threshold_mode", choices=["fixed", "balanced_accuracy"], default="fixed")
    ap.add_argument("--xgb_estimators", type=int, default=350)
    ap.add_argument("--max_depth", type=int, default=4)
    ap.add_argument("--learning_rate", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    try:
        out["auc"] = roc_auc_score(y_true, y_prob)
    except Exception:
        out["auc"] = float("nan")
    return out


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t = 0.5
    best_bacc = -1.0
    for t in np.arange(0.01, 0.99 + 1e-9, 0.01):
        pred = (y_prob >= t).astype(int)
        bacc = balanced_accuracy_score(y_true, pred)
        if bacc > best_bacc or (bacc == best_bacc and t > best_t):
            best_t = float(t)
            best_bacc = float(bacc)
    return best_t


def load_model_predictions(alias: str) -> pd.DataFrame:
    spec = MODEL_SPECS[alias]
    df = pd.read_csv(spec["path"])
    required = {"fold", "gene_id", "true_label", "probability", "method"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{spec['path']} missing columns: {sorted(missing)}")

    sub = df[df["method"].astype(str).eq(spec["method"])].copy()
    if sub.empty:
        methods = sorted(df["method"].dropna().astype(str).unique())
        if len(methods) == 1:
            sub = df.copy()
        else:
            raise ValueError(f"No rows for {spec['method']!r} in {spec['path']}; methods={methods}")

    keep = sub[["fold", "gene_id", "true_label", "probability"]].copy()
    if keep.duplicated(["fold", "gene_id"]).any():
        raise ValueError(f"Duplicate fold/gene rows for {alias}")
    return keep.rename(
        columns={
            "true_label": f"true_label__{alias}",
            "probability": spec["feature"],
        }
    )


def assemble_meta(aliases: list[str]) -> tuple[pd.DataFrame, list[str]]:
    merged = None
    for alias in aliases:
        sub = load_model_predictions(alias)
        merged = sub if merged is None else merged.merge(sub, on=["fold", "gene_id"], how="inner")
    if merged is None or merged.empty:
        raise RuntimeError("No meta rows after merging base predictions")

    label_cols = [f"true_label__{a}" for a in aliases]
    first = label_cols[0]
    for col in label_cols[1:]:
        bad = merged[first] != merged[col]
        if bad.any():
            raise ValueError(f"true_label mismatch between {first} and {col}")

    feature_cols = [MODEL_SPECS[a]["feature"] for a in aliases]
    merged = merged.rename(columns={first: "true_label"})
    merged = merged.drop(columns=label_cols[1:])
    merged = merged[["fold", "gene_id", "true_label", *feature_cols]].copy()
    return merged.sort_values(["fold", "gene_id"]).reset_index(drop=True), feature_cols


def load_la_matrix(gene_order: list[str]) -> tuple[np.ndarray, list[str]]:
    df = pd.read_csv(LA_FEATURES)
    drop = {"gene_id", "gene_label", "la_predicted_category"}
    cols = [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
    lookup = df.set_index("gene_id")[cols]
    missing = [g for g in gene_order if g not in lookup.index]
    if missing:
        raise RuntimeError(f"Missing LabelBlind-LA features for {len(missing)} genes, e.g. {missing[:10]}")
    X = lookup.loc[gene_order].to_numpy(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), cols


def make_la_xgb(args: argparse.Namespace, seed: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=args.xgb_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        subsample=0.9,
        colsample_bytree=0.75,
        reg_lambda=2.0,
        random_state=seed,
        eval_metric="logloss",
        n_jobs=4,
        tree_method="hist",
    )


def class_weights(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, minlength=2).astype(float)
    weights = counts.sum() / (2 * np.maximum(counts, 1.0))
    return weights[y]


def add_labelblind_la_oof(meta: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    out = meta.copy()
    gene_order = out["gene_id"].tolist()
    X_la, la_cols = load_la_matrix(gene_order)
    y = out["true_label"].to_numpy(int)
    folds = out["fold"].to_numpy()

    probs = np.zeros(len(out), dtype=float)
    pred_rows = []
    for fold in sorted(out["fold"].unique()):
        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        model = make_la_xgb(args, args.seed + int(fold))
        model.fit(X_la[train], y[train], sample_weight=class_weights(y[train]))
        p = model.predict_proba(X_la[test])[:, 1]
        probs[test] = p
        pred = (p >= 0.5).astype(int)
        for local_i, global_i in enumerate(test):
            pred_rows.append({
                "fold": int(fold),
                "gene_id": gene_order[global_i],
                "true_label": int(y[global_i]),
                "prediction": int(pred[local_i]),
                "probability": float(p[local_i]),
                "method": "LabelBlind-LA-XGB",
            })

    out["p_labelblind_la"] = probs
    return out, pd.DataFrame(pred_rows), la_cols


def build_meta_model(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=seed)),
        ]
    )


def run_stacking(meta: pd.DataFrame, feature_cols: list[str], method: str,
                 args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    pred_rows = []
    coef_rows = []
    for fold in sorted(meta["fold"].unique()):
        train_df = meta[meta["fold"] != fold]
        test_df = meta[meta["fold"] == fold]

        X_train = train_df[feature_cols].to_numpy(float)
        y_train = train_df["true_label"].to_numpy(int)
        X_test = test_df[feature_cols].to_numpy(float)
        y_test = test_df["true_label"].to_numpy(int)

        model = build_meta_model(args.seed)
        model.fit(X_train, y_train)
        train_prob = model.predict_proba(X_train)[:, 1]
        threshold = find_best_threshold(y_train, train_prob) if args.threshold_mode == "balanced_accuracy" else 0.5

        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob >= threshold).astype(int)
        metric_rows.append({
            "fold": int(fold),
            "method": method,
            "threshold": float(threshold),
            "features": ",".join(feature_cols),
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
            **compute_metrics(y_test, pred, prob),
        })
        for gene_id, true_label, pred_i, prob_i in zip(test_df["gene_id"], y_test, pred, prob):
            pred_rows.append({
                "fold": int(fold),
                "gene_id": gene_id,
                "true_label": int(true_label),
                "prediction": int(pred_i),
                "probability": float(prob_i),
                "method": method,
            })

        lr = model.named_steps["model"]
        for col, coef in zip(feature_cols, lr.coef_[0]):
            coef_rows.append({"fold": int(fold), "method": method, "feature": col, "coef": float(coef)})

    return pd.DataFrame(metric_rows), pd.DataFrame(pred_rows), pd.DataFrame(coef_rows)


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    cols = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "auc"]
    rows = []
    for method, df in metrics.groupby("method", sort=False):
        row = {"method": method, "n_folds": int(df["fold"].nunique())}
        for col in cols:
            row[f"{col}_mean"] = float(df[col].mean())
            row[f"{col}_std"] = float(df[col].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    aliases = [x.strip() for x in args.include_models.split(",") if x.strip()]
    unknown = [x for x in aliases if x not in MODEL_SPECS]
    if unknown:
        raise ValueError(f"Unknown aliases: {unknown}")

    meta, base_cols = assemble_meta(aliases)
    meta_la, la_preds, la_cols = add_labelblind_la_oof(meta, args)

    original_metrics, original_preds, original_coef = run_stacking(
        meta_la, base_cols, "BinaryFluxStack", args
    )
    la_cols_stack = base_cols + ["p_labelblind_la"]
    la_metrics, la_stack_preds, la_coef = run_stacking(
        meta_la, la_cols_stack, "BinaryFluxStack+LabelBlind-LA", args
    )

    la_pred = (meta_la["p_labelblind_la"].to_numpy(float) >= 0.5).astype(int)
    la_single_metrics = []
    for fold in sorted(meta_la["fold"].unique()):
        idx = meta_la["fold"].to_numpy() == fold
        la_single_metrics.append({
            "fold": int(fold),
            "method": "LabelBlind-LA-XGB",
            "threshold": 0.5,
            "features": "p_labelblind_la",
            "n_train": int((~idx).sum()),
            "n_test": int(idx.sum()),
            **compute_metrics(
                meta_la.loc[idx, "true_label"].to_numpy(int),
                la_pred[idx],
                meta_la.loc[idx, "p_labelblind_la"].to_numpy(float),
            ),
        })
    la_single_metrics_df = pd.DataFrame(la_single_metrics)

    metrics = pd.concat([original_metrics, la_metrics, la_single_metrics_df], ignore_index=True)
    preds = pd.concat([original_preds, la_stack_preds, la_preds], ignore_index=True)
    coefs = pd.concat([original_coef, la_coef], ignore_index=True)
    summary = summarize(metrics)

    meta_la.to_csv(out_dir / "binary_meta_features_with_labelblind_la.csv", index=False)
    metrics.to_csv(out_dir / "binary_cv_fold_metrics.csv", index=False)
    summary.to_csv(out_dir / "binary_cv_summary.csv", index=False)
    preds.to_csv(out_dir / "binary_predictions.csv", index=False)
    coefs.to_csv(out_dir / "binary_meta_coefficients.csv", index=False)

    notes = {
        "architecture": "Original binary FluxStack fold-wise OOF meta architecture from synechocystis_stacking.py",
        "base_aliases": aliases,
        "base_features": base_cols,
        "labelblind_la_feature": "p_labelblind_la",
        "threshold_mode": args.threshold_mode,
        "labelblind_la_metadata": json.loads(LA_METADATA.read_text()) if LA_METADATA.exists() else {},
        "labelblind_la_columns": la_cols,
    }
    (out_dir / "run_notes.json").write_text(json.dumps(notes, indent=2))

    print("\n=== Binary FluxStack + LabelBlind-LA ===")
    print(summary.to_string(index=False))
    print(f"\n[save] {out_dir}")


if __name__ == "__main__":
    main()
