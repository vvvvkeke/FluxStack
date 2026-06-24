from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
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


DEFAULT_DATA_DIR = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
DEFAULT_MFG_PATH = os.path.join(DEFAULT_DATA_DIR, "lstm_gnn_matched5_mfg_predictions.csv")
DEFAULT_FCORR_PATH = os.path.join(DEFAULT_DATA_DIR, "lstm_gnn_matched5_fcorr_predictions.csv")
DEFAULT_MFG_SAMPLE_PATH = os.path.join(DEFAULT_DATA_DIR, "lstm_gnn_matched5_mfg_sample_predictions.csv")
DEFAULT_FCORR_SAMPLE_PATH = os.path.join(DEFAULT_DATA_DIR, "lstm_gnn_matched5_fcorr_sample_predictions.csv")
DEFAULT_ML_PATH = os.path.join(DEFAULT_DATA_DIR, "ml_predictions.csv")


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    feature_name: str
    csv_path: str
    method_name: str


MODEL_SPECS: Dict[str, ModelSpec] = {
    "gnn_mfg": ModelSpec(
        alias="gnn_mfg",
        feature_name="p_gnn_mfg",
        csv_path=DEFAULT_MFG_PATH,
        method_name="GNN(sage)+w+mfg",
    ),
    "gnn_fcorr": ModelSpec(
        alias="gnn_fcorr",
        feature_name="p_gnn_fcorr",
        csv_path=DEFAULT_FCORR_PATH,
        method_name="GNN(sage)+w+fcorr",
    ),
    "xgb": ModelSpec(
        alias="xgb",
        feature_name="p_xgb",
        csv_path=DEFAULT_ML_PATH,
        method_name="XGBoost",
    ),
    "svm": ModelSpec(
        alias="svm",
        feature_name="p_svm",
        csv_path=DEFAULT_ML_PATH,
        method_name="SVM",
    ),
    "lstm": ModelSpec(
        alias="lstm",
        feature_name="p_lstm",
        csv_path=DEFAULT_ML_PATH,
        method_name="LSTM",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Leakage-safe stacking for Synechocystis 5-fold predictions")
    parser.add_argument(
        "--include_models",
        default="gnn_mfg,gnn_fcorr,xgb,svm,lstm",
        help="Comma-separated model aliases to include",
    )
    parser.add_argument(
        "--meta_model",
        default="logistic",
        choices=["logistic"],
        help="Meta-classifier to use",
    )
    parser.add_argument(
        "--threshold_mode",
        default="fixed",
        choices=["fixed", "balanced_accuracy"],
        help="Use fixed 0.5 threshold or choose threshold from training folds only",
    )
    parser.add_argument(
        "--run_tag",
        default="",
        help="Optional suffix for output filenames",
    )
    parser.add_argument(
        "--out_dir",
        default=DEFAULT_DATA_DIR,
        help="Directory for stacking outputs",
    )
    parser.add_argument(
        "--gnn_mfg_path",
        default=DEFAULT_MFG_PATH,
        help="Path to GNN mfg predictions CSV",
    )
    parser.add_argument(
        "--gnn_fcorr_path",
        default=DEFAULT_FCORR_PATH,
        help="Path to GNN fcorr predictions CSV",
    )
    parser.add_argument(
        "--gnn_mfg_sample_path",
        default=DEFAULT_MFG_SAMPLE_PATH,
        help="Path to GNN mfg sample-level predictions CSV",
    )
    parser.add_argument(
        "--gnn_fcorr_sample_path",
        default=DEFAULT_FCORR_SAMPLE_PATH,
        help="Path to GNN fcorr sample-level predictions CSV",
    )
    parser.add_argument(
        "--ml_path",
        default=DEFAULT_ML_PATH,
        help="Path to ML predictions CSV",
    )
    parser.add_argument(
        "--max_iter",
        type=int,
        default=2000,
        help="Max iterations for logistic regression",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random seed for logistic regression",
    )
    return parser.parse_args()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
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
        y_pred = (y_prob >= t).astype(int)
        bacc = balanced_accuracy_score(y_true, y_pred)
        if (bacc > best_bacc) or (bacc == best_bacc and t > best_t):
            best_bacc = float(bacc)
            best_t = float(t)
    return best_t


def parse_model_aliases(raw: str) -> List[str]:
    aliases = [item.strip() for item in raw.split(",") if item.strip()]
    if not aliases:
        raise ValueError("No models were provided via --include_models")
    unknown = [alias for alias in aliases if alias not in MODEL_SPECS]
    if unknown:
        raise ValueError(f"Unknown model aliases: {unknown}. Available: {sorted(MODEL_SPECS)}")
    if len(set(aliases)) != len(aliases):
        raise ValueError(f"Duplicate model aliases found: {aliases}")
    return aliases


def specs_for_args(args: argparse.Namespace, aliases: List[str]) -> List[ModelSpec]:
    path_overrides = {
        "gnn_mfg": args.gnn_mfg_path,
        "gnn_fcorr": args.gnn_fcorr_path,
        "xgb": args.ml_path,
        "svm": args.ml_path,
        "lstm": args.ml_path,
    }
    specs: List[ModelSpec] = []
    for alias in aliases:
        spec = MODEL_SPECS[alias]
        specs.append(
            ModelSpec(
                alias=spec.alias,
                feature_name=spec.feature_name,
                csv_path=path_overrides[alias],
                method_name=spec.method_name,
            )
        )
    return specs


def load_model_predictions(spec: ModelSpec) -> pd.DataFrame:
    if not os.path.exists(spec.csv_path):
        raise FileNotFoundError(f"Missing prediction CSV for {spec.alias}: {spec.csv_path}")

    df = pd.read_csv(spec.csv_path)
    required_cols = {"fold", "gene_id", "true_label", "prediction", "probability", "method"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"{spec.csv_path} is missing required columns: {sorted(missing)}")

    available = sorted(df["method"].dropna().astype(str).unique())
    filtered = df.loc[df["method"].astype(str) == spec.method_name, ["fold", "gene_id", "true_label", "probability"]].copy()
    if filtered.empty:
        if len(available) == 1:
            filtered = df.loc[:, ["fold", "gene_id", "true_label", "probability"]].copy()
        else:
            raise ValueError(
                f"No rows found for method {spec.method_name!r} in {spec.csv_path}."
                f" Available methods: {available}"
            )

    if filtered.duplicated(subset=["fold", "gene_id"]).any():
        dupes = filtered.loc[filtered.duplicated(subset=["fold", "gene_id"], keep=False), ["fold", "gene_id"]]
        raise ValueError(
            f"Duplicate (fold, gene_id) rows found for {spec.alias} in {spec.csv_path}:\n{dupes.head(10).to_string(index=False)}"
        )

    filtered = filtered.rename(columns={"true_label": f"true_label__{spec.alias}", "probability": spec.feature_name})
    return filtered



def assemble_meta_dataset(specs: List[ModelSpec]) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for idx, spec in enumerate(specs):
        model_df = load_model_predictions(spec)
        if idx == 0:
            merged = model_df
            continue

        assert merged is not None
        merged = merged.merge(model_df, on=["fold", "gene_id"], how="inner")

    if merged is None or merged.empty:
        raise ValueError("No rows remained after aligning stacking inputs")

    label_cols = [f"true_label__{spec.alias}" for spec in specs]
    base_label_col = label_cols[0]
    for other_col in label_cols[1:]:
        inconsistent = merged[base_label_col] != merged[other_col]
        if inconsistent.any():
            sample = merged.loc[inconsistent, ["fold", "gene_id", base_label_col, other_col]].head(10)
            raise ValueError(
                "true_label mismatch across stacking inputs after alignment:\n"
                + sample.to_string(index=False)
            )

    merged = merged.rename(columns={base_label_col: "true_label"})
    merged = merged.drop(columns=label_cols[1:])
    feature_cols = [spec.feature_name for spec in specs]
    merged = merged[["fold", "gene_id", "true_label", *feature_cols]].copy()
    merged = merged.sort_values(["fold", "gene_id"]).reset_index(drop=True)
    return merged




def load_sample_model_predictions(csv_path: str, method_name: str, feature_name: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing sample prediction CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    required_cols = {"fold", "gene_id", "sample_idx", "true_label", "prediction", "probability", "method"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing required sample-level columns: {sorted(missing)}")

    available = sorted(df["method"].dropna().astype(str).unique())
    df = df.loc[
        df["method"].astype(str) == method_name,
        ["fold", "gene_id", "sample_idx", "true_label", "probability"],
    ].copy()
    if df.empty:
        if len(available) == 1:
            df = pd.read_csv(csv_path).loc[:, ["fold", "gene_id", "sample_idx", "true_label", "probability"]].copy()
        else:
            raise ValueError(
                f"No rows found for method {method_name!r} in {csv_path}. Available methods: {available}"
            )

    if df.duplicated(subset=["fold", "gene_id", "sample_idx"]).any():
        dupes = df.loc[
            df.duplicated(subset=["fold", "gene_id", "sample_idx"], keep=False),
            ["fold", "gene_id", "sample_idx"],
        ]
        raise ValueError(
            "Duplicate (fold, gene_id, sample_idx) rows found in sample-level predictions:\n"
            + dupes.head(10).to_string(index=False)
        )

    return df.rename(columns={"true_label": f"true_label__{feature_name}", "probability": feature_name})


def assemble_sample_meta_dataset(args: argparse.Namespace, specs: List[ModelSpec]) -> pd.DataFrame:
    sample_specs = {
        "gnn_mfg": (args.gnn_mfg_sample_path, MODEL_SPECS["gnn_mfg"].method_name, MODEL_SPECS["gnn_mfg"].feature_name),
        "gnn_fcorr": (args.gnn_fcorr_sample_path, MODEL_SPECS["gnn_fcorr"].method_name, MODEL_SPECS["gnn_fcorr"].feature_name),
    }

    merged: pd.DataFrame | None = None
    for alias, (csv_path, method_name, feature_name) in sample_specs.items():
        sample_df = load_sample_model_predictions(csv_path, method_name, feature_name)
        if merged is None:
            merged = sample_df
        else:
            merged = merged.merge(sample_df, on=["fold", "gene_id", "sample_idx"], how="inner")

    if merged is None or merged.empty:
        raise ValueError("No rows remained after aligning sample-level GNN inputs")

    sample_label_cols = ["true_label__p_gnn_mfg", "true_label__p_gnn_fcorr"]
    base_label_col = sample_label_cols[0]
    for other_col in sample_label_cols[1:]:
        inconsistent = merged[base_label_col] != merged[other_col]
        if inconsistent.any():
            sample = merged.loc[inconsistent, ["fold", "gene_id", "sample_idx", base_label_col, other_col]].head(10)
            raise ValueError(
                "true_label mismatch across sample-level GNN inputs after alignment:\n"
                + sample.to_string(index=False)
            )
    merged = merged.rename(columns={base_label_col: "true_label"}).drop(columns=sample_label_cols[1:])

    gene_feature_cols = [spec.feature_name for spec in specs if spec.alias != "xgb"]
    if set(gene_feature_cols) != {"p_gnn_mfg", "p_gnn_fcorr"}:
        raise ValueError("Sample-level stacking currently expects include_models=gnn_mfg,gnn_fcorr,xgb")

    gene_level = assemble_meta_dataset(specs)
    xgb_cols = ["fold", "gene_id", "p_xgb"]
    if "p_xgb" not in gene_level.columns:
        raise ValueError("Sample-level stacking requires XGBoost gene-level probabilities in the stacking inputs")

    sample_meta = merged.merge(gene_level[xgb_cols], on=["fold", "gene_id"], how="inner")
    sample_meta = sample_meta[["fold", "gene_id", "sample_idx", "true_label", "p_gnn_mfg", "p_gnn_fcorr", "p_xgb"]].copy()
    sample_meta = sample_meta.sort_values(["fold", "gene_id", "sample_idx"]).reset_index(drop=True)
    return sample_meta


def build_meta_model(args: argparse.Namespace) -> Pipeline:
    if args.meta_model != "logistic":
        raise ValueError(f"Unsupported meta model: {args.meta_model}")
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=int(args.max_iter),
                    random_state=int(args.random_state),
                ),
            ),
        ]
    )


def summarize_metrics(metrics_df: pd.DataFrame, method_label: str) -> pd.DataFrame:
    metric_cols = ["accuracy", "precision", "recall", "f1", "auc"]
    out = {"method": method_label, "n_folds": int(metrics_df["fold"].nunique())}
    for col in metric_cols:
        out[f"{col}_mean"] = float(metrics_df[col].mean())
        out[f"{col}_std"] = float(metrics_df[col].std(ddof=1)) if len(metrics_df) > 1 else 0.0
    return pd.DataFrame([out])


def compute_uncertainty_features(prob: np.ndarray) -> Dict[str, np.ndarray]:
    prob = np.clip(np.asarray(prob, dtype=float), 1e-12, 1.0 - 1e-12)
    confidence = np.maximum(prob, 1.0 - prob)
    margin = np.abs(prob - 0.5)
    entropy = -(prob * np.log2(prob) + (1.0 - prob) * np.log2(1.0 - prob))
    return {
        "confidence": confidence,
        "margin": margin,
        "entropy": entropy,
    }


def build_uncertainty_outputs(preds_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    preds_df = preds_df.copy()
    unc = compute_uncertainty_features(preds_df["probability"].to_numpy(dtype=float))
    preds_df["confidence"] = unc["confidence"]
    preds_df["margin"] = unc["margin"]
    preds_df["entropy"] = unc["entropy"]
    preds_df["correct"] = (preds_df["prediction"].astype(int) == preds_df["true_label"].astype(int)).astype(int)

    preds_df["uncertainty_rank"] = preds_df["entropy"].rank(method="first", ascending=False).astype(int)
    preds_df["uncertainty_percentile"] = preds_df["entropy"].rank(method="average", pct=True)

    bin_edges = np.linspace(0.0, 1.0, 6)
    preds_df["confidence_bin"] = pd.cut(
        preds_df["confidence"],
        bins=bin_edges,
        include_lowest=True,
        duplicates="drop",
    )

    confidence_summary = (
        preds_df.groupby("confidence_bin", observed=False)
        .agg(
            n=("gene_id", "size"),
            accuracy=("correct", "mean"),
            mean_confidence=("confidence", "mean"),
            mean_probability=("probability", "mean"),
            mean_entropy=("entropy", "mean"),
        )
        .reset_index()
    )

    top_k = max(10, int(np.ceil(len(preds_df) * 0.1)))
    top_uncertain = preds_df.sort_values(["entropy", "margin"], ascending=[False, True]).head(top_k).copy()

    overall = {
        "n_predictions": int(len(preds_df)),
        "accuracy": float(preds_df["correct"].mean()),
        "mean_confidence": float(preds_df["confidence"].mean()),
        "median_confidence": float(preds_df["confidence"].median()),
        "mean_margin": float(preds_df["margin"].mean()),
        "mean_entropy": float(preds_df["entropy"].mean()),
        "most_uncertain_top10pct_n": int(len(top_uncertain)),
        "most_uncertain_top10pct_accuracy": float(top_uncertain["correct"].mean()),
        "most_uncertain_top10pct_mean_confidence": float(top_uncertain["confidence"].mean()),
        "most_uncertain_top10pct_mean_entropy": float(top_uncertain["entropy"].mean()),
    }
    overall_df = pd.DataFrame([overall])
    return preds_df, confidence_summary, overall_df


def baseline_metrics_from_file(csv_path: str, method_name: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required_cols = {"fold", "true_label", "prediction", "probability", "method"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing required columns for baseline comparison: {sorted(missing)}")

    filtered = df.loc[df["method"].astype(str) == method_name].copy()
    if filtered.empty:
        available = sorted(df["method"].dropna().astype(str).unique())
        if len(available) == 1:
            filtered = df.copy()
        else:
            raise ValueError(f"Method {method_name!r} not found in {csv_path}")

    rows = []
    for fold in sorted(filtered["fold"].unique()):
        fold_df = filtered.loc[filtered["fold"] == fold]
        metrics = compute_metrics(
            fold_df["true_label"].to_numpy(dtype=int),
            fold_df["prediction"].to_numpy(dtype=int),
            fold_df["probability"].to_numpy(dtype=float),
        )
        rows.append({"fold": int(fold), **metrics})
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    ensure_dir(args.out_dir)

    aliases = parse_model_aliases(args.include_models)
    specs = specs_for_args(args, aliases)
    feature_cols = [spec.feature_name for spec in specs]
    feature_aliases = [spec.alias for spec in specs]

    meta_df = assemble_meta_dataset(specs)
    sample_meta_df = assemble_sample_meta_dataset(args, specs)
    fold_values = sorted(meta_df["fold"].unique())
    if len(fold_values) < 2:
        raise ValueError("Stacking requires predictions from at least two folds")
    if fold_values != sorted(sample_meta_df["fold"].unique()):
        raise ValueError("Fold mismatch between gene-level and sample-level stacking inputs")

    joined_counts = meta_df.groupby("fold")["gene_id"].size().to_dict()
    sample_joined_counts = sample_meta_df.groupby("fold").size().to_dict()
    print("Aligned stacking dataset rows per fold:")
    for fold in fold_values:
        print(f"  fold {fold}: genes={joined_counts[fold]} samples={sample_joined_counts[fold]}")

    stack_method = f"Stack(logreg):{'+' .join(feature_aliases)}".replace(" ", "")

    metrics_rows = []
    pred_rows = []
    sample_pred_rows = []
    coef_rows = []

    for fold in fold_values:
        train_df = meta_df.loc[meta_df["fold"] != fold].copy()
        test_df = meta_df.loc[meta_df["fold"] == fold].copy()
        sample_test_df = sample_meta_df.loc[sample_meta_df["fold"] == fold].copy()

        X_train = train_df[feature_cols].to_numpy(dtype=float)
        y_train = train_df["true_label"].to_numpy(dtype=int)
        X_test = test_df[feature_cols].to_numpy(dtype=float)
        y_test = test_df["true_label"].to_numpy(dtype=int)
        X_sample_test = sample_test_df[feature_cols].to_numpy(dtype=float)
        y_sample_test = sample_test_df["true_label"].to_numpy(dtype=int)

        model = build_meta_model(args)
        model.fit(X_train, y_train)

        train_prob = model.predict_proba(X_train)[:, 1]
        if args.threshold_mode == "balanced_accuracy":
            threshold = find_best_threshold(y_train, train_prob)
        else:
            threshold = 0.5

        test_prob = model.predict_proba(X_test)[:, 1]
        test_pred = (test_prob >= threshold).astype(int)
        fold_metrics = compute_metrics(y_test, test_pred, test_prob)

        sample_test_prob = model.predict_proba(X_sample_test)[:, 1]
        sample_test_pred = (sample_test_prob >= threshold).astype(int)

        metrics_rows.append(
            {
                "fold": int(fold),
                "method": stack_method,
                "meta_model": args.meta_model,
                "threshold_mode": args.threshold_mode,
                "threshold": float(threshold),
                "features": ",".join(feature_aliases),
                "n_train": int(len(train_df)),
                "n_test": int(len(test_df)),
                **fold_metrics,
            }
        )

        for gene_id, true_label, pred, prob in zip(
            test_df["gene_id"].tolist(),
            y_test,
            test_pred,
            test_prob,
        ):
            pred_rows.append(
                {
                    "fold": int(fold),
                    "gene_id": gene_id,
                    "true_label": int(true_label),
                    "prediction": int(pred),
                    "probability": float(prob),
                    "method": stack_method,
                }
            )

        for gene_id, sample_idx, true_label, pred, prob in zip(
            sample_test_df["gene_id"].tolist(),
            sample_test_df["sample_idx"].tolist(),
            y_sample_test,
            sample_test_pred,
            sample_test_prob,
        ):
            sample_pred_rows.append(
                {
                    "fold": int(fold),
                    "gene_id": gene_id,
                    "sample_idx": int(sample_idx),
                    "true_label": int(true_label),
                    "prediction": int(pred),
                    "probability": float(prob),
                    "method": stack_method,
                }
            )

        logreg = model.named_steps["model"]
        for feature_name, coef in zip(feature_cols, logreg.coef_[0]):
            coef_rows.append(
                {
                    "fold": int(fold),
                    "method": stack_method,
                    "meta_model": args.meta_model,
                    "feature": feature_name,
                    "coefficient": float(coef),
                    "intercept": float(logreg.intercept_[0]),
                }
            )

        print(
            f"Fold {fold}: acc={fold_metrics['accuracy']:.4f} "
            f"f1={fold_metrics['f1']:.4f} auc={fold_metrics['auc']:.4f} thr={threshold:.2f}"
        )

    metrics_df = pd.DataFrame(metrics_rows)
    preds_df = pd.DataFrame(pred_rows)
    sample_preds_df = pd.DataFrame(sample_pred_rows)
    coef_df = pd.DataFrame(coef_rows)
    preds_df, uncertainty_bins_df, uncertainty_summary_df = build_uncertainty_outputs(preds_df)

    tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
    metrics_path = os.path.join(args.out_dir, f"stacking{tag_suffix}_metrics_per_fold.csv")
    preds_path = os.path.join(args.out_dir, f"stacking{tag_suffix}_predictions.csv")
    sample_preds_path = os.path.join(args.out_dir, f"stacking{tag_suffix}_sample_predictions.csv")
    coef_path = os.path.join(args.out_dir, f"stacking{tag_suffix}_coefficients_per_fold.csv")
    summary_path = os.path.join(args.out_dir, f"stacking{tag_suffix}_comparison_summary.csv")
    uncertainty_bin_path = os.path.join(args.out_dir, f"stacking{tag_suffix}_uncertainty_confidence_bins.csv")
    uncertainty_summary_path = os.path.join(args.out_dir, f"stacking{tag_suffix}_uncertainty_summary.csv")

    metrics_df.to_csv(metrics_path, index=False)
    preds_df.to_csv(preds_path, index=False)
    sample_preds_df.to_csv(sample_preds_path, index=False)
    coef_df.to_csv(coef_path, index=False)
    uncertainty_bins_df.to_csv(uncertainty_bin_path, index=False)
    uncertainty_summary_df.to_csv(uncertainty_summary_path, index=False)

    comparison_frames = [summarize_metrics(metrics_df, stack_method)]
    baseline_specs = [
        (args.gnn_mfg_path, "GNN(sage)+w+mfg"),
        (args.gnn_fcorr_path, "GNN(sage)+w+fcorr"),
        (args.ml_path, "XGBoost"),
        (args.ml_path, "LSTM"),
    ]
    for csv_path, method_name in baseline_specs:
        baseline_df = baseline_metrics_from_file(csv_path, method_name)
        comparison_frames.append(summarize_metrics(baseline_df, method_name))
    comparison_df = pd.concat(comparison_frames, ignore_index=True)
    comparison_df.to_csv(summary_path, index=False)

    print("\nSaved:")
    print(f"  {metrics_path}")
    print(f"  {preds_path}")
    print(f"  {sample_preds_path}")
    print(f"  {coef_path}")
    print(f"  {summary_path}")
    print(f"  {uncertainty_bin_path}")
    print(f"  {uncertainty_summary_path}")

    print("\nComparison summary (mean ± std):")
    for _, row in comparison_df.iterrows():
        print(
            f"  {row['method']}: "
            f"f1={row['f1_mean']:.4f}±{row['f1_std']:.4f}, "
            f"auc={row['auc_mean']:.4f}±{row['auc_std']:.4f}"
        )

    coef_summary = (
        coef_df.groupby("feature", as_index=False)["coefficient"]
        .agg(coef_mean="mean", coef_std="std")
    )
    print("\nLogistic coefficient summary:")
    for _, row in coef_summary.sort_values("coef_mean", ascending=False).iterrows():
        std_val = 0.0 if pd.isna(row["coef_std"]) else float(row["coef_std"])
        print(f"  {row['feature']}: {row['coef_mean']:.4f} ± {std_val:.4f}")

    uncertainty_row = uncertainty_summary_df.iloc[0]
    print("\nUncertainty summary:")
    print(f"  mean_confidence={uncertainty_row['mean_confidence']:.4f}")
    print(f"  median_confidence={uncertainty_row['median_confidence']:.4f}")
    print(f"  mean_entropy={uncertainty_row['mean_entropy']:.4f}")
    print(
        "  top10% most uncertain: "
        f"n={int(uncertainty_row['most_uncertain_top10pct_n'])}, "
        f"acc={uncertainty_row['most_uncertain_top10pct_accuracy']:.4f}, "
        f"mean_confidence={uncertainty_row['most_uncertain_top10pct_mean_confidence']:.4f}"
    )


if __name__ == "__main__":
    main()
