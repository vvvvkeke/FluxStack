from __future__ import annotations

import argparse
import copy
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False


DEFAULT_DATA_DIR = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
DEFAULT_MFG_PATH = os.path.join(DEFAULT_DATA_DIR, "lstm_gnn_matched5_mfg_predictions.csv")
DEFAULT_FCORR_PATH = os.path.join(DEFAULT_DATA_DIR, "lstm_gnn_matched5_fcorr_predictions.csv")
DEFAULT_ML_PATH = os.path.join(DEFAULT_DATA_DIR, "ml_predictions.csv")


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    feature_name: str
    csv_paths: List[str]
    method_name: str


MODEL_SPECS: Dict[str, ModelSpec] = {
    "gnn_mfg": ModelSpec("gnn_mfg", "p_gnn_mfg", [DEFAULT_MFG_PATH], "GNN(sage)+w+mfg"),
    "gnn_fcorr": ModelSpec("gnn_fcorr", "p_gnn_fcorr", [DEFAULT_FCORR_PATH], "GNN(sage)+w+fcorr"),
    "xgb": ModelSpec("xgb", "p_xgb", [DEFAULT_ML_PATH], "XGBoost"),
    "svm": ModelSpec("svm", "p_svm", [DEFAULT_ML_PATH], "SVM"),
    "lstm": ModelSpec("lstm", "p_lstm", [DEFAULT_ML_PATH], "LSTM"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Group-average + stacking for Synechocystis gene essentiality")
    parser.add_argument("--include_models", default="gnn_mfg,gnn_fcorr,xgb,svm,lstm")
    parser.add_argument("--meta_model", default="xgb", choices=["logistic", "svm", "xgb", "moe"])
    parser.add_argument("--threshold_mode", default="fixed", choices=["fixed", "balanced_accuracy"])
    parser.add_argument("--out_dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--run_tag", default="moe")
    parser.add_argument("--max_iter", type=int, default=2000)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--gnn_mfg_path", default=DEFAULT_MFG_PATH, help="CSV path or comma-separated CSV paths for gnn_mfg experts")
    parser.add_argument("--gnn_fcorr_path", default=DEFAULT_FCORR_PATH, help="CSV path or comma-separated CSV paths for gnn_fcorr experts")
    parser.add_argument("--ml_path", default=DEFAULT_ML_PATH)
    parser.add_argument("--ensemble_size", type=int, default=1, help="Number of random-seed replicas for the final stacking model")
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


def parse_path_list(raw: str) -> List[str]:
    paths = [item.strip() for item in raw.split(",") if item.strip()]
    if not paths:
        raise ValueError("No CSV paths were provided")
    return paths


def specs_for_args(args: argparse.Namespace, aliases: List[str]) -> List[ModelSpec]:
    mfg_paths = parse_path_list(args.gnn_mfg_path)
    fcorr_paths = parse_path_list(args.gnn_fcorr_path)
    path_overrides = {
        "gnn_mfg": mfg_paths,
        "gnn_fcorr": fcorr_paths,
        "xgb": [args.ml_path],
        "svm": [args.ml_path],
        "lstm": [args.ml_path],
    }
    specs: List[ModelSpec] = []
    for alias in aliases:
        spec = MODEL_SPECS[alias]
        specs.append(ModelSpec(spec.alias, spec.feature_name, path_overrides[alias], spec.method_name))
    return specs


def load_model_predictions(spec: ModelSpec) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    expert_cols: List[str] = []
    for expert_idx, csv_path in enumerate(spec.csv_paths):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Missing prediction CSV for {spec.alias}: {csv_path}")
        df = pd.read_csv(csv_path)
        required_cols = {"fold", "gene_id", "true_label", "prediction", "probability", "method"}
        missing = required_cols.difference(df.columns)
        if missing:
            raise ValueError(f"{csv_path} is missing required columns: {sorted(missing)}")
        available = sorted(df["method"].dropna().astype(str).unique())
        filtered = df.loc[df["method"].astype(str) == spec.method_name, ["gene_id", "true_label", "probability"]].copy()
        if filtered.empty:
            if len(available) == 1:
                filtered = df.loc[:, ["gene_id", "true_label", "probability"]].copy()
            else:
                raise ValueError(f"No rows found for method {spec.method_name!r} in {csv_path}. Available methods: {available}")
        expert_col = f"{spec.feature_name}__expert_{expert_idx + 1}"
        expert_cols.append(expert_col)
        filtered = filtered.rename(columns={"probability": expert_col, "true_label": f"true_label__{expert_idx}"})
        frames.append(filtered)
    merged: pd.DataFrame | None = None
    for idx, frame in enumerate(frames):
        merged = frame if idx == 0 else merged.merge(frame, on=["gene_id"], how="inner")
    if merged is None or merged.empty:
        raise ValueError(f"No rows found after loading prediction files for {spec.alias}")
    if merged.duplicated(subset=["gene_id"]).any():
        raise ValueError(f"Duplicate gene rows detected for {spec.alias}")
    label_cols = [col for col in merged.columns if col.startswith("true_label__")]
    base_label_col = label_cols[0]
    for other_col in label_cols[1:]:
        inconsistent = merged[base_label_col] != merged[other_col]
        if inconsistent.any():
            raise ValueError(f"true_label mismatch across prediction files in {spec.alias}")
    out = merged[["gene_id", base_label_col, *expert_cols]].copy()
    out = out.rename(columns={base_label_col: f"true_label__{spec.alias}"})
    return out


def add_family_stat_features(meta: pd.DataFrame, source_df: pd.DataFrame, family_name: str, expert_cols: List[str]) -> None:
    family_values = source_df[expert_cols]
    family_mean = family_values.mean(axis=1)
    family_std = family_values.std(axis=1, ddof=0).fillna(0.0)
    family_min = family_values.min(axis=1)
    family_max = family_values.max(axis=1)
    family_vote_pos = (family_values >= 0.5).sum(axis=1).astype(float)
    n_experts = float(len(expert_cols))

    meta[f"{family_name}_mean"] = family_mean
    meta[f"{family_name}_std"] = family_std
    meta[f"{family_name}_min"] = family_min
    meta[f"{family_name}_max"] = family_max
    meta[f"{family_name}_range"] = family_max - family_min
    meta[f"{family_name}_vote_pos"] = family_vote_pos
    meta[f"{family_name}_vote_frac"] = family_vote_pos / n_experts


def assemble_meta_dataset(specs: List[ModelSpec]) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    expert_col_map: Dict[str, List[str]] = {}
    for idx, spec in enumerate(specs):
        model_df = load_model_predictions(spec)
        expert_cols = [col for col in model_df.columns if col not in {"gene_id", f"true_label__{spec.alias}"}]
        expert_col_map[spec.alias] = expert_cols
        merged = model_df if idx == 0 else merged.merge(model_df, on=["gene_id"], how="inner")
    if merged is None or merged.empty:
        raise ValueError("No rows remained after aligning stacking inputs")
    label_cols = [f"true_label__{spec.alias}" for spec in specs]
    base_label_col = label_cols[0]
    for other_col in label_cols[1:]:
        inconsistent = merged[base_label_col] != merged[other_col]
        if inconsistent.any():
            raise ValueError("true_label mismatch across stacking inputs after alignment")
    merged = merged.rename(columns={base_label_col: "true_label"})
    merged = merged.drop(columns=label_cols[1:])

    meta = merged[["gene_id", "true_label"]].copy()
    family_stat_prefixes: List[str] = []
    family_mean_cols: List[str] = []
    for spec in specs:
        expert_cols = expert_col_map[spec.alias]
        add_family_stat_features(meta, merged, spec.feature_name, expert_cols)
        family_stat_prefixes.append(spec.feature_name)
        family_mean_cols.append(f"{spec.feature_name}_mean")

    if {"gnn_mfg", "gnn_fcorr"}.issubset(expert_col_map):
        mfg_prefix = MODEL_SPECS["gnn_mfg"].feature_name
        fcorr_prefix = MODEL_SPECS["gnn_fcorr"].feature_name
        meta["group_mean_gap"] = meta[f"{mfg_prefix}_mean"] - meta[f"{fcorr_prefix}_mean"]
        meta["group_abs_mean_gap"] = meta["group_mean_gap"].abs()
        meta["group_std_gap"] = meta[f"{mfg_prefix}_std"] - meta[f"{fcorr_prefix}_std"]
        meta["group_vote_gap"] = meta[f"{mfg_prefix}_vote_frac"] - meta[f"{fcorr_prefix}_vote_frac"]
        meta["group_max_gap"] = meta[f"{mfg_prefix}_max"] - meta[f"{fcorr_prefix}_max"]
        meta["group_min_gap"] = meta[f"{mfg_prefix}_min"] - meta[f"{fcorr_prefix}_min"]

    meta["meta_mean"] = meta[family_mean_cols].mean(axis=1)
    meta["meta_std"] = meta[family_mean_cols].std(axis=1, ddof=0).fillna(0.0)
    meta["meta_gap"] = meta[family_mean_cols].max(axis=1) - meta[family_mean_cols].min(axis=1)
    meta["meta_range"] = meta["meta_gap"]

    ordered_feature_cols: List[str] = []
    for prefix in family_stat_prefixes:
        ordered_feature_cols.extend([
            f"{prefix}_mean",
            f"{prefix}_std",
            f"{prefix}_min",
            f"{prefix}_max",
            f"{prefix}_range",
            f"{prefix}_vote_pos",
            f"{prefix}_vote_frac",
        ])
    if {"gnn_mfg", "gnn_fcorr"}.issubset(expert_col_map):
        ordered_feature_cols.extend([
            "group_mean_gap",
            "group_abs_mean_gap",
            "group_std_gap",
            "group_vote_gap",
            "group_max_gap",
            "group_min_gap",
        ])
    ordered_feature_cols.extend(["meta_mean", "meta_std", "meta_gap", "meta_range"])
    return meta[["gene_id", "true_label", *ordered_feature_cols]].sort_values(["gene_id"]).reset_index(drop=True)


def load_expert_predictions(spec: ModelSpec) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    expert_names: List[str] = []
    for csv_path in spec.csv_paths:
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Missing prediction CSV for {spec.alias}: {csv_path}")
        df = pd.read_csv(csv_path)
        required_cols = {"fold", "gene_id", "true_label", "prediction", "probability", "method"}
        missing = required_cols.difference(df.columns)
        if missing:
            raise ValueError(f"{csv_path} is missing required columns: {sorted(missing)}")
        available = sorted(df["method"].dropna().astype(str).unique())
        filtered = df.loc[df["method"].astype(str) == spec.method_name, ["gene_id", "true_label", "probability"]].copy()
        if filtered.empty:
            if len(available) == 1:
                filtered = df.loc[:, ["gene_id", "true_label", "probability"]].copy()
            else:
                raise ValueError(f"No rows found for method {spec.method_name!r} in {csv_path}. Available methods: {available}")
        expert_name = os.path.splitext(os.path.basename(csv_path))[0].replace("_predictions", "")
        expert_names.append(expert_name)
        filtered = filtered.rename(columns={"probability": expert_name})
        if not frames:
            frames.append(filtered)
            continue
        frames.append(filtered.drop(columns=["true_label"]))
    merged: pd.DataFrame | None = None
    for idx, frame in enumerate(frames):
        merged = frame if idx == 0 else merged.merge(frame, on=["gene_id"], how="inner")
    if merged is None or merged.empty:
        raise ValueError(f"No rows found after loading expert prediction files for {spec.alias}")
    if merged.duplicated(subset=["gene_id"]).any():
        raise ValueError(f"Duplicate gene rows detected for {spec.alias}")
    label_cols = [col for col in merged.columns if col.startswith("true_label")]
    base_label_col = label_cols[0]
    for other_col in label_cols[1:]:
        inconsistent = merged[base_label_col] != merged[other_col]
        if inconsistent.any():
            raise ValueError(f"true_label mismatch across experts in {spec.alias}")
    out = merged[["gene_id", base_label_col, *expert_names]].copy()
    out = out.rename(columns={base_label_col: f"true_label__{spec.alias}"})
    return out


def assemble_moe_dataset(specs: List[ModelSpec]) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for idx, spec in enumerate(specs):
        model_df = load_expert_predictions(spec)
        merged = model_df if idx == 0 else merged.merge(model_df, on=["gene_id"], how="inner")
    if merged is None or merged.empty:
        raise ValueError("No rows remained after aligning MoE inputs")
    label_cols = [f"true_label__{spec.alias}" for spec in specs]
    base_label_col = label_cols[0]
    for other_col in label_cols[1:]:
        inconsistent = merged[base_label_col] != merged[other_col]
        if inconsistent.any():
            raise ValueError("true_label mismatch across MoE inputs after alignment")
    merged = merged.rename(columns={base_label_col: "true_label"})
    merged = merged.drop(columns=label_cols[1:])
    expert_cols = [col for col in merged.columns if col not in {"gene_id", "true_label"}]
    return merged[["gene_id", "true_label", *expert_cols]].copy().sort_values(["gene_id"]).reset_index(drop=True)


def uncertainty_features(prob: torch.Tensor) -> torch.Tensor:
    prob = prob.clamp(1e-6, 1 - 1e-6)
    conf = torch.maximum(prob, 1 - prob)
    margin = torch.abs(prob - 0.5)
    entropy = -(prob * torch.log2(prob) + (1 - prob) * torch.log2(1 - prob))
    return torch.stack([prob, conf, margin, entropy], dim=-1)


class MoEGate(nn.Module):
    def __init__(self, n_experts: int, hidden_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_experts * 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_experts),
        )

    def forward(self, expert_prob: torch.Tensor) -> torch.Tensor:
        x = uncertainty_features(expert_prob)
        x = x.reshape(x.shape[0], -1)
        return self.net(x)


class MoEStacking(nn.Module):
    def __init__(self, n_experts: int, hidden_dim: int = 16, temperature: float = 1.0):
        super().__init__()
        self.gate = MoEGate(n_experts, hidden_dim=hidden_dim)
        self.temperature = float(temperature)

    def forward(self, expert_prob: torch.Tensor):
        logits = self.gate(expert_prob) / self.temperature
        weights = torch.softmax(logits, dim=-1)
        fused = torch.sum(weights * expert_prob, dim=-1)
        fused = fused.clamp(1e-6, 1 - 1e-6)
        return fused, weights


def build_baseline(args: argparse.Namespace) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000, random_state=args.random_state)),
    ])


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


def train_stack_on_fold(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: List[str], args: argparse.Namespace, seed_offset: int = 0):
    local_random_state = int(args.random_state) + int(seed_offset)
    X_train = train_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df["true_label"].to_numpy(dtype=int)
    X_test = test_df[feature_cols].to_numpy(dtype=float)
    y_test = test_df["true_label"].to_numpy(dtype=int)

    gate_weights = None

    if args.meta_model == "moe":
        class MoEPipeline:
            def __init__(self, n_features: int, random_state: int):
                self.scaler = StandardScaler()
                self.model = MoEStacking(n_experts=n_features, hidden_dim=16, temperature=1.0)
                self.random_state = random_state

            def fit(self, X, y):
                Xs = self.scaler.fit_transform(X)
                Xt = torch.tensor(Xs, dtype=torch.float32)
                yt = torch.tensor(y, dtype=torch.float32)
                optimizer = optim.Adam(self.model.parameters(), lr=1e-2, weight_decay=1e-4)
                criterion = nn.BCELoss()
                self.model.train()
                for _ in range(300):
                    optimizer.zero_grad()
                    probs, _ = self.model(Xt)
                    loss = criterion(probs, yt)
                    loss.backward()
                    optimizer.step()
                self.model.eval()
                return self

            def predict_proba_with_weights(self, X):
                Xs = self.scaler.transform(X)
                Xt = torch.tensor(Xs, dtype=torch.float32)
                with torch.no_grad():
                    probs, weights = self.model(Xt)
                return probs.detach().cpu().numpy(), weights.detach().cpu().numpy()

            def predict_proba(self, X):
                probs, _ = self.predict_proba_with_weights(X)
                return np.column_stack([1.0 - probs, probs])

        model = MoEPipeline(n_features=X_train.shape[1], random_state=local_random_state)
    elif args.meta_model == "logistic":
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=int(args.max_iter), random_state=local_random_state)),
        ])
    elif args.meta_model == "svm":
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="linear", probability=True, random_state=local_random_state)),
        ])
    elif args.meta_model == "xgb":
        if not XGBOOST_AVAILABLE:
            raise ImportError("xgboost is required for --meta_model xgb")
        model = XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=local_random_state,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unsupported meta model: {args.meta_model}")

    model.fit(X_train, y_train)

    train_prob = model.predict_proba(X_train)[:, 1]
    if getattr(args, "threshold_mode", "fixed") == "balanced_accuracy":
        threshold = find_best_threshold(y_train, train_prob)
    else:
        threshold = 0.5

    if args.meta_model == "moe":
        test_prob, gate_weights = model.predict_proba_with_weights(X_test)
    else:
        test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= threshold).astype(int)
    metrics = compute_metrics(y_test, test_pred, test_prob)

    if args.meta_model in {"logistic", "svm"}:
        if args.meta_model == "logistic":
            coef = model.named_steps["model"].coef_[0]
            intercept = float(model.named_steps["model"].intercept_[0])
        else:
            coef = model.named_steps["model"].coef_[0]
            intercept = float(model.named_steps["model"].intercept_[0])
    elif args.meta_model == "moe":
        coef = np.zeros(len(feature_cols), dtype=float)
        intercept = 0.0
    else:
        coef = np.asarray(getattr(model, "feature_importances_", np.zeros(len(feature_cols))), dtype=float)
        base_score = getattr(model, "base_score", 0.5)
        intercept = float(base_score) if base_score is not None else 0.5
    return metrics, test_pred, test_prob, coef, intercept, threshold, gate_weights


def main() -> None:
    args = parse_args()
    ensure_dir(args.out_dir)
    np.random.seed(args.random_state)
    torch.manual_seed(args.random_state)

    aliases = parse_model_aliases(args.include_models)
    specs = specs_for_args(args, aliases)
    if args.meta_model == "moe":
        meta_df = assemble_moe_dataset(specs)
    else:
        meta_df = assemble_meta_dataset(specs)
    feature_cols = [col for col in meta_df.columns if col not in {"gene_id", "true_label"}]
    feature_aliases = [spec.alias for spec in specs]

    meta_df = meta_df.copy()
    meta_df["fold"] = -1
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.random_state)
    for fold_idx, (_, test_idx) in enumerate(skf.split(np.zeros(len(meta_df)), meta_df["true_label"]), start=1):
        meta_df.loc[test_idx, "fold"] = fold_idx
    fold_values = sorted(meta_df["fold"].unique())
    if len(fold_values) < 2:
        raise ValueError("Stacking requires predictions from at least two folds")

    print("Aligned stacking dataset rows per fold:")
    for fold in fold_values:
        print(f"  fold {fold}: {int((meta_df['fold'] == fold).sum())}")

    metrics_rows = []
    pred_rows = []
    gate_rows = []

    for fold in fold_values:
        train_df = meta_df.loc[meta_df["fold"] != fold].copy()
        test_df = meta_df.loc[meta_df["fold"] == fold].copy()

        ens_n = max(int(getattr(args, "ensemble_size", 1)), 1)
        seed_offsets = list(range(ens_n))
        train_prob_list = []
        test_prob_list = []
        coef_list = []
        intercept_list = []
        gate_weights = None

        for seed_offset in seed_offsets:
            fold_metrics_s, test_pred_s, test_prob_s, coef_s, intercept_s, threshold_s, gate_weights_s = train_stack_on_fold(
                train_df,
                test_df,
                feature_cols,
                args,
                seed_offset=seed_offset,
            )

            # Refit on train split with same seed to get train probabilities for ensemble thresholding
            X_train = train_df[feature_cols].to_numpy(dtype=float)
            y_train = train_df["true_label"].to_numpy(dtype=int)
            local_random_state = int(args.random_state) + int(seed_offset)
            if args.meta_model == "logistic":
                model_s = Pipeline([
                    ("scaler", StandardScaler()),
                    ("model", LogisticRegression(max_iter=int(args.max_iter), random_state=local_random_state)),
                ])
            elif args.meta_model == "svm":
                model_s = Pipeline([
                    ("scaler", StandardScaler()),
                    ("model", SVC(kernel="linear", probability=True, random_state=local_random_state)),
                ])
            elif args.meta_model == "xgb":
                model_s = XGBClassifier(
                    n_estimators=100,
                    max_depth=3,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=local_random_state,
                    n_jobs=-1,
                )
            elif args.meta_model == "moe":
                class MoEPipeline:
                    def __init__(self, n_features: int, random_state: int):
                        self.scaler = StandardScaler()
                        self.model = MoEStacking(n_experts=n_features, hidden_dim=16, temperature=1.0)
                        self.random_state = random_state
                    def fit(self, X, y):
                        Xs = self.scaler.fit_transform(X)
                        Xt = torch.tensor(Xs, dtype=torch.float32)
                        yt = torch.tensor(y, dtype=torch.float32)
                        optimizer = optim.Adam(self.model.parameters(), lr=1e-2, weight_decay=1e-4)
                        criterion = nn.BCELoss()
                        self.model.train()
                        for _ in range(300):
                            optimizer.zero_grad()
                            probs, _ = self.model(Xt)
                            loss = criterion(probs, yt)
                            loss.backward()
                            optimizer.step()
                        self.model.eval()
                        return self
                    def predict_proba(self, X):
                        Xs = self.scaler.transform(X)
                        Xt = torch.tensor(Xs, dtype=torch.float32)
                        with torch.no_grad():
                            probs, weights = self.model(Xt)
                        return np.column_stack([1.0 - probs.detach().cpu().numpy(), probs.detach().cpu().numpy()])
                    def predict_proba_with_weights(self, X):
                        Xs = self.scaler.transform(X)
                        Xt = torch.tensor(Xs, dtype=torch.float32)
                        with torch.no_grad():
                            probs, weights = self.model(Xt)
                        return probs.detach().cpu().numpy(), weights.detach().cpu().numpy()
                model_s = MoEPipeline(n_features=X_train.shape[1], random_state=local_random_state)
            else:
                raise ValueError(f"Unsupported meta model: {args.meta_model}")

            model_s.fit(X_train, y_train)
            train_prob_list.append(model_s.predict_proba(X_train)[:, 1])
            test_prob_list.append(test_prob_s)
            coef_list.append(np.asarray(coef_s, dtype=float))
            intercept_list.append(float(intercept_s))
            if gate_weights_s is not None:
                gate_weights = gate_weights_s if gate_weights is None else gate_weights

        mean_train_prob = np.mean(np.stack(train_prob_list, axis=0), axis=0)
        mean_test_prob = np.mean(np.stack(test_prob_list, axis=0), axis=0)
        coef = np.mean(np.stack(coef_list, axis=0), axis=0)
        intercept = float(np.mean(np.asarray(intercept_list, dtype=float)))

        if getattr(args, "threshold_mode", "fixed") == "balanced_accuracy":
            threshold = find_best_threshold(train_df["true_label"].to_numpy(dtype=int), mean_train_prob)
        else:
            threshold = 0.5

        test_pred = (mean_test_prob >= threshold).astype(int)
        fold_metrics = compute_metrics(test_df["true_label"].to_numpy(dtype=int), test_pred, mean_test_prob)
        metrics_rows.append({"fold": int(fold), "method": f"Stack:{'+'.join(feature_aliases)}", "threshold": float(threshold), "ensemble_size": int(ens_n), **fold_metrics})
        for row_idx, (gene_id, true_label, pred, prob) in enumerate(zip(test_df["gene_id"].tolist(), test_df["true_label"].to_numpy(dtype=int), test_pred, mean_test_prob)):
            pred_rows.append({
                "fold": int(fold),
                "gene_id": gene_id,
                "true_label": int(true_label),
                "prediction": int(pred),
                "probability": float(prob),
                "method": f"Stack:{'+'.join(feature_aliases)}",
                "ensemble_size": int(ens_n),
            })
            row = {"fold": int(fold), "gene_id": gene_id, "threshold": float(threshold), "intercept": float(intercept), "ensemble_size": int(ens_n)}
            for alias, weight in zip(feature_aliases, coef):
                row[f"coef_{alias}"] = float(weight)
            if gate_weights is not None:
                for j, weight in enumerate(gate_weights[row_idx]):
                    row[f"gate_{j+1}"] = float(weight)
            gate_rows.append(row)

        print(f"Fold {fold}: acc={fold_metrics['accuracy']:.4f} f1={fold_metrics['f1']:.4f} auc={fold_metrics['auc']:.4f} ens={ens_n}")

    metrics_df = pd.DataFrame(metrics_rows)
    preds_df = pd.DataFrame(pred_rows)
    gate_df = pd.DataFrame(gate_rows)
    preds_df, uncertainty_bins_df, uncertainty_summary_df = build_uncertainty_outputs(preds_df)

    tag = f"_{args.run_tag}" if args.run_tag else ""
    metrics_path = os.path.join(args.out_dir, f"moe{tag}_metrics_per_fold.csv")
    preds_path = os.path.join(args.out_dir, f"moe{tag}_predictions.csv")
    gate_path = os.path.join(args.out_dir, f"moe{tag}_gate_weights.csv")
    summary_path = os.path.join(args.out_dir, f"moe{tag}_summary.csv")
    uncertainty_bin_path = os.path.join(args.out_dir, f"moe{tag}_uncertainty_confidence_bins.csv")
    uncertainty_summary_path = os.path.join(args.out_dir, f"moe{tag}_uncertainty_summary.csv")

    metrics_df.to_csv(metrics_path, index=False)
    preds_df.to_csv(preds_path, index=False)
    gate_df.to_csv(gate_path, index=False)
    uncertainty_bins_df.to_csv(uncertainty_bin_path, index=False)
    uncertainty_summary_df.to_csv(uncertainty_summary_path, index=False)

    summary = pd.DataFrame([{
        "method": f"Stack:{'+'.join(feature_aliases)}",
        "n_folds": int(metrics_df["fold"].nunique()),
        "accuracy_mean": float(metrics_df["accuracy"].mean()),
        "accuracy_std": float(metrics_df["accuracy"].std(ddof=1)),
        "precision_mean": float(metrics_df["precision"].mean()),
        "precision_std": float(metrics_df["precision"].std(ddof=1)),
        "recall_mean": float(metrics_df["recall"].mean()),
        "recall_std": float(metrics_df["recall"].std(ddof=1)),
        "f1_mean": float(metrics_df["f1"].mean()),
        "f1_std": float(metrics_df["f1"].std(ddof=1)),
        "auc_mean": float(metrics_df["auc"].mean()),
        "auc_std": float(metrics_df["auc"].std(ddof=1)),
    }])
    summary.to_csv(summary_path, index=False)

    print("\nSaved:")
    print(f"  {metrics_path}")
    print(f"  {preds_path}")
    print(f"  {gate_path}")
    print(f"  {summary_path}")
    print(f"  {uncertainty_bin_path}")
    print(f"  {uncertainty_summary_path}")
    print("\nMoE summary:")
    print(summary.to_string(index=False))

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
