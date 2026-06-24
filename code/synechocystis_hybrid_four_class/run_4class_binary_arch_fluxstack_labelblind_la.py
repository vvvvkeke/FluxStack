from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from synechocystis_stacking_4class import build_feature_matrix, load_alloc_features
from train_4class_gnn import load_per_gene_flux


BASE = Path("/home/huangjiesheng/flux_sampling")
OUT_DIR = BASE / "Synechocystis sp/final/labelblind_la_kofba/fluxstack_4class_binary_arch"

LABEL_CSV = BASE / "Synechocystis sp/figures/source_data/fig4_crispri_threshold_state_heatmap_row_order.csv"
DATA_DIR = BASE / "data/synechocystis_crispri_full"
PREFIX = "syn_323_alloc"
ALLOC_CSV = BASE / "_proteome_alloc_raw.csv"
ANNO_NPZ = BASE / "data/synechocystis_crispri_full/syn_323_annotation.npz"
LA_FEATURES = BASE / "Synechocystis sp/final/labelblind_la_kofba/la_kofba_labelblind_features.csv"
LA_METADATA = BASE / "Synechocystis sp/final/labelblind_la_kofba/la_kofba_labelblind_metadata.json"
MFG_CSV = BASE / "Synechocystis sp/lstm_gnn_4class_mfg_tuned4_predictions.csv"
FCORR_CSV = BASE / "Synechocystis sp/lstm_gnn_4class_fcorr_tuned_predictions.csv"

SHORT = ["LIE", "LLE", "HLE", "LINE"]
CLASS_TO_ID = {c: i for i, c in enumerate(SHORT)}
N_CLASSES = 4


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(OUT_DIR))
    ap.add_argument("--xgb_estimators", type=int, default=600)
    ap.add_argument("--rf_estimators", type=int, default=500)
    ap.add_argument("--gbm_estimators", type=int, default=300)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def load_labels() -> pd.DataFrame:
    labels = pd.read_csv(LABEL_CSV)
    labels = labels[labels["threshold_class_short"].isin(CLASS_TO_ID)].copy()
    labels["y"] = labels["threshold_class_short"].map(CLASS_TO_ID).astype(int)
    labels["class"] = labels["threshold_class_short"]
    return labels[["gene_id", "y", "class"]].drop_duplicates("gene_id")


def load_gnn_oof(path: Path, prefix: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    keep = ["fold", "gene_id", "true_label", *[f"p_{c}" for c in SHORT]]
    missing = set(keep).difference(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    out = df[keep].copy()
    if out.duplicated(["fold", "gene_id"]).any():
        raise ValueError(f"Duplicate fold/gene rows in {path}")
    return out.rename(
        columns={
            "true_label": f"true_label__{prefix}",
            **{f"p_{c}": f"{prefix}_{c}" for c in SHORT},
        }
    )


def load_annotation(gene_order: list[str]) -> np.ndarray:
    ann = np.load(ANNO_NPZ, allow_pickle=True)
    genes = [str(g) for g in ann["gene_order"]]
    lookup = {g: ann["X"][i] for i, g in enumerate(genes)}
    out = np.zeros((len(gene_order), ann["X"].shape[1]), dtype=np.float32)
    for i, gene in enumerate(gene_order):
        if gene in lookup:
            out[i] = lookup[gene]
    return out


def load_la(gene_order: list[str]) -> tuple[np.ndarray, list[str]]:
    feat = pd.read_csv(LA_FEATURES)
    drop = {"gene_id", "gene_label", "la_predicted_category"}
    cols = [c for c in feat.columns if c not in drop and pd.api.types.is_numeric_dtype(feat[c])]
    lookup = feat.set_index("gene_id")[cols]
    missing = [g for g in gene_order if g not in lookup.index]
    if missing:
        raise RuntimeError(f"Missing LabelBlind-LA features for {len(missing)} genes, e.g. {missing[:10]}")
    X = lookup.loc[gene_order].to_numpy(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), cols


def make_xgb(args: argparse.Namespace, seed: int) -> xgb.XGBClassifier:
    n_estimators = min(args.xgb_estimators, 250) if args.quick else args.xgb_estimators
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=N_CLASSES,
        n_estimators=n_estimators,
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


def make_rf(args: argparse.Namespace, seed: int) -> RandomForestClassifier:
    n_estimators = min(args.rf_estimators, 300) if args.quick else args.rf_estimators
    return RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=4,
    )


def make_gbm(args: argparse.Namespace, seed: int) -> GradientBoostingClassifier:
    n_estimators = min(args.gbm_estimators, 150) if args.quick else args.gbm_estimators
    return GradientBoostingClassifier(
        n_estimators=n_estimators,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        random_state=seed,
    )


def sample_weights(y_train: np.ndarray) -> np.ndarray:
    counts = np.bincount(y_train, minlength=N_CLASSES).astype(float)
    weights = counts.sum() / (N_CLASSES * np.maximum(counts, 1.0))
    return weights[y_train]


def fit_model(model, name: str, X: np.ndarray, y: np.ndarray) -> None:
    if name.startswith("XGB") or name.startswith("LabelBlind"):
        model.fit(X, y, sample_weight=sample_weights(y))
    else:
        model.fit(X, y)


def make_model(name: str, args: argparse.Namespace, seed: int):
    if name == "RF_anno":
        return make_rf(args, seed)
    if name == "GBM_anno":
        return make_gbm(args, seed)
    return make_xgb(args, seed)


def oof_probs_for_feature(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    probs = np.zeros((len(y), N_CLASSES), dtype=np.float32)
    for fold in sorted(np.unique(folds)):
        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        model = make_model(name, args, args.seed + int(fold))
        fit_model(model, name, X[train], y[train])
        probs[test] = model.predict_proba(X[test])
    return probs


def prob_cols(base: str) -> list[str]:
    return [f"{base}_{c}" for c in SHORT]


def append_probs(meta: pd.DataFrame, base: str, probs: np.ndarray) -> pd.DataFrame:
    out = meta.copy()
    for i, cls in enumerate(SHORT):
        out[f"{base}_{cls}"] = probs[:, i]
    return out


def evaluate(method: str, fold: int, y_true: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(axis=1)
    per = f1_score(y_true, pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    return {
        "method": method,
        "fold": int(fold),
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


def meta_model(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, C=1.0, random_state=seed)),
        ]
    )


def run_stack(
    meta: pd.DataFrame,
    feature_cols: list[str],
    method: str,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics = []
    preds = []
    coefs = []
    folds = meta["fold"].to_numpy()
    y = meta["y"].to_numpy(int)
    X = meta[feature_cols].to_numpy(float)

    for fold in sorted(meta["fold"].unique()):
        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        model = meta_model(args.seed)
        model.fit(X[train], y[train])
        probs = model.predict_proba(X[test])
        metrics.append(evaluate(method, int(fold), y[test], probs))
        pred = probs.argmax(axis=1)
        for local_i, global_i in enumerate(test):
            preds.append({
                "method": method,
                "fold": int(fold),
                "gene_id": meta.iloc[global_i]["gene_id"],
                "true_label": int(y[global_i]),
                "true_class": SHORT[int(y[global_i])],
                "pred_label": int(pred[local_i]),
                "pred_class": SHORT[int(pred[local_i])],
                **{f"p_{cls}": float(probs[local_i, j]) for j, cls in enumerate(SHORT)},
            })

        lr = model.named_steps["model"]
        for class_i, cls in enumerate(SHORT):
            for col, coef in zip(feature_cols, lr.coef_[class_i]):
                coefs.append({
                    "method": method,
                    "fold": int(fold),
                    "class": cls,
                    "feature": col,
                    "coef": float(coef),
                })

    return pd.DataFrame(metrics), pd.DataFrame(preds), pd.DataFrame(coefs)


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    out = metrics.groupby("method", sort=False).agg(["mean", "std"]).reset_index()
    out.columns = [
        "_".join([str(x) for x in col if x]).rstrip("_")
        if isinstance(col, tuple) else str(col)
        for col in out.columns
    ]
    return out


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels().set_index("gene_id")
    mfg = load_gnn_oof(MFG_CSV, "GNN_mfg")
    fcorr = load_gnn_oof(FCORR_CSV, "GNN_fcorr")
    meta = mfg.merge(fcorr, on=["fold", "gene_id"], how="inner")

    for col in ["true_label__GNN_mfg", "true_label__GNN_fcorr"]:
        if col not in meta.columns:
            raise RuntimeError(f"missing {col}")
    if (meta["true_label__GNN_mfg"] != meta["true_label__GNN_fcorr"]).any():
        raise ValueError("GNN true labels disagree")

    per_gene_flux = load_per_gene_flux(str(DATA_DIR), PREFIX)
    common = [
        g for g in meta["gene_id"].astype(str)
        if g in labels.index and g in per_gene_flux
    ]
    meta = meta[meta["gene_id"].isin(common)].copy()
    meta = meta.sort_values(["fold", "gene_id"]).reset_index(drop=True)
    meta["y"] = meta["gene_id"].map(labels["y"]).astype(int)
    meta["class"] = meta["gene_id"].map(labels["class"])

    if (meta["y"] != meta["true_label__GNN_mfg"]).any():
        mismatches = meta.loc[meta["y"] != meta["true_label__GNN_mfg"], ["gene_id", "y", "true_label__GNN_mfg"]]
        raise ValueError("Label CSV and GNN labels disagree:\n" + mismatches.head(10).to_string(index=False))

    gene_order = meta["gene_id"].astype(str).tolist()
    y = meta["y"].to_numpy(int)
    folds = meta["fold"].to_numpy(int)

    X_flux = build_feature_matrix(per_gene_flux, gene_order)
    X_alloc = load_alloc_features(str(ALLOC_CSV), gene_order)
    X_anno = load_annotation(gene_order)
    X_la, la_cols = load_la(gene_order)

    base_mats = {
        "XGB_flux": X_flux,
        "XGB_alloc": X_alloc,
        "XGB_anno": X_anno,
        "RF_anno": X_anno,
        "GBM_anno": X_anno,
        "LabelBlind-LA-XGB": X_la,
    }
    base_metrics = []
    for base, X in base_mats.items():
        probs = oof_probs_for_feature(base, X, y, folds, args)
        meta = append_probs(meta, base, probs)
        for fold in sorted(np.unique(folds)):
            idx = folds == fold
            base_metrics.append(evaluate(base, int(fold), y[idx], probs[idx]))
        print(f"[base] {base} OOF done", flush=True)

    base_no_la = [
        "GNN_mfg", "GNN_fcorr", "XGB_flux", "XGB_alloc",
        "XGB_anno", "RF_anno", "GBM_anno",
    ]
    base_with_la = base_no_la + ["LabelBlind-LA-XGB"]
    cols_no_la = [c for b in base_no_la for c in prob_cols(b)]
    cols_with_la = [c for b in base_with_la for c in prob_cols(b)]

    stack_metrics, stack_preds, stack_coefs = run_stack(meta, cols_no_la, "FluxStack-binary-arch-4class", args)
    la_stack_metrics, la_stack_preds, la_stack_coefs = run_stack(
        meta, cols_with_la, "FluxStack-binary-arch-4class+LabelBlind-LA", args
    )

    metrics = pd.concat([pd.DataFrame(base_metrics), stack_metrics, la_stack_metrics], ignore_index=True)
    preds = pd.concat([stack_preds, la_stack_preds], ignore_index=True)
    coefs = pd.concat([stack_coefs, la_stack_coefs], ignore_index=True)
    summary = summarize(metrics)

    meta.to_csv(out_dir / "meta_oof_features.csv", index=False)
    metrics.to_csv(out_dir / "cv_fold_metrics.csv", index=False)
    summary.to_csv(out_dir / "cv_summary.csv", index=False)
    preds.to_csv(out_dir / "stack_predictions.csv", index=False)
    coefs.to_csv(out_dir / "meta_coefficients.csv", index=False)

    notes = {
        "architecture": "Four-class CRISPRi task using original binary FluxStack fold-wise OOF meta architecture.",
        "fold_source": str(MFG_CSV),
        "n_genes": int(len(meta)),
        "class_counts": meta["class"].value_counts().reindex(SHORT).fillna(0).astype(int).to_dict(),
        "base_no_labelblind_la": base_no_la,
        "base_with_labelblind_la": base_with_la,
        "quick": bool(args.quick),
        "labelblind_la_metadata": json.loads(LA_METADATA.read_text()) if LA_METADATA.exists() else {},
        "labelblind_la_columns": la_cols,
    }
    (out_dir / "run_notes.json").write_text(json.dumps(notes, indent=2))

    show_cols = [
        "method",
        "accuracy_mean", "accuracy_std",
        "balanced_accuracy_mean", "balanced_accuracy_std",
        "macro_f1_mean", "macro_f1_std",
        "f1_LIE_mean", "f1_LLE_mean", "f1_HLE_mean", "f1_LINE_mean",
    ]
    print("\n=== 4-class CRISPRi FluxStack, Binary Architecture ===")
    print(summary[show_cols].to_string(index=False))
    print(f"\n[save] {out_dir}")


if __name__ == "__main__":
    main()
