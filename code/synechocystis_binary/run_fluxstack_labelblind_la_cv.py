from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from synechocystis_stacking_4class import build_feature_matrix, load_alloc_features
from train_4class_gnn import load_per_gene_flux


BASE = Path("/home/huangjiesheng/flux_sampling")
OUT_DIR = BASE / "Synechocystis sp/final/labelblind_la_kofba/fluxstack_la_cv"

LABEL_CSV = BASE / "Synechocystis sp/figures/source_data/fig4_crispri_threshold_state_heatmap_row_order.csv"
DATA_DIR = BASE / "data/synechocystis_crispri_full"
PREFIX = "syn_323_alloc"
ALLOC_CSV = BASE / "_proteome_alloc_raw.csv"
ANNO_NPZ = BASE / "data/synechocystis_crispri_full/syn_323_annotation.npz"
LA_FEATURES = BASE / "Synechocystis sp/final/labelblind_la_kofba/la_kofba_labelblind_features.csv"
LA_METADATA = BASE / "Synechocystis sp/final/labelblind_la_kofba/la_kofba_labelblind_metadata.json"
MFG_CSV = BASE / "Synechocystis sp/lstm_gnn_4class_mfg_tuned4_predictions.csv"
FCORR_CSV = BASE / "Synechocystis sp/lstm_gnn_4class_fcorr_tuned_predictions.csv"

SHORT_LIST = ["LIE", "LLE", "HLE", "LINE"]
CLASS_TO_ID = {s: i for i, s in enumerate(SHORT_LIST)}
N_CLASSES = 4
SEEDS = [11, 22, 33, 42, 55, 66, 77, 88, 99, 123]
N_FOLDS = 5
INNER_FOLDS = 5
XGB_N_ESTIMATORS = 600
RF_N_ESTIMATORS = 500
GBM_N_ESTIMATORS = 300


def load_labels() -> pd.DataFrame:
    labels = pd.read_csv(LABEL_CSV)
    labels = labels[labels["threshold_class_short"].isin(CLASS_TO_ID)].copy()
    labels["y"] = labels["threshold_class_short"].map(CLASS_TO_ID).astype(int)
    labels["class"] = labels["threshold_class_short"]
    return labels[["gene_id", "y", "class"]].drop_duplicates("gene_id")


def load_gnn_probs(path: Path, gene_order: list[str]) -> np.ndarray:
    df = pd.read_csv(path).set_index("gene_id")
    out = np.full((len(gene_order), N_CLASSES), 1.0 / N_CLASSES, dtype=np.float32)
    for i, gene in enumerate(gene_order):
        if gene not in df.index:
            continue
        row = df.loc[gene]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        for j, cls in enumerate(SHORT_LIST):
            out[i, j] = float(row[f"p_{cls}"])
    return out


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
    excluded = {"gene_id", "gene_label", "la_predicted_category"}
    cols = [
        c for c in feat.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(feat[c])
    ]
    lookup = feat.set_index("gene_id")[cols]
    missing = [g for g in gene_order if g not in lookup.index]
    if missing:
        raise RuntimeError(f"missing LabelBlind-LA features for {len(missing)} genes, e.g. {missing[:10]}")
    X = lookup.loc[gene_order].to_numpy(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), cols


def make_xgb(seed: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=N_CLASSES,
        n_estimators=XGB_N_ESTIMATORS,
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


def make_rf(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=4,
    )


def make_gbm(seed: int) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        n_estimators=GBM_N_ESTIMATORS,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        random_state=seed,
    )


def sample_weights(y_train: np.ndarray) -> np.ndarray:
    counts = np.bincount(y_train, minlength=N_CLASSES).astype(float)
    weights = counts.sum() / (N_CLASSES * np.maximum(counts, 1.0))
    return weights[y_train]


def fit_base_probs(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    oof = np.zeros((len(train_idx), N_CLASSES), dtype=np.float32)
    test_accum = np.zeros((len(test_idx), N_CLASSES), dtype=np.float32)
    inner = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)

    for inner_fold, (itr_pos, ival_pos) in enumerate(inner.split(X[train_idx], y[train_idx]), 1):
        itr = train_idx[itr_pos]
        ival = train_idx[ival_pos]
        model = make_model(name, seed + inner_fold)
        fit_model(model, name, X[itr], y[itr])
        oof[ival_pos] = model.predict_proba(X[ival])
        test_accum += model.predict_proba(X[test_idx]) / INNER_FOLDS

    return oof, test_accum


def make_model(name: str, seed: int):
    if name.endswith("_rf"):
        return make_rf(seed)
    if name.endswith("_gbm"):
        return make_gbm(seed)
    return make_xgb(seed)


def fit_model(model, name: str, X: np.ndarray, y: np.ndarray) -> None:
    if name.endswith("_rf") or name.endswith("_gbm"):
        model.fit(X, y)
    else:
        model.fit(X, y, sample_weight=sample_weights(y))


def evaluate(method: str, seed: int, fold: int, y_true: np.ndarray, probs: np.ndarray) -> dict:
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


def prediction_rows(method: str, seed: int, fold: int, gene_order: list[str], idx: np.ndarray,
                    y: np.ndarray, probs: np.ndarray) -> list[dict]:
    pred = probs.argmax(axis=1)
    rows = []
    for local_i, global_i in enumerate(idx):
        rows.append({
            "method": method,
            "seed": seed,
            "fold": fold,
            "gene_id": gene_order[global_i],
            "true_label": int(y[global_i]),
            "true_class": SHORT_LIST[int(y[global_i])],
            "pred_label": int(pred[local_i]),
            "pred_class": SHORT_LIST[int(pred[local_i])],
            **{f"p_{cls}": float(probs[local_i, j]) for j, cls in enumerate(SHORT_LIST)},
        })
    return rows


def confusion_rows(method: str, seed: int, fold: int, y_true: np.ndarray, probs: np.ndarray) -> list[dict]:
    pred = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, pred, labels=[0, 1, 2, 3])
    rows = []
    for i, true_cls in enumerate(SHORT_LIST):
        for j, pred_cls in enumerate(SHORT_LIST):
            rows.append({
                "method": method,
                "seed": seed,
                "fold": fold,
                "true_class": true_cls,
                "pred_class": pred_cls,
                "n": int(cm[i, j]),
            })
    return rows


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    out = metrics.groupby("method", sort=False).agg(["mean", "std"]).reset_index()
    out.columns = [
        "_".join([str(x) for x in col if x]).rstrip("_")
        if isinstance(col, tuple) else str(col)
        for col in out.columns
    ]
    return out


def main() -> None:
    global SEEDS, N_FOLDS, INNER_FOLDS, XGB_N_ESTIMATORS, RF_N_ESTIMATORS, GBM_N_ESTIMATORS

    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=str(OUT_DIR))
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--outer_folds", type=int, default=N_FOLDS)
    parser.add_argument("--inner_folds", type=int, default=INNER_FOLDS)
    parser.add_argument("--xgb_estimators", type=int, default=XGB_N_ESTIMATORS)
    parser.add_argument("--rf_estimators", type=int, default=RF_N_ESTIMATORS)
    parser.add_argument("--gbm_estimators", type=int, default=GBM_N_ESTIMATORS)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.quick:
        SEEDS = [11, 42, 99]
        XGB_N_ESTIMATORS = min(args.xgb_estimators, 250)
        RF_N_ESTIMATORS = min(args.rf_estimators, 300)
        GBM_N_ESTIMATORS = min(args.gbm_estimators, 150)
    else:
        SEEDS = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        XGB_N_ESTIMATORS = args.xgb_estimators
        RF_N_ESTIMATORS = args.rf_estimators
        GBM_N_ESTIMATORS = args.gbm_estimators
    N_FOLDS = args.outer_folds
    INNER_FOLDS = args.inner_folds

    out_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels()
    per_gene = load_per_gene_flux(str(DATA_DIR), PREFIX)
    gene_order = sorted([g for g in labels["gene_id"].astype(str) if g in per_gene])
    labels = labels.set_index("gene_id").loc[gene_order].reset_index()
    y = labels["y"].to_numpy(np.int64)

    X_flux = build_feature_matrix(per_gene, gene_order)
    X_alloc = load_alloc_features(str(ALLOC_CSV), gene_order)
    X_anno = load_annotation(gene_order)
    X_la, la_cols = load_la(gene_order)
    gnn_mfg = load_gnn_probs(MFG_CSV, gene_order)
    gnn_fcorr = load_gnn_probs(FCORR_CSV, gene_order)

    print(
        f"[load] genes={len(gene_order)} flux={X_flux.shape} alloc={X_alloc.shape} "
        f"anno={X_anno.shape} la={X_la.shape}",
        flush=True,
    )
    print("[load] classes:", labels["class"].value_counts().reindex(SHORT_LIST).to_dict(), flush=True)

    notes = {
        "n_genes": len(gene_order),
        "class_order": SHORT_LIST,
        "seeds": SEEDS,
        "outer_folds": N_FOLDS,
        "inner_folds_for_base_oof": INNER_FOLDS,
        "labelblind_la_metadata": json.loads(LA_METADATA.read_text()) if LA_METADATA.exists() else {},
        "labelblind_la_n_features": int(X_la.shape[1]),
        "labelblind_la_columns": la_cols,
        "stacking_protocol": "Outer held-out fold is never used to fit base learners or meta learner. Base learner training-fold probabilities are generated out-of-fold by inner CV; outer test probabilities are averaged over inner base models. Meta learner is LogisticRegression on training-fold OOF base probabilities.",
        "quick": bool(args.quick),
        "xgb_estimators": XGB_N_ESTIMATORS,
        "rf_estimators": RF_N_ESTIMATORS,
        "gbm_estimators": GBM_N_ESTIMATORS,
    }
    (out_dir / "run_notes.json").write_text(json.dumps(notes, indent=2))
    labels.to_csv(out_dir / "common_gene_labels.csv", index=False)

    base_features = {
        "XGB_flux": X_flux,
        "XGB_alloc": X_alloc,
        "XGB_anno": X_anno,
        "RF_anno_rf": X_anno,
        "GBM_anno_gbm": X_anno,
        "LabelBlind-LA-XGB": X_la,
    }

    metric_rows = []
    pred_rows = []
    conf_rows = []
    meta_coef_rows = []

    for seed in SEEDS:
        outer = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for fold, (train_idx, test_idx) in enumerate(outer.split(X_flux, y), 1):
            train_parts = {
                "GNN_mfg": gnn_mfg[train_idx],
                "GNN_fcorr": gnn_fcorr[train_idx],
            }
            test_parts = {
                "GNN_mfg": gnn_mfg[test_idx],
                "GNN_fcorr": gnn_fcorr[test_idx],
            }

            for name, X in base_features.items():
                train_prob, test_prob = fit_base_probs(name, X, y, train_idx, test_idx, seed + 100 * fold)
                train_parts[name] = train_prob
                test_parts[name] = test_prob
                public_name = name.replace("_rf", "").replace("_gbm", "")
                metric_rows.append(evaluate(public_name, seed, fold, y[test_idx], test_prob))

            for gnn_name in ["GNN_mfg", "GNN_fcorr"]:
                metric_rows.append(evaluate(gnn_name, seed, fold, y[test_idx], test_parts[gnn_name]))

            base_order_no_la = ["GNN_mfg", "GNN_fcorr", "XGB_flux", "XGB_alloc", "XGB_anno", "RF_anno_rf", "GBM_anno_gbm"]
            base_order_la = base_order_no_la + ["LabelBlind-LA-XGB"]

            for stack_name, order in [
                ("FluxStack", base_order_no_la),
                ("FluxStack+LabelBlind-LA", base_order_la),
            ]:
                Xtr_meta = np.hstack([train_parts[name] for name in order])
                Xte_meta = np.hstack([test_parts[name] for name in order])
                meta = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(max_iter=3000, C=1.0, random_state=seed),
                )
                meta.fit(Xtr_meta, y[train_idx])
                probs = meta.predict_proba(Xte_meta)
                metric_rows.append(evaluate(stack_name, seed, fold, y[test_idx], probs))
                pred_rows.extend(prediction_rows(stack_name, seed, fold, gene_order, test_idx, y, probs))
                conf_rows.extend(confusion_rows(stack_name, seed, fold, y[test_idx], probs))

                lr = meta.named_steps["logisticregression"]
                for class_i, class_name in enumerate(SHORT_LIST):
                    for feat_i, coef in enumerate(lr.coef_[class_i]):
                        base_i = feat_i // N_CLASSES
                        prob_i = feat_i % N_CLASSES
                        meta_coef_rows.append({
                            "stack": stack_name,
                            "seed": seed,
                            "fold": fold,
                            "class": class_name,
                            "base": order[base_i],
                            "probability_feature": SHORT_LIST[prob_i],
                            "coef": float(coef),
                        })

            print(f"[cv] seed={seed} fold={fold}/{N_FOLDS}", flush=True)

    metrics = pd.DataFrame(metric_rows)
    preds = pd.DataFrame(pred_rows)
    confusion = pd.DataFrame(conf_rows)
    coefs = pd.DataFrame(meta_coef_rows)
    summary = summarize(metrics)

    metrics.to_csv(out_dir / "cv_fold_metrics.csv", index=False)
    summary.to_csv(out_dir / "cv_summary.csv", index=False)
    preds.to_csv(out_dir / "stack_predictions.csv", index=False)
    confusion.to_csv(out_dir / "stack_confusion.csv", index=False)
    coefs.to_csv(out_dir / "meta_coefficients.csv", index=False)

    show_cols = [
        "method",
        "accuracy_mean", "accuracy_std",
        "balanced_accuracy_mean", "balanced_accuracy_std",
        "macro_f1_mean", "macro_f1_std",
        "f1_LIE_mean", "f1_LLE_mean", "f1_HLE_mean", "f1_LINE_mean",
    ]
    print("\n=== FluxStack + LabelBlind-LA CV ===")
    print(summary[show_cols].to_string(index=False))
    print(f"\n[save] {out_dir}")


if __name__ == "__main__":
    main()
