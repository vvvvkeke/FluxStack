from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from audit_labelblind_la_vs_fcl import (
    BASE,
    FCL_DIR,
    LA_FEATURES,
    LA_METADATA,
    LABEL_CSV,
    SEEDS,
    SHORT_LIST,
    fcl_feature_matrix,
    la_feature_matrix,
    load_labels,
    load_noec_per_gene,
    sample_weights,
)


OUT_DIR = BASE / "Synechocystis sp/final/labelblind_la_kofba/annotation_stack_cv"
ANNO_NPZ = BASE / "data/synechocystis_crispri_full/syn_323_annotation.npz"
N_FOLDS = 5
INNER_FOLDS = 4
N_CLASSES = 4


def load_annotation(gene_order: list[str]) -> np.ndarray:
    ann = np.load(ANNO_NPZ, allow_pickle=True)
    genes = [str(g) for g in ann["gene_order"]]
    lookup = {g: ann["X"][i] for i, g in enumerate(genes)}
    out = np.zeros((len(gene_order), ann["X"].shape[1]), dtype=np.float32)
    for i, gene in enumerate(gene_order):
        if gene in lookup:
            out[i] = lookup[gene]
    return out


def make_xgb(seed: int, depth: int = 4, trees: int = 400, lr: float = 0.04) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=N_CLASSES,
        n_estimators=trees,
        max_depth=depth,
        learning_rate=lr,
        subsample=0.9,
        colsample_bytree=0.7,
        reg_lambda=2.0,
        reg_alpha=0.1,
        random_state=seed,
        eval_metric="mlogloss",
        n_jobs=4,
        tree_method="hist",
    )


def make_rf(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=4,
    )


def make_gbm(seed: int) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        n_estimators=220,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.85,
        random_state=seed,
    )


def fit_model(name: str, X: np.ndarray, y: np.ndarray, seed: int):
    if name == "LabelBlind-LA-XGB":
        model = make_xgb(seed, depth=4, trees=450, lr=0.04)
        model.fit(X, y, sample_weight=sample_weights(y))
        return model
    if name == "FCL-RF NoEC":
        model = make_rf(seed)
        model.fit(X, y)
        return model
    if name == "XGB_anno":
        model = make_xgb(seed, depth=3, trees=350, lr=0.04)
        model.fit(X, y, sample_weight=sample_weights(y))
        return model
    if name == "RF_anno":
        model = make_rf(seed)
        model.fit(X, y)
        return model
    if name == "GBM_anno":
        model = make_gbm(seed)
        model.fit(X, y)
        return model
    raise ValueError(name)


def full_proba(model, X: np.ndarray) -> np.ndarray:
    p = model.predict_proba(X)
    out = np.zeros((X.shape[0], N_CLASSES), dtype=np.float32)
    for j, cls in enumerate(model.classes_):
        out[:, int(cls)] = p[:, j]
    return out


def oof_and_test(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    oof = np.zeros((len(train_idx), N_CLASSES), dtype=np.float32)
    y_train = y[train_idx]
    inner = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
    for inner_fold, (tr_rel, va_rel) in enumerate(inner.split(np.zeros(len(train_idx)), y_train), 1):
        tr_abs = train_idx[tr_rel]
        va_abs = train_idx[va_rel]
        model = fit_model(name, X[tr_abs], y[tr_abs], seed + inner_fold)
        oof[va_rel] = full_proba(model, X[va_abs])
    final = fit_model(name, X[train_idx], y[train_idx], seed + 1000)
    test = full_proba(final, X[test_idx])
    return oof, test


def evaluate(method: str, seed: int, fold: int, y_true: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(axis=1)
    per = f1_score(y_true, pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    row = {
        "method": method,
        "seed": int(seed),
        "fold": int(fold),
        "n_test": int(len(y_true)),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro", labels=[0, 1, 2, 3], zero_division=0),
        "weighted_f1": f1_score(y_true, pred, average="weighted", labels=[0, 1, 2, 3], zero_division=0),
    }
    for i, cls in enumerate(SHORT_LIST):
        row[f"f1_{cls}"] = per[i]
    return row


def weighted_average_by_oof(oof_probs: list[np.ndarray], test_probs: list[np.ndarray], y_train: np.ndarray) -> tuple[np.ndarray, list[float]]:
    weights = []
    for p in oof_probs:
        score = f1_score(y_train, p.argmax(axis=1), average="macro", labels=[0, 1, 2, 3], zero_division=0)
        weights.append(max(float(score), 0.05))
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    stacked = np.stack(test_probs, axis=0)
    return np.tensordot(w, stacked, axes=(0, 0)), weights


def fit_lr_meta(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, seed: int) -> np.ndarray:
    meta = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=5000, C=0.3, class_weight="balanced", random_state=seed)),
    ])
    meta.fit(X_train, y_train)
    return meta.predict_proba(X_test)


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    out = metrics.groupby("method", sort=False).agg(["mean", "std"]).reset_index()
    out.columns = [
        "_".join([str(x) for x in col if x]).rstrip("_")
        if isinstance(col, tuple) else str(col)
        for col in out.columns
    ]
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    noec = load_noec_per_gene()
    gene_order = sorted([g for g in labels["gene_id"].astype(str) if g in noec])
    labels = labels.set_index("gene_id").loc[gene_order].reset_index()
    y = labels["y"].to_numpy(np.int64)

    X_la, la_cols = la_feature_matrix(gene_order, LA_FEATURES)
    X_fcl = fcl_feature_matrix(noec, gene_order)
    X_anno = load_annotation(gene_order)
    X_by_base = {
        "LabelBlind-LA-XGB": X_la,
        "FCL-RF NoEC": X_fcl,
        "XGB_anno": X_anno,
        "RF_anno": X_anno,
        "GBM_anno": X_anno,
    }
    base_order = list(X_by_base)

    rows = []
    pred_rows = []
    weight_rows = []
    idx = np.arange(len(y))
    for seed in SEEDS:
        cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y), 1):
            oof_by_base: dict[str, np.ndarray] = {}
            test_by_base: dict[str, np.ndarray] = {}
            for base, X in X_by_base.items():
                oof, test = oof_and_test(base, X, y, tr, te, seed + 100 * fold + len(oof_by_base))
                oof_by_base[base] = oof
                test_by_base[base] = test
                rows.append(evaluate(base, seed, fold, y[te], test))

            combos = {
                "Stack-LA+Anno": ["LabelBlind-LA-XGB", "XGB_anno", "RF_anno", "GBM_anno"],
                "Stack-LA+Anno+FCL": base_order,
                "Stack-AnnoOnly": ["XGB_anno", "RF_anno", "GBM_anno"],
            }
            for combo_name, keys in combos.items():
                oof_list = [oof_by_base[k] for k in keys]
                test_list = [test_by_base[k] for k in keys]
                y_train = y[tr]

                avg = np.mean(np.stack(test_list, axis=0), axis=0)
                rows.append(evaluate(f"{combo_name}-avg", seed, fold, y[te], avg))

                wavg, weights = weighted_average_by_oof(oof_list, test_list, y_train)
                rows.append(evaluate(f"{combo_name}-wavg", seed, fold, y[te], wavg))
                for key, weight in zip(keys, weights):
                    weight_rows.append({
                        "method": f"{combo_name}-wavg",
                        "seed": int(seed),
                        "fold": int(fold),
                        "base": key,
                        "raw_oof_macro_f1_weight": float(weight),
                    })

                X_meta_train = np.hstack(oof_list)
                X_meta_test = np.hstack(test_list)
                lr_probs = fit_lr_meta(X_meta_train, y_train, X_meta_test, seed + fold)
                rows.append(evaluate(f"{combo_name}-lrmeta", seed, fold, y[te], lr_probs))

                if combo_name == "Stack-LA+Anno+FCL":
                    pred = lr_probs.argmax(axis=1)
                    for local_i, global_i in enumerate(te):
                        pred_rows.append({
                            "method": f"{combo_name}-lrmeta",
                            "seed": int(seed),
                            "fold": int(fold),
                            "gene_id": gene_order[global_i],
                            "true_label": int(y[global_i]),
                            "true_class": SHORT_LIST[int(y[global_i])],
                            "pred_label": int(pred[local_i]),
                            "pred_class": SHORT_LIST[int(pred[local_i])],
                            **{f"p_{cls}": float(lr_probs[local_i, j]) for j, cls in enumerate(SHORT_LIST)},
                        })
            print(f"[cv] seed={seed} fold={fold}/{N_FOLDS}", flush=True)

    metrics = pd.DataFrame(rows)
    summary = summarize(metrics)
    preds = pd.DataFrame(pred_rows)
    weights = pd.DataFrame(weight_rows)

    metrics.to_csv(OUT_DIR / "annotation_stack_fold_metrics.csv", index=False)
    summary.to_csv(OUT_DIR / "annotation_stack_summary.csv", index=False)
    preds.to_csv(OUT_DIR / "annotation_stack_predictions.csv", index=False)
    weights.to_csv(OUT_DIR / "annotation_stack_wavg_weights.csv", index=False)
    labels.to_csv(OUT_DIR / "common_gene_labels.csv", index=False)
    (OUT_DIR / "run_notes.json").write_text(json.dumps({
        "label_csv": str(LABEL_CSV),
        "fcl_dir": str(FCL_DIR),
        "la_features": str(LA_FEATURES),
        "la_metadata": str(LA_METADATA),
        "annotation_npz": str(ANNO_NPZ),
        "n_genes": int(len(gene_order)),
        "class_counts": labels["class"].value_counts().reindex(SHORT_LIST).fillna(0).astype(int).to_dict(),
        "seeds": SEEDS,
        "outer_folds": N_FOLDS,
        "inner_folds_for_oof_meta": INNER_FOLDS,
        "base_order": base_order,
        "la_n_features": int(X_la.shape[1]),
        "fcl_n_features": int(X_fcl.shape[1]),
        "anno_n_features": int(X_anno.shape[1]),
        "la_columns": la_cols,
    }, indent=2))

    show_cols = [
        "method",
        "accuracy_mean", "accuracy_std",
        "balanced_accuracy_mean", "balanced_accuracy_std",
        "macro_f1_mean", "macro_f1_std",
        "f1_LIE_mean", "f1_LLE_mean", "f1_HLE_mean", "f1_LINE_mean",
    ]
    print("\n=== Annotation-assisted LabelBlind-LA CV ===")
    print(summary[show_cols].sort_values(["accuracy_mean", "macro_f1_mean"], ascending=False).to_string(index=False))
    print(f"\n[save] {OUT_DIR}")


if __name__ == "__main__":
    main()
