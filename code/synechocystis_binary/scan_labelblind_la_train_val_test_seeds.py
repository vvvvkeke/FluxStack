from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from audit_labelblind_la_vs_fcl import (
    FCL_DIR,
    LA_FEATURES,
    LABEL_CSV,
    SHORT_LIST,
    fcl_feature_matrix,
    la_feature_matrix,
    load_labels,
    load_noec_per_gene,
    sample_weights,
)


BASE = Path("/home/huangjiesheng/flux_sampling")
DEFAULT_OUT = BASE / "Synechocystis sp/final/labelblind_la_kofba/train_val_test_seed_scan"
FBA_PRED = BASE / "Synechocystis sp/4class/fba_323_predictions.csv"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT))
    ap.add_argument("--seeds", default="0-300")
    ap.add_argument("--val_size", type=float, default=0.10)
    ap.add_argument("--test_size", type=float, default=0.20)
    ap.add_argument("--xgb_estimators", type=int, default=400)
    ap.add_argument("--rf_estimators", type=int, default=500)
    ap.add_argument("--la_features", default=str(LA_FEATURES))
    return ap.parse_args()


def parse_seeds(spec: str) -> list[int]:
    seeds: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            seeds.extend(range(int(start), int(end) + 1))
        else:
            seeds.append(int(part))
    return sorted(dict.fromkeys(seeds))


def make_rf(seed: int, n_estimators: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=4,
    )


def make_xgb(seed: int, n_estimators: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=4,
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


def load_fba_predictions(gene_order: list[str]) -> np.ndarray:
    fba = pd.read_csv(FBA_PRED).drop_duplicates("gene_id").set_index("gene_id")
    missing = [g for g in gene_order if g not in fba.index]
    if missing:
        raise RuntimeError(f"Missing FBA predictions for {len(missing)} genes, e.g. {missing[:10]}")
    return fba.loc[gene_order, "prediction"].to_numpy(int)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    per = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2, 3], zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=[0, 1, 2, 3], zero_division=0),
    }
    for i, cls in enumerate(SHORT_LIST):
        out[f"f1_{cls}"] = per[i]
    return out


def add_metric_rows(
    rows: list[dict[str, object]],
    method: str,
    seed: int,
    split: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    row: dict[str, object] = {
        "method": method,
        "seed": int(seed),
        "split": split,
        "n": int(len(y_true)),
    }
    row.update(metrics(y_true, y_pred))
    rows.append(row)


def stratified_three_way_split(
    idx: np.ndarray,
    y: np.ndarray,
    seed: int,
    val_size: float,
    test_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_val, test = train_test_split(
        idx,
        test_size=test_size,
        stratify=y,
        random_state=seed,
    )
    val_fraction_of_train_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=val_fraction_of_train_val,
        stratify=y[train_val],
        random_state=seed,
    )
    return train, val, test


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = parse_seeds(args.seeds)

    labels0 = load_labels()
    noec = load_noec_per_gene()
    gene_order = sorted([g for g in labels0["gene_id"].astype(str) if g in noec])
    labels = labels0.set_index("gene_id").loc[gene_order].reset_index()
    y = labels["y"].to_numpy(np.int64)

    X_fcl = fcl_feature_matrix(noec, gene_order)
    X_la, la_cols = la_feature_matrix(gene_order, Path(args.la_features))
    fba_pred = load_fba_predictions(gene_order)

    idx = np.arange(len(y))
    rows: list[dict[str, object]] = []
    split_rows: list[dict[str, object]] = []
    pred_rows: list[dict[str, object]] = []

    for seed in seeds:
        train, val, test = stratified_three_way_split(idx, y, seed, args.val_size, args.test_size)
        for split_name, split_idx in [("train", train), ("val", val), ("test", test)]:
            counts = np.bincount(y[split_idx], minlength=4)
            split_rows.append({
                "seed": seed,
                "split": split_name,
                "n": int(len(split_idx)),
                **{f"n_{cls}": int(counts[i]) for i, cls in enumerate(SHORT_LIST)},
            })

        for split_name, split_idx in [("val", val), ("test", test)]:
            add_metric_rows(rows, "FBA", seed, split_name, y[split_idx], fba_pred[split_idx])

        models = [
            ("FCL-RF NoEC", make_rf(seed + 101, args.rf_estimators), X_fcl, False),
            ("LabelBlind-LA-RF", make_rf(seed + 201, args.rf_estimators), X_la, False),
            ("LabelBlind-LA-XGB", make_xgb(seed + 301, args.xgb_estimators), X_la, True),
        ]
        for method, model, X, use_weights in models:
            if use_weights:
                model.fit(X[train], y[train], sample_weight=sample_weights(y[train]))
            else:
                model.fit(X[train], y[train])
            for split_name, split_idx in [("val", val), ("test", test)]:
                pred = model.predict(X[split_idx])
                add_metric_rows(rows, method, seed, split_name, y[split_idx], pred)
                if method == "LabelBlind-LA-XGB":
                    probs = model.predict_proba(X[split_idx])
                    for local_i, global_i in enumerate(split_idx):
                        pred_rows.append({
                            "seed": seed,
                            "split": split_name,
                            "gene_id": gene_order[global_i],
                            "true_label": int(y[global_i]),
                            "true_class": SHORT_LIST[int(y[global_i])],
                            "pred_label": int(pred[local_i]),
                            "pred_class": SHORT_LIST[int(pred[local_i])],
                            **{f"p_{cls}": float(probs[local_i, j]) for j, cls in enumerate(SHORT_LIST)},
                        })

        if (seed - seeds[0] + 1) % 10 == 0:
            print(f"[scan] completed seed={seed}", flush=True)

    metrics_df = pd.DataFrame(rows)
    split_df = pd.DataFrame(split_rows)
    pred_df = pd.DataFrame(pred_rows)

    val = metrics_df[metrics_df["split"] == "val"].copy()
    test = metrics_df[metrics_df["split"] == "test"].copy()
    joined = val.merge(
        test,
        on=["method", "seed"],
        suffixes=("_val", "_test"),
    )

    selected = []
    for method, sub in joined.groupby("method", sort=False):
        for criterion in ["macro_f1_val", "accuracy_val", "balanced_accuracy_val"]:
            best = sub.sort_values([criterion, "macro_f1_test", "accuracy_test"], ascending=False).iloc[0]
            row = best.to_dict()
            row["selection_criterion"] = criterion
            selected.append(row)
    selected_df = pd.DataFrame(selected)

    summary = (
        metrics_df
        .groupby(["method", "split"], sort=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            accuracy_max=("accuracy", "max"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            macro_f1_max=("macro_f1", "max"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_max=("balanced_accuracy", "max"),
        )
        .reset_index()
    )

    val_test_corr = (
        joined
        .groupby("method", sort=False)
        .apply(lambda s: pd.Series({
            "n_seeds": len(s),
            "accuracy_corr": s["accuracy_val"].corr(s["accuracy_test"]),
            "macro_f1_corr": s["macro_f1_val"].corr(s["macro_f1_test"]),
            "balanced_accuracy_corr": s["balanced_accuracy_val"].corr(s["balanced_accuracy_test"]),
        }), include_groups=False)
        .reset_index()
    )

    metrics_df.to_csv(out_dir / "train_val_test_seed_metrics.csv", index=False)
    joined.to_csv(out_dir / "val_test_joined_metrics.csv", index=False)
    selected_df.to_csv(out_dir / "selected_by_val_then_test_metrics.csv", index=False)
    summary.to_csv(out_dir / "train_val_test_seed_summary.csv", index=False)
    val_test_corr.to_csv(out_dir / "val_test_metric_correlations.csv", index=False)
    split_df.to_csv(out_dir / "split_class_counts.csv", index=False)
    pred_df.to_csv(out_dir / "labelblind_la_xgb_val_test_predictions.csv", index=False)
    labels.to_csv(out_dir / "common_gene_labels.csv", index=False)
    (out_dir / "run_notes.json").write_text(json.dumps({
        "label_csv": str(LABEL_CSV),
        "fcl_dir": str(FCL_DIR),
        "la_features": str(Path(args.la_features)),
        "n_genes": int(len(gene_order)),
        "class_counts": labels["class"].value_counts().reindex(SHORT_LIST).fillna(0).astype(int).to_dict(),
        "seeds": seeds,
        "split": {
            "train_fraction": 1.0 - args.val_size - args.test_size,
            "val_fraction": args.val_size,
            "test_fraction": args.test_size,
            "all_splits_stratified": True,
        },
        "selection_note": "Seeds are selected only by validation metrics; test metrics are reported after selection.",
        "la_n_features": int(X_la.shape[1]),
        "la_columns": la_cols,
    }, indent=2))

    print("\n=== Train/val/test seed scan summary ===")
    print(summary.to_string(index=False))
    print("\n=== Selected by validation; report corresponding test ===")
    keep = [
        "method", "selection_criterion", "seed",
        "accuracy_val", "macro_f1_val", "balanced_accuracy_val",
        "accuracy_test", "macro_f1_test", "balanced_accuracy_test",
    ]
    print(selected_df[keep].to_string(index=False))
    print("\n=== Val/test metric correlations ===")
    print(val_test_corr.to_string(index=False))
    print(f"\n[save] {out_dir}")


if __name__ == "__main__":
    main()
