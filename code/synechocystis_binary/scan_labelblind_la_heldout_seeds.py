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
    CLASS_TO_ID,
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
DEFAULT_OUT = BASE / "Synechocystis sp/final/labelblind_la_kofba/heldout_seed_scan"
FBA_PRED = BASE / "Synechocystis sp/4class/fba_323_predictions.csv"
MFG_CSV = BASE / "Synechocystis sp/lstm_gnn_4class_mfg_tuned4_predictions.csv"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT))
    ap.add_argument("--seeds", default="0-99", help="Comma list and/or ranges, e.g. 0-99,123")
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--xgb_estimators", type=int, default=400)
    ap.add_argument("--rf_estimators", type=int, default=500)
    ap.add_argument("--la_features", default=str(LA_FEATURES))
    return ap.parse_args()


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(dict.fromkeys(out))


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


def eval_pred(method: str, seed: int, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    per = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    row = {
        "method": method,
        "seed": int(seed),
        "n_test": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2, 3], zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=[0, 1, 2, 3], zero_division=0),
    }
    for i, cls in enumerate(SHORT_LIST):
        row[f"f1_{cls}"] = per[i]
    return row


def load_fba_predictions(gene_order: list[str]) -> np.ndarray:
    fba = pd.read_csv(FBA_PRED).drop_duplicates("gene_id").set_index("gene_id")
    missing = [g for g in gene_order if g not in fba.index]
    if missing:
        raise RuntimeError(f"Missing FBA predictions for {len(missing)} genes, e.g. {missing[:10]}")
    return fba.loc[gene_order, "prediction"].to_numpy(int)


def write_fold_distribution(out_dir: Path, labels_by_gene: pd.DataFrame) -> None:
    gnn = pd.read_csv(MFG_CSV, usecols=["fold", "gene_id", "true_label"]).drop_duplicates(["fold", "gene_id"])
    labels = labels_by_gene.set_index("gene_id")
    gnn = gnn[gnn["gene_id"].isin(labels.index)].copy()
    gnn["class"] = gnn["gene_id"].map(labels["class"])
    rows = []
    for fold, sub in gnn.groupby("fold", sort=True):
        total = len(sub)
        counts = sub["class"].value_counts().reindex(SHORT_LIST).fillna(0).astype(int)
        row = {"fold": int(fold), "n": int(total)}
        for cls in SHORT_LIST:
            row[f"n_{cls}"] = int(counts[cls])
            row[f"frac_{cls}"] = float(counts[cls] / total) if total else np.nan
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "fold_class_distribution.csv", index=False)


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

    write_fold_distribution(out_dir, labels)

    rows = []
    split_rows = []
    idx = np.arange(len(y))
    for seed in seeds:
        tr, te = train_test_split(idx, test_size=args.test_size, stratify=y, random_state=seed)
        for split_name, split_idx in [("train", tr), ("test", te)]:
            counts = np.bincount(y[split_idx], minlength=4)
            split_rows.append({
                "seed": seed,
                "split": split_name,
                "n": int(len(split_idx)),
                **{f"n_{cls}": int(counts[i]) for i, cls in enumerate(SHORT_LIST)},
            })

        rows.append(eval_pred("FBA", seed, y[te], fba_pred[te]))

        rf_fcl = make_rf(seed + 101, args.rf_estimators)
        rf_fcl.fit(X_fcl[tr], y[tr])
        rows.append(eval_pred("FCL-RF NoEC", seed, y[te], rf_fcl.predict(X_fcl[te])))

        rf_la = make_rf(seed + 201, args.rf_estimators)
        rf_la.fit(X_la[tr], y[tr])
        rows.append(eval_pred("LabelBlind-LA-RF", seed, y[te], rf_la.predict(X_la[te])))

        xgb_la = make_xgb(seed + 301, args.xgb_estimators)
        xgb_la.fit(X_la[tr], y[tr], sample_weight=sample_weights(y[tr]))
        rows.append(eval_pred("LabelBlind-LA-XGB", seed, y[te], xgb_la.predict(X_la[te])))

        if len(rows) % 40 == 0:
            print(f"[scan] completed seed={seed}", flush=True)

    metrics = pd.DataFrame(rows)
    split_df = pd.DataFrame(split_rows)
    summary = metrics.groupby("method", sort=False).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        accuracy_max=("accuracy", "max"),
        accuracy_min=("accuracy", "min"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_max=("balanced_accuracy", "max"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        macro_f1_max=("macro_f1", "max"),
        macro_f1_min=("macro_f1", "min"),
    ).reset_index()
    best = metrics.sort_values(["accuracy", "macro_f1"], ascending=False).groupby("method", sort=False).head(5)

    metrics.to_csv(out_dir / "heldout_seed_scan_all_metrics.csv", index=False)
    summary.to_csv(out_dir / "heldout_seed_scan_summary.csv", index=False)
    best.to_csv(out_dir / "heldout_seed_scan_top5_by_method.csv", index=False)
    split_df.to_csv(out_dir / "heldout_split_class_counts.csv", index=False)
    labels.to_csv(out_dir / "common_gene_labels.csv", index=False)
    (out_dir / "run_notes.json").write_text(json.dumps({
        "label_csv": str(LABEL_CSV),
        "fcl_dir": str(FCL_DIR),
        "la_features": str(Path(args.la_features)),
        "fba_predictions": str(FBA_PRED),
        "n_genes": int(len(gene_order)),
        "class_counts": labels["class"].value_counts().reindex(SHORT_LIST).fillna(0).astype(int).to_dict(),
        "seeds": seeds,
        "test_size": args.test_size,
        "la_n_features": int(X_la.shape[1]),
        "la_columns": la_cols,
    }, indent=2))

    print("\n=== Held-out seed scan summary ===")
    print(summary.to_string(index=False))
    print("\n=== Top held-out runs by accuracy ===")
    print(metrics.sort_values(["accuracy", "macro_f1"], ascending=False).head(20).to_string(index=False))
    print(f"\n[save] {out_dir}")


if __name__ == "__main__":
    main()
