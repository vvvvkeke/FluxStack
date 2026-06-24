from __future__ import annotations

from pathlib import Path

import pandas as pd

from audit_labelblind_la_vs_fcl import (
    BASE,
    SHORT_LIST,
    fcl_feature_matrix,
    la_feature_matrix,
    load_labels,
    load_noec_per_gene,
    run_cv,
)


OUT_DIR = BASE / "Synechocystis sp/final/labelblind_la_kofba/v2/fair_fcl_audit"
LA_V2_FEATURES = BASE / "Synechocystis sp/final/labelblind_la_kofba/v2/la_kofba_labelblind_v2_features.csv"
LA_V2_METADATA = BASE / "Synechocystis sp/final/labelblind_la_kofba/v2/la_kofba_labelblind_v2_metadata.json"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    noec = load_noec_per_gene()
    gene_order = sorted([g for g in labels["gene_id"].astype(str) if g in noec])
    labels = labels.set_index("gene_id").loc[gene_order].reset_index()
    y = labels["y"].to_numpy()

    X_fcl = fcl_feature_matrix(noec, gene_order)
    X_la, la_cols = la_feature_matrix(gene_order, LA_V2_FEATURES)
    X_by_method = {
        "FCL-RF NoEC": X_fcl,
        "LabelBlind-LA-v2-RF": X_la,
        "LabelBlind-LA-v2-XGB": X_la,
    }

    print(f"[load] genes={len(gene_order)} FCL={X_fcl.shape} LA-v2={X_la.shape}", flush=True)
    print("[load] classes:", labels["class"].value_counts().reindex(SHORT_LIST).to_dict(), flush=True)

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
    print("\n=== Fair multi-seed 5-fold CV, LabelBlind-LA v2 ===")
    print(summary[show_cols].to_string(index=False))
    print(f"\n[save] {OUT_DIR}")


if __name__ == "__main__":
    main()
