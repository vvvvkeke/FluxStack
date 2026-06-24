#!/usr/bin/env python3
"""Collect manuscript classification metrics from packaged FluxStack data."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures" / "reproduced"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    rows = []
    binary = ROOT / "data" / "figure3_binary" / "panel_tables" / "panel_a_overall_accuracy_summary.csv"
    if binary.exists():
        b = pd.read_csv(binary)
        keep = b[["method", "display", "mean_accuracy", "se_accuracy", "mean_f1", "se_f1", "mean_auc", "se_auc", "n_folds"]].copy()
        keep.insert(0, "task", "binary_knockout")
        keep.rename(columns={"mean_accuracy": "accuracy", "se_accuracy": "accuracy_se", "mean_f1": "f1", "se_f1": "f1_se", "mean_auc": "auc", "se_auc": "auc_se"}, inplace=True)
        rows.append(keep)

    hybrid = ROOT / "data" / "hybrid_four_class" / "results" / "hybrid_seed42_direct_fba_kdfba_fcl_fluxstack_fold_values_long.csv"
    if hybrid.exists():
        h = pd.read_csv(hybrid)
        keep = h.rename(columns={"model": "method", "Accuracy": "accuracy", "Balanced Acc": "balanced_accuracy", "Macro F1": "macro_f1"})
        keep.insert(0, "task", "hybrid_four_class_seed42_fold_values")
        rows.append(keep)

    fluxstack5 = ROOT / "data" / "hybrid_four_class" / "results" / "hybrid_fluxstack_gnn_xgb_seed42_5fold_metrics.csv"
    if fluxstack5.exists():
        f = pd.read_csv(fluxstack5)
        f.insert(0, "task", "hybrid_fluxstack_seed42_5fold")
        rows.append(f)

    out = pd.concat(rows, ignore_index=True, sort=False) if rows else pd.DataFrame()
    out.to_csv(OUT / "classification_results_summary.csv", index=False)
    print((OUT / "classification_results_summary.csv").relative_to(ROOT))


if __name__ == "__main__":
    main()
