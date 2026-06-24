#!/usr/bin/env python3
from __future__ import annotations

import csv
import shutil
from pathlib import Path


PROJECT_ROOT = Path("/home/huangjiesheng/flux_sampling")
DATA_DIR = PROJECT_ROOT / "Synechocystis sp"
NO_EC_DIR = DATA_DIR / "no_ec_ablation"
FINAL_DIR = DATA_DIR / "final"
OUR_MODEL_DIR = FINAL_DIR / "our_model"
BASELINES_DIR = FINAL_DIR / "baselines"


EXPORTS = {
    OUR_MODEL_DIR: {
        DATA_DIR / "moe_final5x5_groupxgb_deepens10_metrics_per_fold.csv": "our_model_metrics_per_fold.csv",
        DATA_DIR / "moe_final5x5_groupxgb_deepens10_predictions.csv": "our_model_predictions.csv",
        DATA_DIR / "stacking_gnnmfg_gnnfcorr_xgb_sample_predictions.csv": "our_model_sample_predictions.csv",
        DATA_DIR / "moe_final5x5_groupxgb_deepens10_summary.csv": "our_model_summary.csv",
        DATA_DIR / "moe_final5x5_groupxgb_deepens10_gate_weights.csv": "our_model_gate_weights.csv",
        DATA_DIR / "moe_final5x5_groupxgb_deepens10_uncertainty_summary.csv": "our_model_uncertainty_summary.csv",
        DATA_DIR / "moe_final5x5_groupxgb_deepens10_uncertainty_confidence_bins.csv": "our_model_uncertainty_confidence_bins.csv",
    },
    BASELINES_DIR: {
        NO_EC_DIR / "cv_results.csv": "baseline_ml_metrics_per_fold.csv",
        NO_EC_DIR / "ml_predictions.csv": "baseline_ml_predictions.csv",
        DATA_DIR / "fba_metrics.csv": "baseline_fba_results.csv",
        DATA_DIR / "ecfba_metrics.csv": "baseline_ecfba_results.csv",
        DATA_DIR / "ecfba_predictions.csv": "baseline_ecfba_predictions.csv",
        NO_EC_DIR / "lstm_gnn_matched5_mfg_metrics_per_fold.csv": "baseline_gnn_mfg_metrics_per_fold.csv",
        NO_EC_DIR / "lstm_gnn_matched5_mfg_predictions.csv": "baseline_gnn_mfg_predictions.csv",
        NO_EC_DIR / "lstm_gnn_matched5_fcorr_metrics_per_fold.csv": "baseline_gnn_fcorr_metrics_per_fold.csv",
        NO_EC_DIR / "lstm_gnn_matched5_fcorr_predictions.csv": "baseline_gnn_fcorr_predictions.csv",
    },
}


STALE_EXPORTS = [
    OUR_MODEL_DIR / "ec_stacking_metrics_per_fold.csv",
    OUR_MODEL_DIR / "ec_stacking_predictions.csv",
    BASELINES_DIR / "baseline_fba_metrics.csv",
    BASELINES_DIR / "baseline_fba_predictions.csv",
]


def count_rows(csv_path: Path) -> int:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        return sum(1 for _ in reader)


def export_csvs(target: str = "all") -> None:
    OUR_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    BASELINES_DIR.mkdir(parents=True, exist_ok=True)

    selected_exports = EXPORTS
    if target == "our_model":
        selected_exports = {OUR_MODEL_DIR: EXPORTS[OUR_MODEL_DIR]}
    elif target == "baselines":
        selected_exports = {BASELINES_DIR: EXPORTS[BASELINES_DIR]}

    for stale_path in STALE_EXPORTS:
        if stale_path.exists() and (target == "all" or stale_path.parent in selected_exports):
            stale_path.unlink()
            print(f"Removed stale export: {stale_path.relative_to(DATA_DIR)}")

    for target_dir, mapping in selected_exports.items():
        for source_path, export_name in mapping.items():
            export_path = target_dir / export_name

            if not source_path.exists():
                raise FileNotFoundError(f"Missing source CSV: {source_path}")

            shutil.copy2(source_path, export_path)

            source_rows = count_rows(source_path)
            export_rows = count_rows(export_path)
            if source_rows != export_rows:
                raise ValueError(
                    f"Row count mismatch for {source_path.name}: source={source_rows}, export={export_rows}"
                )

            print(f"Exported {source_path.relative_to(PROJECT_ROOT)} -> {export_path.relative_to(DATA_DIR)} ({export_rows} rows)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export finalized Synechocystis CSV artifacts")
    parser.add_argument(
        "--target",
        choices=["all", "our_model", "baselines"],
        default="all",
        help="Subset of finalized artifacts to export",
    )
    args = parser.parse_args()

    export_csvs(target=args.target)
    print(f"Final artifacts available under: {FINAL_DIR}")
