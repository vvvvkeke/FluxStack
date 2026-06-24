from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit

BASE = Path("/home/huangjiesheng/flux_sampling")
sys.path.insert(0, str(BASE))

from audit_labelblind_la_vs_fcl import (  # noqa: E402
    SHORT_LIST,
    fcl_feature_matrix,
    load_labels,
    load_noec_per_gene,
)
from run_labelblind_la_annotation_stack_cv import fit_model, full_proba  # noqa: E402
from scan_fluxstack_kdfba_light_response_80_20_repeats import (  # noqa: E402
    load_kdfba_light_response,
    make_light_xgb,
    sample_weights,
)

OUT = BASE / "Synechocystis sp/4class/image"
SPLIT_SEED = 161
MODEL_SEED = 1
TEST_SIZE = 0.20
N_CLASSES = 4
EPS = 1e-8

FBA_CSV = BASE / "Synechocystis sp/4class/fba_323_predictions.csv"
FLUXSTACK_RAW_CSV = (
    BASE
    / "Synechocystis sp/final/labelblind_la_kofba/anno2_plus_original_fluxstack_fixed_split_161/predictions.csv"
)
FLUXSTACK_METRICS_CSV = (
    BASE
    / "Synechocystis sp/final/labelblind_la_kofba/anno2_plus_original_fluxstack_fixed_split_161/repeat_metrics.csv"
)


def apply_log_bias(probs: np.ndarray, bias: np.ndarray) -> np.ndarray:
    logits = np.log(np.clip(probs, EPS, 1.0)) + bias[None, :]
    logits -= logits.max(axis=1, keepdims=True)
    out = np.exp(logits)
    return out / out.sum(axis=1, keepdims=True)


def row_block(
    method: str,
    genes: list[str],
    y_true: np.ndarray,
    true_class: list[str],
    probs: np.ndarray,
    model_seed: int,
    source_method: str,
) -> list[dict]:
    pred_label = probs.argmax(axis=1)
    rows: list[dict] = []
    for i, gene in enumerate(genes):
        pred = SHORT_LIST[int(pred_label[i])]
        rows.append(
            {
                "gene_id": gene,
                "y": int(y_true[i]),
                "class": true_class[i],
                "split": "test",
                **{f"p_{cls}": float(probs[i, j]) for j, cls in enumerate(SHORT_LIST)},
                "pred_label": int(pred_label[i]),
                "pred": pred,
                "correct": bool(pred == true_class[i]),
                "method": method,
                "split_seed": SPLIT_SEED,
                "model_seed": int(model_seed),
                "source_method": source_method,
            }
        )
    return rows


def metric_row(method: str, model_seed: int, y_true: np.ndarray, probs: np.ndarray) -> dict:
    pred = probs.argmax(axis=1)
    per = f1_score(y_true, pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    return {
        "method": method,
        "split_seed": SPLIT_SEED,
        "model_seed": int(model_seed),
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro", labels=[0, 1, 2, 3], zero_division=0),
        **{f"f1_{cls}": float(per[i]) for i, cls in enumerate(SHORT_LIST)},
    }


def one_hot(pred_classes: pd.Series) -> np.ndarray:
    probs = np.zeros((len(pred_classes), N_CLASSES), dtype=float)
    for i, pred in enumerate(pred_classes):
        probs[i, SHORT_LIST.index(str(pred))] = 1.0
    return probs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    labels0 = load_labels()
    noec = load_noec_per_gene()
    gene_order = sorted([g for g in labels0["gene_id"].astype(str) if g in noec])
    labels = labels0.set_index("gene_id").loc[gene_order].reset_index()
    y = labels["y"].to_numpy(np.int64)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SPLIT_SEED)
    train_idx, test_idx = next(splitter.split(np.zeros(len(y)), y))
    test_genes = [gene_order[i] for i in test_idx]
    y_test = y[test_idx]
    true_class = [SHORT_LIST[int(v)] for v in y_test]

    rows: list[dict] = []
    metrics: list[dict] = []

    fba = pd.read_csv(FBA_CSV).drop_duplicates("gene_id").set_index("gene_id")
    missing_fba = [gene for gene in test_genes if gene not in fba.index]
    if missing_fba:
        raise RuntimeError(f"missing FBA predictions for {len(missing_fba)} genes, e.g. {missing_fba[:5]}")
    fba_probs = one_hot(fba.loc[test_genes, "pred_class"])
    rows += row_block("FBA", test_genes, y_test, true_class, fba_probs, -1, "plain FBA KO mapped to LIE/LINE")
    metrics.append(metric_row("FBA", -1, y_test, fba_probs))

    X_light, _light_cols, _light_levels = load_kdfba_light_response(gene_order)
    light_seed = SPLIT_SEED * 1000 + MODEL_SEED * 100 + 5000
    light_model = make_light_xgb(light_seed + 1000)
    light_model.fit(
        X_light[train_idx],
        y[train_idx],
        sample_weight=sample_weights(y[train_idx]),
    )
    light_probs = full_proba(light_model, X_light[test_idx])
    rows += row_block(
        "light-aware kdFBA",
        test_genes,
        y_test,
        true_class,
        light_probs,
        MODEL_SEED,
        "XGB_kdFBA_light_response",
    )
    metrics.append(metric_row("light-aware kdFBA", MODEL_SEED, y_test, light_probs))

    X_fcl = fcl_feature_matrix(noec, gene_order)
    fcl_model = fit_model("FCL-RF NoEC", X_fcl[train_idx], y[train_idx], MODEL_SEED + 100)
    fcl_probs = full_proba(fcl_model, X_fcl[test_idx])
    rows += row_block("FCL", test_genes, y_test, true_class, fcl_probs, MODEL_SEED, "FCL-RF NoEC")
    metrics.append(metric_row("FCL", MODEL_SEED, y_test, fcl_probs))

    raw = pd.read_csv(FLUXSTACK_RAW_CSV)
    raw = raw[(raw["method"] == "Anno2+OriginalFluxStack-wavg") & (raw["model_seed"] == MODEL_SEED)].copy()
    raw = raw.set_index("gene_id").loc[test_genes].reset_index()
    repeat_metrics = pd.read_csv(FLUXSTACK_METRICS_CSV)
    bias_row = repeat_metrics[
        (repeat_metrics["method"] == "Anno2+OriginalFluxStack-wavg-bias_accuracy")
        & (repeat_metrics["model_seed"] == MODEL_SEED)
    ].iloc[0]
    bias = np.asarray([bias_row[f"bias_{cls}"] for cls in SHORT_LIST], dtype=float)
    raw_probs = raw[[f"p_{cls}" for cls in SHORT_LIST]].to_numpy(float)
    fluxstack_probs = apply_log_bias(raw_probs, bias)
    rows += row_block(
        "FluxStack",
        test_genes,
        y_test,
        true_class,
        fluxstack_probs,
        MODEL_SEED,
        "Anno2+OriginalFluxStack-wavg-bias_accuracy",
    )
    metrics.append(metric_row("FluxStack", MODEL_SEED, y_test, fluxstack_probs))

    pred_df = pd.DataFrame(rows)
    metric_df = pd.DataFrame(metrics)
    pred_df.to_csv(OUT / "fig4_split161_final_grid_predictions.csv", index=False)
    metric_df.to_csv(OUT / "fig4_split161_final_grid_metrics.csv", index=False)
    print(metric_df.to_string(index=False))
    print(OUT / "fig4_split161_final_grid_predictions.csv")


if __name__ == "__main__":
    main()
