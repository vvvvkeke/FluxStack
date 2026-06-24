from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


CLASS_ORDER = [
    "Constitutively essential",
    "High-light essential",
    "Low-light essential",
    "Condition-neutral",
]
SHORT = {0: "LIE", 1: "HLE", 2: "LLE", 3: "LINE"}
SHORT_LIST = [SHORT[i] for i in range(4)]


def load_labels(label_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(label_csv)
    cls_map = {name: i for i, name in enumerate(CLASS_ORDER)}
    df = df[df["dynamic_category"].isin(cls_map)].copy()
    df["y"] = df["dynamic_category"].map(cls_map).astype(int)
    df["class"] = df["y"].map(SHORT)
    return df[["gene_id", "dynamic_category", "y", "class"]].copy()


def load_flux_per_gene(data_dir: Path, prefix: str) -> dict[str, np.ndarray]:
    per_gene: dict[str, np.ndarray] = {}
    for suffix in ("essential", "nonessential"):
        path = data_dir / f"{prefix}_{suffix}.npz"
        arr = np.load(path, allow_pickle=True)
        z = arr["z"].astype(str)
        x = arr["x"].astype(np.float32)
        for gene in np.unique(z):
            per_gene[str(gene)] = x[z == gene]
    return per_gene


def build_flux_features(per_gene: dict[str, np.ndarray], genes: list[str]) -> np.ndarray:
    rows = []
    for gene in genes:
        x = per_gene[gene]
        rows.append(
            np.concatenate(
                [
                    np.abs(x).mean(axis=0),
                    x.std(axis=0),
                    np.percentile(x, 25, axis=0),
                    np.percentile(x, 75, axis=0),
                ]
            )
        )
    return np.asarray(rows, dtype=np.float32)


def cv_splits(y: np.ndarray, requested: int, seed: int) -> StratifiedKFold:
    _, counts = np.unique(y, return_counts=True)
    n_splits = int(min(requested, counts.min()))
    if n_splits < 2:
        raise ValueError(f"not enough samples per class for CV: counts={counts.tolist()}")
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def metric_row(scope: str, method: str, y_true: np.ndarray, y_pred: np.ndarray, n_folds: int | None) -> dict:
    per_f1 = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    row = {
        "scope": scope,
        "method": method,
        "n_genes": int(len(y_true)),
        "n_folds": n_folds if n_folds is not None else "NA",
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_LIE": per_f1[0],
        "f1_HLE": per_f1[1],
        "f1_LLE": per_f1[2],
        "f1_LINE": per_f1[3],
    }
    return row


def save_predictions(out_dir: Path, scope: str, method: str, genes: list[str], y: np.ndarray, pred: np.ndarray) -> None:
    safe_method = method.lower().replace(" ", "_").replace("/", "_")
    df = pd.DataFrame(
        {
            "gene_id": genes,
            "true_label": y,
            "true_class": [SHORT[int(v)] for v in y],
            "prediction": pred,
            "pred_class": [SHORT[int(v)] for v in pred],
            "correct": y == pred,
            "scope": scope,
            "method": method,
        }
    )
    df.to_csv(out_dir / f"{scope}_{safe_method}_predictions.csv", index=False)


def add_ml_baselines(
    out_dir: Path,
    scope: str,
    labels: pd.DataFrame,
    X: np.ndarray,
    requested_folds: int,
    seed: int,
    prefix: str,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    genes = labels["gene_id"].tolist()
    y = labels["y"].to_numpy(dtype=int)
    skf = cv_splits(y, requested_folds, seed)
    models = {
        f"{prefix} Dummy-majority": DummyClassifier(strategy="most_frequent"),
        f"{prefix} Dummy-stratified": DummyClassifier(strategy="stratified", random_state=seed),
        f"{prefix} LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0, random_state=seed),
        ),
        f"{prefix} RandomForest": RandomForestClassifier(
            n_estimators=800,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
        f"{prefix} ExtraTrees": ExtraTreesClassifier(
            n_estimators=800,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
    }

    rows: list[dict] = []
    preds: dict[str, np.ndarray] = {}
    for method, model in models.items():
        pred = cross_val_predict(model, X, y, cv=skf, n_jobs=None)
        rows.append(metric_row(scope, method, y, pred, skf.n_splits))
        preds[method] = pred
        save_predictions(out_dir, scope, method, genes, y, pred)
        print(f"[{scope}] {method}: acc={rows[-1]['accuracy']:.4f} macroF1={rows[-1]['macro_f1']:.4f}")
    return rows, preds


def add_binary_fba_baseline(
    out_dir: Path,
    scope: str,
    labels: pd.DataFrame,
    fba_csv: Path,
    method: str,
    pred_col: str,
) -> tuple[dict, np.ndarray]:
    fba = pd.read_csv(fba_csv)
    if pred_col not in fba.columns and "fba_binary_prediction" in fba.columns:
        pred_col = "fba_binary_prediction"
    merged = labels.merge(fba[["gene_id", pred_col]], on="gene_id", how="inner")
    if len(merged) != len(labels):
        missing = len(labels) - len(merged)
        print(f"[warn] {method}: dropped {missing} genes without FBA prediction")
    y = merged["y"].to_numpy(dtype=int)
    binary_pred = merged[pred_col].to_numpy(dtype=int)
    pred = np.where(binary_pred == 0, 0, 3).astype(int)
    row = metric_row(scope, method, y, pred, None)
    save_predictions(out_dir, scope, method, merged["gene_id"].tolist(), y, pred)
    print(f"[{scope}] {method}: acc={row['accuracy']:.4f} macroF1={row['macro_f1']:.4f}")
    return row, pred


def plot_metric_bars(metrics: pd.DataFrame, out_dir: Path) -> None:
    for scope, sdf in metrics.groupby("scope", sort=False):
        sdf = sdf.sort_values("accuracy", ascending=False)
        fig, ax = plt.subplots(figsize=(11, max(4, 0.42 * len(sdf))))
        y_pos = np.arange(len(sdf))
        ax.barh(y_pos - 0.18, sdf["accuracy"], height=0.36, label="Accuracy", color="#4477AA")
        ax.barh(y_pos + 0.18, sdf["macro_f1"], height=0.36, label="Macro F1", color="#CC6677")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sdf["method"])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("score")
        ax.set_title(f"4-class baseline performance ({scope})")
        ax.legend(loc="lower right")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / f"{scope}_baseline_metric_bars.png", dpi=220)
        fig.savefig(out_dir / f"{scope}_baseline_metric_bars.pdf")
        plt.close(fig)


def plot_confusions(
    labels_by_scope: dict[str, pd.DataFrame],
    predictions: dict[tuple[str, str], np.ndarray],
    out_dir: Path,
) -> None:
    for (scope, method), pred in predictions.items():
        y = labels_by_scope[scope]["y"].to_numpy(dtype=int)
        cm = confusion_matrix(y, pred, labels=[0, 1, 2, 3])
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(4), SHORT_LIST)
        ax.set_yticks(range(4), SHORT_LIST)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{method}\n{scope}")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        safe_method = method.lower().replace(" ", "_").replace("/", "_")
        fig.savefig(out_dir / f"{scope}_{safe_method}_confusion.png", dpi=220)
        fig.savefig(out_dir / f"{scope}_{safe_method}_confusion.pdf")
        plt.close(fig)


def write_report(
    out_dir: Path,
    metrics: pd.DataFrame,
    labels_by_scope: dict[str, pd.DataFrame],
    predictions: dict[tuple[str, str], np.ndarray],
    fluxstack_accuracy: float | None,
) -> None:
    def markdown_table(df: pd.DataFrame, cols: list[str]) -> str:
        view = df[cols].copy()
        for col in view.columns:
            if pd.api.types.is_float_dtype(view[col]):
                view[col] = view[col].map(lambda v: f"{v:.4f}")
            else:
                view[col] = view[col].astype(str)
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        body = ["| " + " | ".join(row) + " |" for row in view.to_numpy(dtype=str)]
        return "\n".join([header, sep, *body])

    lines = [
        "# 4-class baseline results",
        "",
        "Class mapping: LIE=Constitutively essential, HLE=High-light essential, "
        "LLE=Low-light essential, LINE=Condition-neutral.",
        "",
    ]
    if fluxstack_accuracy is not None:
        lines.append(f"FluxStack reference accuracy provided by user: {fluxstack_accuracy:.3f}.")
        lines.append("")

    for scope, sdf in metrics.groupby("scope", sort=False):
        counts = labels_by_scope[scope]["class"].value_counts().reindex(SHORT_LIST, fill_value=0)
        lines.append(f"## {scope}")
        lines.append("")
        lines.append("Class counts: " + ", ".join(f"{k}={int(v)}" for k, v in counts.items()))
        lines.append("")
        cols = ["method", "n_genes", "n_folds", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"]
        lines.append(markdown_table(sdf.sort_values("accuracy", ascending=False), cols))
        lines.append("")

    best_key = max(
        predictions,
        key=lambda k: metrics[(metrics["scope"] == k[0]) & (metrics["method"] == k[1])]["accuracy"].iloc[0],
    )
    y = labels_by_scope[best_key[0]]["y"].to_numpy(dtype=int)
    pred = predictions[best_key]
    lines.append("## Best pooled classification report")
    lines.append("")
    lines.append(f"Best by accuracy: {best_key[0]} / {best_key[1]}")
    lines.append("")
    lines.append("```text")
    lines.append(classification_report(y, pred, labels=[0, 1, 2, 3], target_names=SHORT_LIST, zero_division=0))
    lines.append("```")
    lines.append("")
    (out_dir / "baseline_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="Synechocystis sp/4class")
    parser.add_argument("--label_csv", default="Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv")
    parser.add_argument("--ec_flux_dir", default="data/synechocystis_crispri_full")
    parser.add_argument("--ec_flux_prefix", default="syn_323_1x")
    parser.add_argument("--no_ec_flux_dir", default="data/synechocystis_no_ec")
    parser.add_argument("--no_ec_flux_prefix", default="synechocystis_1x")
    parser.add_argument("--fba_csv", default="Synechocystis sp/fba_predictions.csv")
    parser.add_argument("--ecfba_csv", default="Synechocystis sp/ecfba_predictions.csv")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fluxstack_accuracy", type=float, default=0.606)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels(Path(args.label_csv))
    ec_per_gene = load_flux_per_gene(Path(args.ec_flux_dir), args.ec_flux_prefix)
    no_ec_per_gene = load_flux_per_gene(Path(args.no_ec_flux_dir), args.no_ec_flux_prefix)
    fba_genes = set(pd.read_csv(args.fba_csv)["gene_id"].astype(str))

    full_labels = labels[labels["gene_id"].isin(ec_per_gene)].copy().sort_values("gene_id")
    common_genes = set(no_ec_per_gene).intersection(fba_genes).intersection(labels["gene_id"])
    common_labels = labels[labels["gene_id"].isin(common_genes)].copy().sort_values("gene_id")
    full_scope = f"full_{len(full_labels)}_ec_flux"
    common_scope = f"common_{len(common_labels)}_fba_fcl"

    labels_by_scope = {
        full_scope: full_labels.reset_index(drop=True),
        common_scope: common_labels.reset_index(drop=True),
    }
    for scope, ldf in labels_by_scope.items():
        ldf.to_csv(out_dir / f"{scope}_labels.csv", index=False)

    metric_rows: list[dict] = []
    predictions: dict[tuple[str, str], np.ndarray] = {}

    full_genes = full_labels["gene_id"].tolist()
    X_ec_full = build_flux_features(ec_per_gene, full_genes)
    rows, preds = add_ml_baselines(out_dir, full_scope, full_labels, X_ec_full, args.n_folds, args.seed, "EC-FCL")
    metric_rows.extend(rows)
    predictions.update({(full_scope, k): v for k, v in preds.items()})

    common_genes_order = common_labels["gene_id"].tolist()
    X_no_ec_common = build_flux_features(no_ec_per_gene, common_genes_order)
    rows, preds = add_ml_baselines(
        out_dir,
        common_scope,
        common_labels,
        X_no_ec_common,
        args.n_folds,
        args.seed,
        "NoEC-FCL",
    )
    metric_rows.extend(rows)
    predictions.update({(common_scope, k): v for k, v in preds.items()})

    binary_specs = [(Path(args.fba_csv), "FBA binary KO mapped to LIE/LINE", "fba_prediction")]
    ecfba_path = Path(args.ecfba_csv)
    if ecfba_path.exists() and ecfba_path.resolve() != Path(args.fba_csv).resolve():
        binary_specs.append((ecfba_path, "ecFBA binary KO mapped to LIE/LINE", "prediction"))

    for csv_path, method, col in binary_specs:
        row, pred = add_binary_fba_baseline(out_dir, common_scope, common_labels, csv_path, method, col)
        metric_rows.append(row)
        predictions[(common_scope, method)] = pred

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out_dir / "baseline_metrics.csv", index=False)
    with (out_dir / "baseline_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics.to_dict(orient="records"), fh, indent=2)

    plot_metric_bars(metrics, out_dir)
    plot_confusions(labels_by_scope, predictions, out_dir)
    write_report(out_dir, metrics, labels_by_scope, predictions, args.fluxstack_accuracy)
    print(f"[save] wrote baseline outputs to {out_dir}")


if __name__ == "__main__":
    main()
