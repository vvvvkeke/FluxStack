from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path("/home/huangjiesheng/flux_sampling")
IN_DIR = BASE / "Synechocystis sp/final/labelblind_la_kofba"
RAW_CSV = IN_DIR / "la_kofba_labelblind_raw.csv"
METADATA_JSON = IN_DIR / "la_kofba_labelblind_metadata.json"
LABELS_CSV = BASE / "Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv"
THRESHOLD_LABELS_CSV = BASE / "Synechocystis sp/figures/source_data/fig4_crispri_threshold_state_heatmap_row_order.csv"
OUT_DIR = BASE / "Synechocystis sp/final/labelblind_la_kofba/v2"


DEFECT_THRESHOLDS = [0.10, 0.25, 0.50, 0.75]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_csv", default=str(RAW_CSV))
    ap.add_argument("--metadata_json", default=str(METADATA_JSON))
    ap.add_argument("--out_dir", default=str(OUT_DIR))
    ap.add_argument("--labels_csv", default=str(LABELS_CSV))
    ap.add_argument("--threshold_labels_csv", default=str(THRESHOLD_LABELS_CSV))
    return ap.parse_args()


def fmt_num(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return str(value).replace(".", "p")


def kd_tag(value: float) -> str:
    return f"kd{int(round(float(value) * 1000)):04d}"


def th_tag(value: float) -> str:
    return f"lt{int(round(float(value) * 100)):02d}"


def safe_stats(arr: np.ndarray, lights: np.ndarray) -> dict[str, float]:
    arr = np.asarray(arr, dtype=float)
    ess = 1.0 - arr
    n = len(arr)
    third = max(1, n // 3)
    low = arr[:third]
    mid = arr[third : n - third] if n > 2 * third else arr
    high = arr[-third:]
    low_ess = ess[:third]
    high_ess = ess[-third:]

    def finite_or_nan(x: np.ndarray) -> np.ndarray:
        return x[np.isfinite(x)]

    clean = finite_or_nan(arr)
    clean_ess = finite_or_nan(ess)
    out: dict[str, float] = {}
    out["ratio_mean"] = float(np.nanmean(arr))
    out["ratio_median"] = float(np.nanmedian(arr))
    out["ratio_min"] = float(np.nanmin(arr))
    out["ratio_max"] = float(np.nanmax(arr))
    out["ratio_p10"] = float(np.nanpercentile(arr, 10))
    out["ratio_p90"] = float(np.nanpercentile(arr, 90))
    out["ratio_spread"] = float(np.nanmax(arr) - np.nanmin(arr))
    out["ess_mean"] = float(np.nanmean(ess))
    out["ess_median"] = float(np.nanmedian(ess))
    out["ess_max"] = float(np.nanmax(ess))
    out["ess_auc"] = safe_auc(lights, ess)
    out["ess_slope"] = safe_slope(lights, ess)

    if len(clean) >= 4:
        lo = int(np.floor(0.1 * len(clean)))
        hi = int(np.ceil(0.9 * len(clean)))
        trimmed = np.sort(clean)[lo:hi]
        trimmed_ess = np.sort(clean_ess)[lo:hi]
        out["ratio_trimmed_mean"] = float(np.nanmean(trimmed))
        out["ess_trimmed_mean"] = float(np.nanmean(trimmed_ess))
    else:
        out["ratio_trimmed_mean"] = out["ratio_mean"]
        out["ess_trimmed_mean"] = out["ess_mean"]

    out["low_ratio_mean"] = float(np.nanmean(low))
    out["low_ratio_median"] = float(np.nanmedian(low))
    out["mid_ratio_mean"] = float(np.nanmean(mid))
    out["high_ratio_mean"] = float(np.nanmean(high))
    out["high_ratio_median"] = float(np.nanmedian(high))
    out["low_ess_mean"] = float(np.nanmean(low_ess))
    out["low_ess_median"] = float(np.nanmedian(low_ess))
    out["high_ess_mean"] = float(np.nanmean(high_ess))
    out["high_ess_median"] = float(np.nanmedian(high_ess))
    out["hl_minus_ll_ratio"] = float(np.nanmean(high) - np.nanmean(low))
    out["hl_minus_ll_ess"] = float(np.nanmean(high_ess) - np.nanmean(low_ess))
    out["abs_hl_ll_ess"] = abs(out["hl_minus_ll_ess"])
    out["finite_frac"] = float(np.isfinite(arr).mean())

    for th in DEFECT_THRESHOLDS:
        key = th_tag(th)
        out[f"ratio_{key}_frac"] = float(np.nanmean(arr < th))
        out[f"low_ratio_{key}_frac"] = float(np.nanmean(low < th))
        out[f"high_ratio_{key}_frac"] = float(np.nanmean(high < th))
    return out


def safe_slope(xs: np.ndarray, ys: np.ndarray) -> float:
    mask = np.isfinite(xs) & np.isfinite(ys)
    if mask.sum() < 2:
        return np.nan
    x = xs[mask].astype(float)
    y = ys[mask].astype(float)
    x = (x - x.mean()) / (x.std() + 1e-12)
    return float(np.polyfit(x, y, 1)[0])


def safe_auc(xs: np.ndarray, ys: np.ndarray) -> float:
    mask = np.isfinite(xs) & np.isfinite(ys)
    if mask.sum() < 2:
        return np.nan
    x = xs[mask].astype(float)
    y = ys[mask].astype(float)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) * 0.5))


def classify_curve(arr: np.ndarray) -> str:
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    third = max(1, n // 3)
    low = arr[:third]
    high = arr[-third:]
    spread = float(np.nanmax(arr) - np.nanmin(arr))
    low_mean = float(np.nanmean(low))
    high_mean = float(np.nanmean(high))
    if spread > 0.20:
        if high_mean < low_mean - 0.10:
            return "High-light essential"
        if low_mean < high_mean - 0.10:
            return "Low-light essential"
        return "Constitutively essential" if float(np.nanmean(arr)) < 0.5 else "Condition-neutral"
    if np.all(arr < 0.10):
        return "Constitutively essential"
    if np.all(arr >= 0.90):
        return "Condition-neutral"
    return "Constitutively essential" if float(np.nanmean(arr)) < 0.5 else "Condition-neutral"


def merge_labels(features: pd.DataFrame, labels_csv: Path, threshold_labels_csv: Path) -> pd.DataFrame:
    out = features.copy()
    if labels_csv.exists():
        labels = pd.read_csv(labels_csv)
        keep = [
            c for c in [
                "gene_id",
                "dynamic_category",
                "mean_fitness",
                "hl_ll_diff",
                "fitness_std",
            ] if c in labels.columns
        ]
        out = out.merge(labels[keep].drop_duplicates("gene_id"), on="gene_id", how="left")
    if threshold_labels_csv.exists():
        labels = pd.read_csv(threshold_labels_csv)
        keep = [
            c for c in [
                "gene_id",
                "threshold_class_short",
                "threshold_pattern_raw",
                "LL_state",
                "HL_state",
                "is_borderline_ambiguous",
            ] if c in labels.columns
        ]
        out = out.merge(labels[keep].drop_duplicates("gene_id"), on="gene_id", how="left")
    return out


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.copy()
    raw["gene_id"] = raw["gene_id"].astype(str)
    raw["ratio_raw"] = raw["ratio"].astype(float)
    raw["ratio"] = raw["ratio_raw"].clip(lower=0.0, upper=1.0)
    lights = sorted(raw["photon"].dropna().astype(float).unique())
    kd_fracs = sorted(raw["kd_frac"].dropna().astype(float).unique())
    light_arr = np.asarray(lights, dtype=float)

    rows = []
    for gid, sub in raw.groupby("gene_id", sort=True):
        first = sub.iloc[0]
        row: dict[str, object] = {
            "gene_id": gid,
            "gene_label": first.get("gene_label", gid),
            "n_diel_reactions": int(first.get("n_diel_reactions", 0)),
            "modellable_in_diel": int(first.get("n_diel_reactions", 0) > 0),
            "ratio_was_clipped_frac": float((sub["ratio_raw"] != sub["ratio"]).mean()),
            "status_optimal_frac": float((sub["status"].astype(str) == "optimal").mean()),
        }
        kd_curves: dict[float, np.ndarray] = {}

        for kd in kd_fracs:
            tag = kd_tag(kd)
            kd_sub = sub[sub["kd_frac"] == kd].set_index("photon")["ratio"]
            arr = np.asarray([float(kd_sub.get(ph, np.nan)) for ph in lights], dtype=float)
            kd_curves[kd] = arr
            for ph, val in zip(lights, arr):
                row[f"ratio_{tag}_ph{fmt_num(ph)}"] = float(val)
                row[f"ess_{tag}_ph{fmt_num(ph)}"] = float(1.0 - val)
            for name, value in safe_stats(arr, light_arr).items():
                row[f"{tag}_{name}"] = value

        by_spread_kd, by_spread_arr = max(
            kd_curves.items(),
            key=lambda item: float(np.nanmax(item[1]) - np.nanmin(item[1])),
        )
        by_defect_kd, by_defect_arr = max(
            kd_curves.items(),
            key=lambda item: float(np.nanmean(1.0 - item[1])),
        )
        by_severe_kd, by_severe_arr = max(
            kd_curves.items(),
            key=lambda item: float(np.nanmean(item[1] < 0.50)),
        )

        for prefix, kd, arr in [
            ("best_spread", by_spread_kd, by_spread_arr),
            ("best_defect", by_defect_kd, by_defect_arr),
            ("best_defect50", by_severe_kd, by_severe_arr),
        ]:
            row[f"{prefix}_kd_frac"] = float(kd)
            row[f"{prefix}_predicted_category"] = classify_curve(arr)
            for name, value in safe_stats(arr, light_arr).items():
                row[f"{prefix}_{name}"] = value

        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.raw_csv)
    features = build_features(raw)
    labeled = merge_labels(features, Path(args.labels_csv), Path(args.threshold_labels_csv))

    features_csv = out_dir / "la_kofba_labelblind_v2_features.csv"
    labeled_csv = out_dir / "la_kofba_labelblind_v2_features_labeled.csv"
    metadata_csv = out_dir / "la_kofba_labelblind_v2_metadata.json"
    features.to_csv(features_csv, index=False)
    labeled.to_csv(labeled_csv, index=False)

    parent_meta = json.loads(Path(args.metadata_json).read_text()) if Path(args.metadata_json).exists() else {}
    notes = {
        "source_raw_csv": str(Path(args.raw_csv)),
        "parent_metadata": parent_meta,
        "feature_version": "labelblind_la_v2",
        "label_blind_gene_selection": True,
        "labels_merged_after_feature_build_only": True,
        "ratio_preprocessing": "ratio clipped to [0, 1]; both raw clipping fraction and clipped ratio-derived features are retained",
        "defect_thresholds": DEFECT_THRESHOLDS,
        "summaries": [
            "all kd fractions retained",
            "per-light ratio and essentiality=1-ratio",
            "low/mid/high window means and medians",
            "multi-threshold defect fractions",
            "slope and AUC over light",
            "best-by-spread, best-by-mean-defect, and best-by-ratio<0.50 summaries",
        ],
        "n_genes": int(len(features)),
        "n_features_total": int(features.shape[1]),
    }
    metadata_csv.write_text(json.dumps(notes, indent=2))

    print(f"[save] {features_csv} ({features.shape[0]} genes x {features.shape[1]} cols)")
    print(f"[save] {labeled_csv} ({labeled.shape[0]} genes x {labeled.shape[1]} cols)")
    print(f"[save] {metadata_csv}")


if __name__ == "__main__":
    main()
