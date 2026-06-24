#!/usr/bin/env python3
"""Rebuild the hybrid allocation ratio table from checkpoint NPZ files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path("/home/huangjiesheng/flux_sampling")
DATA_DIR = BASE / "data/synechocystis_crispri_full"
PREFIX = "syn_hybrid_m1p5_alloc"
LABEL_CSV = BASE / "Synechocystis sp/yao2020_crispri/hybrid_threshold_m1p5_fluxstack_labels.csv"
CLASS_ORDER = ["LIE", "LLE", "HLE", "LINE"]


def main() -> None:
    labels = pd.read_csv(LABEL_CSV)
    label_by_gene = labels.set_index("gene_id")["threshold_class_short"].to_dict()

    meta = np.load(DATA_DIR / f"{PREFIX}_metadata.npz", allow_pickle=True)
    lights = [int(x) if float(x).is_integer() else float(x) for x in meta["light_levels"]]

    rows = []
    missing = []
    for gene_id, short in sorted(label_by_gene.items()):
        if short not in CLASS_ORDER:
            continue
        npz_path = DATA_DIR / f"{PREFIX}_{short}_checkpoint" / f"{gene_id}.npz"
        if not npz_path.exists():
            missing.append({"gene_id": gene_id, "class": short})
            continue
        data = np.load(npz_path, allow_pickle=True)
        ratios = np.asarray(data["ratios"], dtype=float)
        row = {
            "gene_id": gene_id,
            "class": short,
            "class_id": CLASS_ORDER.index(short),
            "median_ratio": float(np.median(ratios)),
        }
        for light, ratio in zip(lights, ratios):
            row[f"r_ph{light}"] = float(ratio)
        rows.append(row)

    out = pd.DataFrame(rows).sort_values(["class_id", "gene_id"])
    out_path = DATA_DIR / f"{PREFIX}_ratios.csv"
    out.to_csv(out_path, index=False)

    missing_path = DATA_DIR / f"{PREFIX}_missing_checkpoints.csv"
    pd.DataFrame(missing).to_csv(missing_path, index=False)

    print(f"[save] {out_path}  n={len(out)}")
    print(f"[save] {missing_path}  missing={len(missing)}")
    if not out.empty:
        print(out["class"].value_counts().reindex(CLASS_ORDER).fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
