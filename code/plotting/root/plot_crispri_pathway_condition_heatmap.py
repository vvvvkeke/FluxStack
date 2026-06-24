import json
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import seaborn as sns

warnings.filterwarnings("ignore")

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
LIGHT_XLSX = os.path.join(BASE, "light_paper", "tpc.23.00192Supplemental Data Set 2.xlsx")
MODEL_JSON = os.path.join(BASE, "ecGEM_irr_enz_constraint.json")
SRC_DIR = os.path.join(BASE, "figures", "source_data")
OUT_DIR = os.path.join(BASE, "figures", "biology_analysis")
os.makedirs(SRC_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})

PATHWAY_KEYWORDS = {
    "Photosynthesis": ["photon", "photosyn", "psi", "psii", "phot", "pq9", "plastoquinone", "ferredoxin", "cytochrome", "thylakoid"],
    "Carbon fixation": ["rubisco", "pruk", "calvin", "ribulose", "carboxy", "glyceraldehyde", "sedoheptulose", "fbp", "tkt", "tala", "rpi", "rpe", "gapdh", "gapd", "pgk"],
    "Energy": ["atp", "nadh", "nadph", "ndh", "oxphos", "electron", "proton", "ppck", "pyk", "pfk", "eno", "pgm", "tpi", "succin", "fumar", "citrate", "malate", "isocitrate"],
    "Amino acid": ["amino", "glutam", "aspart", "alanin", "serin", "glycin", "threon", "lysin", "arginin", "prolin", "histid", "valin", "leucin", "isoleuc", "phenyl", "tyros", "tryptoph", "cystein", "methion", "dape", "homoserin"],
    "Lipid": ["lipid", "fatty", "acyl", "malonyl", "acoa", "mgdg", "dgdg", "phospholipid", "glycerol", "acoata", "oar", "kar", "diacylglycerol"],
    "Transport": ["transport", "abc", "symport", "antiport", "diffusion", "exchange", "tex", "tpp", "ex_", "sk_"],
    "Nucleotide": ["nucleotide", "nucleoside", "purin", "pyrimidin", "ndpk", "gmps", "adeny", "guany", "dna", "rna", "dtmp", "dump"],
    "Other": [],
}

PATHWAY_ORDER = [
    "Photosynthesis",
    "Carbon fixation",
    "Energy",
    "Amino acid",
    "Lipid",
    "Transport",
    "Nucleotide",
]

COND_ORDER = [
    "fitness_HC, HL",
    "fitness_HC, IL",
    "fitness_HC, LL",
]

COND_LABELS = {
    "fitness_HC, HL": "HC/HL\n(~300 μmol/m²/s)",
    "fitness_HC, IL": "HC/IL\n(~100 μmol/m²/s)",
    "fitness_HC, LL": "HC/LL\n(~30 μmol/m²/s)",
}


def save_fig(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"))
    plt.close(fig)


def classify_reaction(rxn_id: str, rxn_name: str = "") -> str:
    text = f"{rxn_id} {rxn_name}".lower()
    for pathway, keywords in PATHWAY_KEYWORDS.items():
        if pathway == "Other":
            continue
        if any(kw in text for kw in keywords):
            return pathway
    return "Other"


def load_locus_to_pathway() -> dict:
    with open(MODEL_JSON, "r") as fh:
        model = json.load(fh)

    gene_meta = {}
    for gene in model.get("genes", []):
        ann = gene.get("annotation", {}) or {}
        old_locus = str(ann.get("refseq_old_locus_tag") or "").strip().lower()
        gene_id = str(ann.get("refseq_locus_tag") or gene.get("id") or "").strip()
        if old_locus:
            gene_meta[gene_id] = old_locus

    rxn_by_gene = {}
    for rxn in model.get("reactions", []):
        gene_rule = rxn.get("gene_reaction_rule", "") or ""
        genes = [g.strip() for g in gene_rule.replace("(", " ").replace(")", " ").replace("and", " ").replace("or", " ").split() if g.strip()]
        for gid in genes:
            rxn_by_gene.setdefault(gid, []).append((str(rxn.get("id") or ""), str(rxn.get("name") or "")))

    locus_to_pathway = {}
    for gid, old_locus in gene_meta.items():
        rxns = rxn_by_gene.get(gid, [])
        text = " ".join(f"{rid} {rname}" for rid, rname in rxns)
        locus_to_pathway[old_locus] = classify_reaction(gid, text)
    return locus_to_pathway


def main():
    df = pd.read_excel(LIGHT_XLSX, sheet_name="All significant genes", header=3)
    df.columns = [str(c).strip() for c in df.columns]
    df["locus"] = df["locus"].astype(str).str.strip().str.lower()

    locus_to_pathway = load_locus_to_pathway()
    df["pathway"] = df["locus"].map(locus_to_pathway).fillna("Other")

    long = df[["gene_name", "locus", "pathway", *COND_ORDER]].melt(
        id_vars=["gene_name", "locus", "pathway"],
        value_vars=COND_ORDER,
        var_name="condition",
        value_name="fitness",
    )
    long = long[long["pathway"] != "Other"].copy()
    long["condition_label"] = long["condition"].map(COND_LABELS)
    long.to_csv(os.path.join(SRC_DIR, "bio11_crispri_pathway_condition_long.csv"), index=False)

    summary = (
        long.groupby(["pathway", "condition_label"], as_index=False)
        .agg(
            mean_fitness=("fitness", "mean"),
            median_fitness=("fitness", "median"),
            n_genes=("locus", "nunique"),
            mean_abs_fitness=("fitness", lambda s: float(pd.Series(s).abs().mean())),
            frac_abs_gt1=("fitness", lambda s: float((pd.Series(s).abs() > 1.0).mean())),
        )
    )
    summary["pathway"] = pd.Categorical(summary["pathway"], categories=PATHWAY_ORDER, ordered=True)
    summary["condition_label"] = pd.Categorical(
        summary["condition_label"],
        categories=[COND_LABELS[c] for c in COND_ORDER],
        ordered=True,
    )
    summary = summary.sort_values(["pathway", "condition_label"])
    summary.to_csv(os.path.join(SRC_DIR, "bio11_crispri_pathway_condition_summary.csv"), index=False)

    matrix = summary.pivot(index="pathway", columns="condition_label", values="mean_fitness").reindex(PATHWAY_ORDER)
    matrix.to_csv(os.path.join(SRC_DIR, "bio11_crispri_pathway_condition_matrix.csv"))

    dot = summary.copy()
    dot["x"] = dot["condition_label"].cat.codes
    dot["y"] = dot["pathway"].cat.codes

    min_size, max_size = 140, 1100
    size_min = max(dot["n_genes"].min(), 1)
    size_max = max(dot["n_genes"].max(), size_min)
    if size_max == size_min:
        dot["bubble_size"] = (min_size + max_size) / 2
    else:
        dot["bubble_size"] = min_size + (dot["n_genes"] - size_min) * (max_size - min_size) / (size_max - size_min)

    vmax = max(abs(dot["mean_fitness"].min()), abs(dot["mean_fitness"].max()), 1.5)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    sc = ax.scatter(
        dot["x"],
        dot["y"],
        c=dot["mean_fitness"],
        s=dot["bubble_size"],
        cmap="RdBu_r",
        norm=norm,
        alpha=0.92,
        edgecolors="white",
        linewidths=0.8,
        zorder=3,
    )

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(list(matrix.columns), rotation=45, ha="right")
    ax.set_yticks(range(len(PATHWAY_ORDER)))
    ax.set_yticklabels(PATHWAY_ORDER)
    ax.set_xlabel("Experimental condition (Miao et al. 2023)")
    ax.set_ylabel("Pathway")
    ax.set_title("Pathway-level CRISPRi fitness shifts across light-related conditions")
    ax.grid(True, linestyle="--", alpha=0.3, color="#BDBDBD", zorder=0)
    for spine in ax.spines.values():
        spine.set_color("#DDDDDD")
        spine.set_linewidth(0.8)
    sns.despine(ax=ax, left=False, bottom=False)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.08)
    cbar.set_label("Fitness")

    size_values = [int(size_min), int((size_min + size_max) / 2), int(size_max)]
    size_values = sorted(set(size_values))
    handles = []
    labels = []
    for val in size_values:
        if size_max == size_min:
            size = (min_size + max_size) / 2
        else:
            size = min_size + (val - size_min) * (max_size - min_size) / (size_max - size_min)
        handles.append(ax.scatter([], [], s=size, facecolor="#BFBFBF", edgecolor="white", linewidth=0.8, alpha=0.92))
        labels.append(f"n_genes = {val}")
    ax.legend(handles, labels, title="Size", loc="upper left", bbox_to_anchor=(1.16, 0.35), frameon=False)

    save_fig(fig, "bio11_crispri_pathway_condition_heatmap")
    print("Saved bio11_crispri_pathway_condition_heatmap")


if __name__ == "__main__":
    main()
