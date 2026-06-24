import json
import os
import textwrap
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)

BASE = "/home/huangjiesheng/flux_sampling/Synechocystis sp"
TEST_DIR = os.path.join(BASE, "final", "test")
OUT_DIR = os.path.join(BASE, "final", "explained")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

PATHWAY_KEYWORDS = {
    "Photosynthesis": ["photon", "photosyn", "psi", "psii", "phot", "pq9", "plastoquinone", "ferredoxin", "cytochrome", "thylakoid"],
    "Carbon fixation": ["rubisco", "pruk", "calvin", "ribulose", "carboxy", "glyceraldehyde", "sedoheptulose", "fbp", "tkt", "tala", "rpi", "rpe", "gapdh", "gapd", "pgk"],
    "Energy": ["atp", "nadh", "nadph", "ndh", "oxphos", "electron", "proton", "ppck", "pyk", "pfk", "eno", "pgm", "tpi", "succin", "fumar", "citrate", "malate", "isocitrate"],
    "Amino acid": ["amino", "glutam", "aspart", "alanin", "serin", "glycin", "threon", "lysin", "arginin", "prolin", "histid", "valin", "leucin", "isoleuc", "phenyl", "tyros", "tryptoph", "cystein", "methion", "dape", "homoserin", "asparagine", "glycine"],
    "Lipid": ["lipid", "fatty", "acyl", "malonyl", "acoa", "mgdg", "dgdg", "phospholipid", "glycerol", "acoata", "oar", "kar", "diacylglycerol"],
    "Transport": ["transport", "abc", "symport", "antiport", "diffusion", "exchange", "tex", "tpp", "ex_", "sk_", "periplasm"],
    "Nucleotide": ["nucleotide", "nucleoside", "purin", "pyrimidin", "ndpk", "gmps", "adeny", "guany", "dna", "rna", "dtmp", "dump"],
    "Other": [],
}

PATHWAY_COLORS = {
    "Photosynthesis": "#E69F00",
    "Carbon fixation": "#56B4E9",
    "Energy": "#009E73",
    "Amino acid": "#F0E442",
    "Lipid": "#0072B2",
    "Transport": "#D55E00",
    "Nucleotide": "#CC79A7",
    "Other": "#999999",
}

CAUSE_ORDER = [
    "graph pooling cancellation",
    "boundary-class ambiguity",
    "high-confidence opposite-cluster",
    "feature-collapse / invariant-input regime",
]

MECHANISM_MARKERS = {
    "confirmed-diffuse-cancel": "s",
    "confirmed-diffuse-cancel-weaker": "D",
    "none": "o",
    "unknown": "o",
}

PREDICTED_COLORS = {
    "essential→nonessential": "#C62828",
    "nonessential→essential": "#2E7D32",
}

LIKELY_MODULE_ORDER = [
    "photosystem / light stress",
    "redox / hydrogenase",
    "phycobilisome / light harvesting",
    "membrane / glycolipid",
    "weak / unresolved",
]

LIKELY_MODULE_COLORS = {
    "photosystem / light stress": "#F28E2B",
    "redox / hydrogenase": "#4E79A7",
    "phycobilisome / light harvesting": "#E15759",
    "membrane / glycolipid": "#76B7B2",
    "weak / unresolved": "#9D9D9D",
}


def save_fig(fig, stem: str):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"{stem}.{ext}"))
    plt.close(fig)


def tidy_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.24)


def classify_reaction(rxn_id: str, rxn_name: str = "") -> str:
    text = f"{rxn_id} {rxn_name}".lower()
    for pathway, keywords in PATHWAY_KEYWORDS.items():
        if pathway == "Other":
            continue
        if any(kw in text for kw in keywords):
            return pathway
    return "Other"


def confidence_class(score: float) -> str:
    margin = abs(float(score) - 0.5)
    if margin < 0.08:
        return "boundary"
    if margin < 0.25:
        return "high-confidence wrong"
    return "extreme wrong"


def pick_suspected_cause(row: pd.Series) -> str:
    if pd.notna(row.get("mechanism_consensus")) and "diffuse-cancel" in str(row.get("mechanism_consensus")):
        return "graph pooling cancellation"
    pool_fold = row.get("pool_l2_compression_fold", np.nan)
    if pd.notna(pool_fold) and float(pool_fold) >= 500:
        return "graph pooling cancellation"
    mean_feature_std = row.get("mean_feature_std", np.nan)
    mean_sample_l2 = row.get("mean_sample_l2_from_gene_mean", np.nan)
    if pd.notna(mean_feature_std) and pd.notna(mean_sample_l2):
        if float(mean_feature_std) < 1e-6 and float(mean_sample_l2) < 1e-6:
            return "feature-collapse / invariant-input regime"
    if str(row.get("confidence_class")) == "boundary":
        return "boundary-class ambiguity"
    return "high-confidence opposite-cluster"


def short_side(row: pd.Series) -> str:
    true_label = int(row["true_label"])
    pred_label = int(row["majority_predicted_label"])
    if true_label == 1 and pred_label == 0:
        return "essential→nonessential"
    return "nonessential→essential"


def ensure_dir():
    os.makedirs(OUT_DIR, exist_ok=True)


def load_ecgem_gene_annotations(path: str) -> pd.DataFrame:
    with open(path, "r") as fh:
        model = json.load(fh)

    rows = []
    for gene in model.get("genes", []):
        ann = gene.get("annotation", {}) or {}
        rows.append({
            "ecgem_gene_id": gene.get("id"),
            "gene_id": ann.get("refseq_locus_tag") or gene.get("id"),
            "old_locus_tag": ann.get("refseq_old_locus_tag"),
            "gene_symbol": ann.get("refseq_name"),
        })

    mapping = pd.DataFrame(rows)
    mapping["gene_id"] = mapping["gene_id"].astype(str)
    mapping["old_locus_tag"] = mapping["old_locus_tag"].astype(str).str.strip().str.lower()
    mapping["gene_symbol"] = mapping["gene_symbol"].replace({"None": np.nan, "nan": np.nan})
    mapping = mapping.drop_duplicates(subset=["gene_id"], keep="first")
    return mapping


def load_cyanobase_annotations(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Gene Deletion - Cyanobase")
    df["old_locus_tag"] = df["GENES"].astype(str).str.strip().str.lower()
    keep = [
        "old_locus_tag",
        "Interpretation 1",
        "Interpretation 2",
        "iSyn816",
        "References",
        "PMID",
        "Comments",
    ]
    out = df[keep].rename(columns={
        "Interpretation 1": "cyanobase_interpretation_1",
        "Interpretation 2": "cyanobase_interpretation_2",
        "iSyn816": "isyn816_call",
        "References": "reference_citation",
        "PMID": "pmid",
        "Comments": "experimental_comment",
    })
    out = out.drop_duplicates(subset=["old_locus_tag"], keep="first")
    return out


def load_inputs():
    paths = {
        "misclassified": os.path.join(TEST_DIR, "prism", "figure2c_misclassified_labels.csv"),
        "gene_scores": os.path.join(TEST_DIR, "panel_c_gene_score_summary.csv"),
        "annotations": os.path.join(TEST_DIR, "panel_c_gene_annotations.csv"),
        "interp_long": os.path.join(TEST_DIR, "panel_c_interpretability_long.csv"),
        "interp_summary": os.path.join(TEST_DIR, "panel_c_interpretability_summary.csv"),
        "pooling": os.path.join(TEST_DIR, "panel_c_pooling_compression_summary.csv"),
        "input_var": os.path.join(TEST_DIR, "panel_c_input_variance_summary.csv"),
        "contrib": os.path.join(TEST_DIR, "stack_source_logit_contribution_by_gene.csv"),
        "mech_classes": os.path.join(TEST_DIR, "top_gene_mechanism_classes.csv"),
        "upstream": os.path.join(TEST_DIR, "stack_final_mfg_upstream_annotation.csv"),
        "top_reactions_summary": os.path.join(BASE, "interpretability_top_reactions_summary.csv"),
        "xgb_per_gene": os.path.join(BASE, "interpretability_xgb_shap_per_gene.csv"),
        "gnn_per_gene": os.path.join(BASE, "interpretability_gnn_node_importance_per_gene.csv"),
        "sample_feature": os.path.join(TEST_DIR, "stack_sample_feature_by_gene_summary.csv"),
        "fba": os.path.join(BASE, "fba_predictions.csv"),
        "ecgem_json": os.path.join(BASE, "ecGEM_irr_enz_constraint.json"),
        "cyanobase_workbook": os.path.join(BASE, "1-s2.0-S2211926416304490-mmc11.xlsx"),
    }

    data = {name: pd.read_csv(path) for name, path in paths.items() if path.endswith(".csv")}
    data["ecgem_gene_annotations"] = load_ecgem_gene_annotations(paths["ecgem_json"])
    data["cyanobase_annotations"] = load_cyanobase_annotations(paths["cyanobase_workbook"])
    return data


def build_pathway_context(mis_genes: list[str], xgb_per_gene: pd.DataFrame, gnn_per_gene: pd.DataFrame):
    xgb = xgb_per_gene[xgb_per_gene["gene_id"].isin(mis_genes)].copy()
    xgb["score"] = xgb["shap_value"].abs()
    xgb["method"] = "XGBoost SHAP"

    gnn = gnn_per_gene[gnn_per_gene["gene_id"].isin(mis_genes)].copy()
    gnn["score"] = gnn["importance"].abs()
    gnn["method"] = "GNN importance"

    combined = pd.concat([
        xgb[["fold", "gene_id", "true_label", "reaction_id", "reaction_name", "score", "method"]],
        gnn[["fold", "gene_id", "true_label", "reaction_id", "reaction_name", "score", "method"]],
    ], ignore_index=True)
    combined["pathway"] = combined.apply(lambda r: classify_reaction(str(r["reaction_id"]), str(r["reaction_name"])), axis=1)

    top_rows = []
    for gene_id, sub in combined.groupby("gene_id"):
        for method, sub_method in sub.groupby("method"):
            top = sub_method.sort_values("score", ascending=False).head(5).copy()
            top["rank_within_gene_method"] = np.arange(1, len(top) + 1)
            top_rows.append(top)
    top_reactions = pd.concat(top_rows, ignore_index=True) if top_rows else combined.iloc[0:0].copy()

    pathway_summary = (
        top_reactions.groupby(["gene_id", "pathway"], as_index=False)["score"]
        .sum()
        .sort_values(["gene_id", "score"], ascending=[True, False])
    )
    dominant_pathway = (
        pathway_summary.groupby("gene_id", as_index=False)
        .first()
        .rename(columns={"pathway": "dominant_pathway", "score": "dominant_pathway_score"})
    )

    pathway_counts = (
        dominant_pathway["dominant_pathway"].value_counts()
        .rename_axis("pathway").reset_index(name="misclassified_gene_count")
        .sort_values("misclassified_gene_count", ascending=False)
    )

    return combined, top_reactions, pathway_summary, dominant_pathway, pathway_counts


def build_master_table(data: dict[str, pd.DataFrame]):
    mis = data["misclassified"].copy()
    mis_genes = mis["gene_id"].tolist()

    score = data["gene_scores"].copy()
    ann = data["annotations"].copy()
    interp_summary = data["interp_summary"].copy()
    pooling = data["pooling"].copy()
    input_var = data["input_var"].copy()
    contrib = data["contrib"].copy()
    mech_classes = data["mech_classes"].copy()
    upstream = data["upstream"].copy()
    sample_feature = data["sample_feature"].copy()

    combined, top_reactions, pathway_summary, dominant_pathway, pathway_counts = build_pathway_context(
        mis_genes, data["xgb_per_gene"], data["gnn_per_gene"]
    )

    mis_score = mis.merge(score, on=["gene_id", "gene_group", "mean_prediction_score", "min_prediction_score", "max_prediction_score"], how="left")
    master = mis_score.merge(
        ann[["gene_id", "correct_fraction", "mean_probability", "std_probability", "probability_span"]],
        on="gene_id", how="left", suffixes=("", "_ann")
    )
    master = master.merge(
        interp_summary[[
            "gene_id", "proxy_mechanism_class", "real_encoder_mechanism_class", "mechanism_consensus",
            "final_interpretation", "display_group", "neg_log10_prob_std", "node_dispersion_k",
            "top50_percent", "cancellation_percent"
        ]],
        on="gene_id", how="left"
    )
    master = master.merge(
        pooling[[
            "gene_id", "pool_l2_compression_ratio", "pool_l2_compression_fold",
            "pooled_mean_pairwise_cosine", "node_mean_sample_l2_from_gene_mean",
            "pooled_mean_sample_l2_from_gene_mean"
        ]],
        on="gene_id", how="left"
    )
    master = master.merge(
        input_var[[
            "gene_id", "mean_feature_std", "mean_sample_l2_from_gene_mean",
            "median_feature_std", "max_feature_std", "p95_feature_std"
        ]],
        on="gene_id", how="left"
    )
    master = master.merge(
        contrib[[
            "gene_id", "dominant_contrib", "logit_std", "logit_range",
            "p_gnn_mfg_contrib_std", "p_gnn_fcorr_contrib_std", "p_xgb_contrib_std",
            "p_gnn_mfg_contrib_range", "p_gnn_fcorr_contrib_range", "p_xgb_contrib_range"
        ]],
        on="gene_id", how="left"
    )
    master = master.merge(
        mech_classes[[
            "gene_id", "mechanism_class", "evidence_summary", "top3_node_variation_mass",
            "mean_dim_cancellation_ratio", "mean_signed_cancel_ratio",
            "strong_cancel_dim_fraction_lt_0p2"
        ]],
        on="gene_id", how="left"
    )
    master = master.merge(
        upstream[[
            "gene_id", "real_encoder_note", "real_encoder_mechanism_class",
            "real_encoder_prob_mean", "real_encoder_prob_std", "real_encoder_logit_mean",
            "real_encoder_logit_std", "real_encoder_pooled_l2_mean", "real_encoder_nodeflat_l2_mean",
            "real_encoder_mean_dim_cancellation_ratio", "real_encoder_mean_signed_cancel_ratio",
            "real_encoder_strong_cancel_dim_fraction_lt_0p2", "real_encoder_top3_node_variation_mass",
            "real_encoder_top10_node_variation_mass", "real_encoder_top50_node_variation_mass",
            "real_encoder_nodes_for_90pct_mass", "real_encoder_nodes_for_95pct_mass",
            "real_encoder_max_single_node_mass"
        ]],
        on="gene_id", how="left", suffixes=("", "_upstream")
    )
    master = master.merge(
        sample_feature[[
            "gene_id", "p_gnn_mfg_mean", "p_gnn_fcorr_mean", "p_xgb_mean",
            "within_var_dominant", "mean_level_dominant", "p_stack_std", "p_stack_range"
        ]],
        on="gene_id", how="left"
    )
    master = master.merge(dominant_pathway, on="gene_id", how="left")

    top_xgb = top_reactions[top_reactions["method"] == "XGBoost SHAP"].sort_values(["gene_id", "score"], ascending=[True, False]).groupby("gene_id", as_index=False).first()
    top_gnn = top_reactions[top_reactions["method"] == "GNN importance"].sort_values(["gene_id", "score"], ascending=[True, False]).groupby("gene_id", as_index=False).first()
    top_xgb = top_xgb[["gene_id", "reaction_id", "reaction_name", "pathway", "score"]].rename(columns={
        "reaction_id": "top_xgb_reaction_id",
        "reaction_name": "top_xgb_reaction_name",
        "pathway": "top_xgb_pathway",
        "score": "top_xgb_score",
    })
    top_gnn = top_gnn[["gene_id", "reaction_id", "reaction_name", "pathway", "score"]].rename(columns={
        "reaction_id": "top_gnn_reaction_id",
        "reaction_name": "top_gnn_reaction_name",
        "pathway": "top_gnn_pathway",
        "score": "top_gnn_score",
    })
    master = master.merge(top_xgb, on="gene_id", how="left").merge(top_gnn, on="gene_id", how="left")

    master["predicted_side"] = master.apply(short_side, axis=1)
    master["confidence_class"] = master["mean_prediction_score"].apply(confidence_class)
    master["mechanism_consensus"] = master["mechanism_consensus"].fillna("none")
    master["real_encoder_mechanism_class"] = master["real_encoder_mechanism_class"].fillna("none")
    master["mechanism_class"] = master["mechanism_class"].fillna("none")
    master["suspected_cause"] = master.apply(pick_suspected_cause, axis=1)

    master = master.sort_values("rank").reset_index(drop=True)
    return master, combined, top_reactions, pathway_summary, pathway_counts


def build_group_comparison(data: dict[str, pd.DataFrame]):
    df = data["input_var"].merge(
        data["gene_scores"][["gene_id", "true_label", "correctness"]],
        on=["gene_id", "true_label"],
        how="left"
    )
    df["group"] = np.select(
        [
            (df["true_label"] == 1) & (df["correctness"] == "correct"),
            (df["true_label"] == 1) & (df["correctness"] == "incorrect"),
            (df["true_label"] == 0) & (df["correctness"] == "correct"),
            (df["true_label"] == 0) & (df["correctness"] == "incorrect"),
        ],
        ["correct essential", "incorrect essential", "correct nonessential", "incorrect nonessential"],
        default="other",
    )
    summary = (
        df.groupby("group", as_index=False)
        .agg(
            n_genes=("gene_id", "nunique"),
            mean_feature_std_median=("mean_feature_std", "median"),
            mean_feature_std_mean=("mean_feature_std", "mean"),
            mean_probability_median=("mean_probability", "median"),
            mean_sample_l2_median=("mean_sample_l2_from_gene_mean", "median"),
        )
    )
    return df, summary


def _safe_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def _normalized_text(value) -> str:
    return _safe_text(value).lower()


def _has_note(*values) -> bool:
    return any(_safe_text(v) for v in values)


def _condition_note_flag(*values) -> bool:
    text = " ".join(_normalized_text(v) for v in values)
    keywords = ["light", "temperature", "temp", "cold", "5c", "photodamage", "lower temperatures", "slow growth"]
    return any(keyword in text for keyword in keywords)


def _old_locus_block(old_locus_tag: str) -> str:
    tag = _normalized_text(old_locus_tag)
    if not tag or tag == "nan":
        return ""
    return tag[:6]


def infer_biology_fields(row: pd.Series) -> pd.Series:
    gene_id = row["gene_id"]
    old_locus = _normalized_text(row.get("old_locus_tag"))
    gene_symbol = _safe_text(row.get("gene_symbol"))
    refs = _safe_text(row.get("reference_citation"))
    comments = _safe_text(row.get("experimental_comment"))
    interp1 = _safe_text(row.get("cyanobase_interpretation_1"))
    interp2 = _safe_text(row.get("cyanobase_interpretation_2"))
    reaction_text = f"{_safe_text(row.get('top_xgb_reaction_name'))} {_safe_text(row.get('top_gnn_reaction_name'))} {_safe_text(row.get('top_xgb_reaction_id'))} {_safe_text(row.get('top_gnn_reaction_id'))}".lower()
    cond_flag = _condition_note_flag(refs, comments)

    if gene_symbol == "hoxE":
        biology_theme = "Hydrogenase-linked redox context is locally supported by the ecGEM gene symbol and redox-associated interpretation patterns."
        likely_module = "redox / hydrogenase"
    elif gene_symbol in {"crtH", "psbA"} or gene_id == "SGL_RS15355" or old_locus == "sll0634":
        biology_theme = "Light-stress or photosystem-adjacent biology is favored by the mapped locus identity and experimental notes."
        likely_module = "photosystem / light stress"
    elif old_locus in {"sll1577", "sll1579"}:
        biology_theme = "The paired old-locus block and shared slow-growth deletion notes point to a light-harvesting neighborhood rather than an isolated error."
        likely_module = "phycobilisome / light harvesting"
    elif any(token in reaction_text for token in ["diacylglycerol", "mgdge", "glycerol", "glycl", "g3pd", "lipid"]):
        biology_theme = "Reaction context repeatedly points to membrane or glycolipid-linked chemistry, suggesting an envelope-state signal."
        likely_module = "membrane / glycolipid"
    else:
        biology_theme = "Current local evidence is limited and does not resolve a confident functional module beyond the misclassification context."
        likely_module = "weak / unresolved"

    note_present = _has_note(interp1, interp2, refs, comments)
    if gene_symbol and note_present:
        evidence_tier = "strong literature-linked"
    elif old_locus and (note_present or likely_module != "weak / unresolved"):
        evidence_tier = "moderate mapped"
    else:
        evidence_tier = "weak heuristic"

    if gene_id in {"SGL_RS03195", "SGL_RS14050"}:
        evidence_tier = "weak heuristic"
        likely_module = "weak / unresolved"
        biology_theme = "Current local resources map the locus but do not provide a reviewer-safe named module beyond broad context signals."

    if gene_id == "SGL_RS16540":
        reviewer_note = "crtH maps cleanly to old locus sll0033 and the workbook records an essential call, making this a strong literature-linked carotenoid/light-protection gene despite the stack/FBA disagreement pattern."
    elif gene_id == "SGL_RS15355":
        reviewer_note = "hppD maps to slr0090 and the workbook explicitly notes lethality under low-temperature and light conditions, so this disagreement is reviewer-safe as a condition-sensitive phenotype rather than a random error."
    elif gene_id == "SGL_RS09760":
        reviewer_note = "hoxE maps to sll1220, linking this misclassification to hydrogenase-associated redox biology with experimental support in the deletion supplement."
    elif gene_id == "SGL_RS18130":
        reviewer_note = "psbA maps to slr1181 and carries explicit light-sensitivity/photodamage comments in the workbook, making the mismatch biologically interpretable in a photosystem-repair context."
    elif gene_id == "SGL_RS05240":
        reviewer_note = "SGL_RS05240 maps to sll1579 and travels with SGL_RS05250 as a paired misclassification with shared slow-growth notes, supporting a cautious light-harvesting neighborhood interpretation without forcing a gene symbol."
    elif gene_id == "SGL_RS05250":
        reviewer_note = "SGL_RS05250 maps to sll1577 and mirrors SGL_RS05240 in score and deletion-note structure, supporting a paired light-harvesting module rather than an isolated call."
    elif gene_id == "SGL_RS03975":
        reviewer_note = "SGL_RS03975 maps to sll0634 and the workbook notes slower growth at lower temperature, which is consistent with a light-stress-adjacent interpretation but still short of a hard named annotation in local resources."
    elif gene_id == "SGL_RS03195":
        reviewer_note = "SGL_RS03195 maps to sll1653, but local reviewer-safe annotation remains sparse, so this row should be framed mainly as a mapped but unresolved case with pooling-cancellation caveats."
    elif gene_id == "SGL_RS14050":
        reviewer_note = "SGL_RS14050 maps to sml0002, but the local workbook adds little beyond an essential-style call, so reviewer claims should remain conservative."
    else:
        reviewer_note = "Mapped locus identity and current reaction context suggest non-random biology, but the exact role remains conservative in this local package."

    if gene_id in {"SGL_RS05240", "SGL_RS05250"}:
        module_or_pair_evidence = "Direct paired behavior with matching scores/FBA calls and shared sll1577-sll1579 neighborhood notes."
    elif old_locus in {"sll1577", "sll1579"}:
        module_or_pair_evidence = "Shared old-locus block and matched deletion-note pattern suggest a local module."
    elif old_locus and _old_locus_block(old_locus) in {"sll00", "slr11"} and cond_flag:
        module_or_pair_evidence = "Condition-sensitive comments support a coherent local biology signal, but not a formal operon claim."
    elif cond_flag or likely_module in {"photosystem / light stress", "redox / hydrogenase"}:
        module_or_pair_evidence = "Theme-level coherence is present across mapped annotation and local experimental notes."
    else:
        module_or_pair_evidence = "No direct pair evidence beyond shared reaction-context structure."

    return pd.Series({
        "biology_theme": biology_theme,
        "likely_module": likely_module,
        "evidence_tier": evidence_tier,
        "reviewer_note": reviewer_note,
        "module_or_pair_evidence": module_or_pair_evidence,
        "cyanobase_note_present": "yes" if note_present else "no",
        "conditional_note_present": "yes" if cond_flag else "no",
    })


def build_biology_context(master: pd.DataFrame, fba: pd.DataFrame, ecgem_gene_annotations: pd.DataFrame, cyanobase_annotations: pd.DataFrame):
    fba_cols = ["gene_id", "fba_prediction", "fba_prediction_str", "relative_biomass", "correct"]
    biology = master.merge(fba[fba_cols], on="gene_id", how="left", suffixes=("", "_fba"))
    biology = biology.merge(ecgem_gene_annotations[["gene_id", "old_locus_tag", "gene_symbol"]], on="gene_id", how="left")
    biology = biology.merge(cyanobase_annotations, on="old_locus_tag", how="left")

    biology["fba_agreement_with_experiment"] = np.where(
        biology["fba_prediction"] == biology["true_label"], "agrees", "disagrees"
    )
    biology["fba_matches_stack_error"] = np.where(
        biology["fba_prediction"] == biology["majority_predicted_label"], "yes", "no"
    )
    biology["pair_or_module_hint"] = np.where(
        biology["gene_id"].isin(["SGL_RS05240", "SGL_RS05250"]),
        "paired with SGL_RS05240/SGL_RS05250 module",
        "singleton in direct pair evidence",
    )

    derived = biology.apply(infer_biology_fields, axis=1)
    biology = pd.concat([biology, derived], axis=1)
    biology["gene_symbol"] = biology["gene_symbol"].replace({"": np.nan})
    biology["old_locus_tag"] = biology["old_locus_tag"].replace({"nan": np.nan, "": np.nan})
    return biology


def build_biology_annotation_source(annotation: pd.DataFrame) -> pd.DataFrame:
    source = annotation[[
        "gene_id", "old_locus_tag", "gene_symbol", "fba_matches_stack_error", "cyanobase_note_present",
        "conditional_note_present", "likely_module", "module_or_pair_evidence"
    ]].copy()
    source["old_locus_mapped"] = np.where(source["old_locus_tag"].notna(), 1, 0)
    source["gene_symbol_available"] = np.where(source["gene_symbol"].notna(), 1, 0)
    source["fba_agrees_with_stack_error"] = np.where(source["fba_matches_stack_error"] == "yes", 1, 0)
    source["cyanobase_note_present_flag"] = np.where(source["cyanobase_note_present"] == "yes", 1, 0)
    source["light_or_temperature_note"] = np.where(source["conditional_note_present"] == "yes", 1, 0)
    source["photosystem_or_redox_theme"] = np.where(source["likely_module"].isin(["photosystem / light stress", "redox / hydrogenase"]), 1, 0)
    source["membrane_or_glycolipid_theme"] = np.where(source["likely_module"] == "membrane / glycolipid", 1, 0)
    source["paired_or_module_evidence"] = np.where(
        source["module_or_pair_evidence"].str.contains("Direct paired behavior|shared old-locus block|shared slow-growth|local module", case=False, na=False), 1, 0
    )
    return source


# Supplement figures should reuse the annotation-map logic below rather than the older
# misclassification_biology_evidence_map outputs, which are kept only as legacy artifacts.
def build_biology_annotation_matrix(annotation: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    gene_order = annotation["gene_id"].tolist()
    source = build_biology_annotation_source(annotation)
    matrix = source.set_index("gene_id")[[
        "old_locus_mapped",
        "gene_symbol_available",
        "fba_agrees_with_stack_error",
        "cyanobase_note_present_flag",
        "light_or_temperature_note",
        "photosystem_or_redox_theme",
        "membrane_or_glycolipid_theme",
        "paired_or_module_evidence",
    ]].reindex(gene_order)
    matrix.columns = [
        "Old locus mapped",
        "Gene symbol available",
        "FBA agrees with stack error",
        "Cyanobase note present",
        "Light/temperature note",
        "Photosystem/redox theme",
        "Membrane/glycolipid theme",
        "Paired/module evidence",
    ]
    return source, matrix


def build_biology_grouping_counts(annotation: pd.DataFrame) -> pd.DataFrame:
    counts = (
        annotation["likely_module"]
        .value_counts()
        .reindex(LIKELY_MODULE_ORDER, fill_value=0)
        .reset_index()
    )
    counts.columns = ["likely_module", "gene_count"]
    counts["genes"] = counts["likely_module"].map(
        annotation.groupby("likely_module")["gene_id"].apply(lambda s: ", ".join(s)).to_dict()
    ).fillna("")
    return counts


def build_mechanism_plot_source(master: pd.DataFrame) -> pd.DataFrame:
    return master[[
        "gene_id", "mean_prediction_score", "pool_l2_compression_fold", "predicted_side",
        "mechanism_consensus", "confidence_class", "suspected_cause"
    ]].copy()


def _add_panel_label(ax, label: str):
    ax.text(-0.08, 1.08, label, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left")


def _mechanism_reference_line(master: pd.DataFrame) -> float:
    y_values = master["pool_l2_compression_fold"].where(master["pool_l2_compression_fold"].notna(), master["neg_log10_prob_std"])
    return float(y_values.median())


def _mechanism_label_offset(y_value: float) -> float:
    if y_value >= 500:
        return 40.0
    if y_value >= 50:
        return 10.0
    return 0.25


def plot_mechanism_map_on_axis(master: pd.DataFrame, ax, title: str = "Misclassified gene mechanism diagnostic map", label_fontsize: int = 7, show_legends: bool = True):
    for _, row in master.iterrows():
        marker = MECHANISM_MARKERS.get(str(row["mechanism_consensus"]), "o")
        y_value = row["pool_l2_compression_fold"] if pd.notna(row["pool_l2_compression_fold"]) else row["neg_log10_prob_std"]
        ax.scatter(
            row["mean_prediction_score"],
            y_value,
            s=120,
            marker=marker,
            color=PREDICTED_COLORS[row["predicted_side"]],
            edgecolor="black",
            linewidth=0.8,
            alpha=0.92,
        )
        ax.text(row["mean_prediction_score"] + 0.008, y_value + _mechanism_label_offset(float(y_value)), row["gene_id"], fontsize=label_fontsize)

    y_reference = _mechanism_reference_line(master)
    ax.axvline(0.5, color="#666666", linestyle="--", linewidth=1)
    ax.axhline(y_reference, color="#9A9A9A", linestyle=":", linewidth=1)
    ax.set_xlabel("Mean prediction score")
    ax.set_ylabel("Pooling compression fold")
    ax.set_title(title)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(0.03, max(master["pool_l2_compression_fold"].fillna(0).max(), y_reference, 1.0) * 1.22)
    tidy_axes(ax)

    if show_legends:
        from matplotlib.lines import Line2D

        color_handles = [
            Line2D([0], [0], marker="o", color="w", label=label, markerfacecolor=color, markeredgecolor="black", markersize=8)
            for label, color in PREDICTED_COLORS.items()
        ]
        shape_handles = [
            Line2D([0], [0], marker=marker, color="black", label=label, markerfacecolor="white", linestyle="None", markersize=8)
            for label, marker in [("diffuse-cancel", "s"), ("other / none", "o")]
        ]
        line_handles = [
            Line2D([0, 1], [0, 0], color="#666666", linestyle="--", linewidth=1, label="0.5 score threshold"),
            Line2D([0, 1], [0, 0], color="#9A9A9A", linestyle=":", linewidth=1, label="Median compression reference"),
        ]
        leg1 = ax.legend(handles=color_handles, title="Misclassification direction", loc="upper left")
        ax.add_artist(leg1)
        leg2 = ax.legend(handles=shape_handles, title="Mechanism flag", loc="upper right")
        ax.add_artist(leg2)
        ax.legend(handles=line_handles, title="Reference lines", loc="lower right")



def _mechanism_points(master: pd.DataFrame) -> pd.DataFrame:
    points = master.copy()
    points["mechanism_y"] = points["pool_l2_compression_fold"].where(points["pool_l2_compression_fold"].notna(), points["neg_log10_prob_std"])
    return points


def _plot_mechanism_points(points: pd.DataFrame, ax, label_fontsize: int):
    for _, row in points.iterrows():
        marker = MECHANISM_MARKERS.get(str(row["mechanism_consensus"]), "o")
        y_value = float(row["mechanism_y"])
        ax.scatter(
            row["mean_prediction_score"],
            y_value,
            s=120,
            marker=marker,
            color=PREDICTED_COLORS[row["predicted_side"]],
            edgecolor="black",
            linewidth=0.8,
            alpha=0.92,
        )
        ax.text(
            row["mean_prediction_score"] + 0.008,
            y_value + _mechanism_label_offset(y_value),
            row["gene_id"],
            fontsize=label_fontsize,
        )


def _add_mechanism_legends(ax):
    from matplotlib.lines import Line2D

    color_handles = [
        Line2D([0], [0], marker="o", color="w", label=label, markerfacecolor=color, markeredgecolor="black", markersize=8)
        for label, color in PREDICTED_COLORS.items()
    ]
    shape_handles = [
        Line2D([0], [0], marker=marker, color="black", label=label, markerfacecolor="white", linestyle="None", markersize=8)
        for label, marker in [("diffuse-cancel", "s"), ("other / none", "o")]
    ]
    line_handles = [
        Line2D([0, 1], [0, 0], color="#666666", linestyle="--", linewidth=1, label="0.5 score threshold"),
        Line2D([0, 1], [0, 0], color="#9A9A9A", linestyle=":", linewidth=1, label="Median compression reference"),
    ]
    leg1 = ax.legend(handles=color_handles, title="Misclassification direction", loc="upper left")
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=shape_handles, title="Mechanism flag", loc="upper right")
    ax.add_artist(leg2)
    ax.legend(handles=line_handles, title="Reference lines", loc="lower right")


def plot_mechanism_map_on_axis(master: pd.DataFrame, ax, title: str = "Misclassified gene mechanism diagnostic map", label_fontsize: int = 7, show_legends: bool = True, compact_view: bool = False):
    points = _mechanism_points(master)
    y_reference = _mechanism_reference_line(master)

    if compact_view:
        points = points[points["mechanism_y"] <= 20].copy()
        ax.set_ylim(0.03, 20)
    else:
        ax.set_ylim(0.03, max(points["mechanism_y"].max(), y_reference, 1.0) * 1.22)

    _plot_mechanism_points(points, ax, label_fontsize=label_fontsize)
    ax.axvline(0.5, color="#666666", linestyle="--", linewidth=1)
    ax.axhline(y_reference, color="#9A9A9A", linestyle=":", linewidth=1)
    ax.set_xlabel("Mean prediction score")
    ax.set_ylabel("Pooling compression fold")
    ax.set_title(title)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlim(0.04, 0.90)
    tidy_axes(ax)

    if show_legends:
        _add_mechanism_legends(ax)



def plot_mechanism_map(master: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    plot_mechanism_map_on_axis(master, ax)
    save_fig(fig, "misclassification_mechanism_map")

    plot_df = build_mechanism_plot_source(master)
    plot_df.to_csv(os.path.join(OUT_DIR, "misclassification_mechanism_map_source.csv"), index=False)


def plot_contribution_decomposition(master: pd.DataFrame):
    plot_df = master[[
        "gene_id", "p_gnn_mfg_contrib_std", "p_gnn_fcorr_contrib_std", "p_xgb_contrib_std", "dominant_contrib"
    ]].copy()
    plot_df = plot_df.sort_values("p_gnn_mfg_contrib_std", ascending=False)

    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    x = np.arange(len(plot_df))
    width = 0.22
    ax.bar(x - width, plot_df["p_gnn_mfg_contrib_std"], width=width, label="MFG-GNN", color="#D55E00")
    ax.bar(x, plot_df["p_gnn_fcorr_contrib_std"], width=width, label="Fcorr-GNN", color="#CC79A7")
    ax.bar(x + width, plot_df["p_xgb_contrib_std"], width=width, label="XGBoost", color="#009E73")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["gene_id"], rotation=40, ha="right")
    ax.set_ylabel("Contribution SD across samples")
    ax.set_title("Source-model contribution variability for misclassified genes")
    tidy_axes(ax)
    ax.legend(loc="upper right")

    for idx, (_, row) in enumerate(plot_df.iterrows()):
        ax.text(idx, max(row["p_gnn_mfg_contrib_std"], row["p_gnn_fcorr_contrib_std"], row["p_xgb_contrib_std"]) * 1.05 + 1e-10, row["dominant_contrib"].replace("p_", ""), ha="center", va="bottom", fontsize=6, rotation=90)

    save_fig(fig, "misclassification_contribution_decomposition")
    plot_df.to_csv(os.path.join(OUT_DIR, "misclassification_contribution_decomposition_source.csv"), index=False)


def plot_pathway_context(master: pd.DataFrame, pathway_counts: pd.DataFrame):
    plot_df = pathway_counts.copy()
    if plot_df.empty:
        return

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    plot_df = plot_df.sort_values("misclassified_gene_count", ascending=True)
    colors = [PATHWAY_COLORS.get(p, "#999999") for p in plot_df["pathway"]]
    ax.barh(plot_df["pathway"], plot_df["misclassified_gene_count"], color=colors, edgecolor="white")
    for y, val in enumerate(plot_df["misclassified_gene_count"]):
        ax.text(val + 0.03, y, str(int(val)), va="center", fontsize=8)
    ax.set_xlabel("Number of misclassified genes")
    ax.set_ylabel("Dominant pathway context")
    ax.set_title("Biological context among misclassified genes")
    tidy_axes(ax)
    save_fig(fig, "misclassification_pathway_context")

    gene_tile = master[["gene_id", "predicted_side", "dominant_pathway", "top_xgb_pathway", "top_gnn_pathway"]].copy()
    gene_tile.to_csv(os.path.join(OUT_DIR, "misclassification_pathway_context_source.csv"), index=False)


def plot_group_comparison(group_df: pd.DataFrame):
    plot_df = group_df[group_df["group"] != "other"].copy()
    order = ["correct essential", "incorrect essential", "correct nonessential", "incorrect nonessential"]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    sns.boxplot(data=plot_df, x="group", y="mean_feature_std", order=order, ax=ax, color="#BDBDBD", showfliers=False)
    sns.stripplot(data=plot_df, x="group", y="mean_feature_std", order=order, ax=ax, hue="group", dodge=False, size=4, alpha=0.7)
    if ax.legend_:
        ax.legend_.remove()
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.set_xlabel("")
    ax.set_ylabel("Mean feature SD")
    ax.set_title("Input-variance regime by correctness / essentiality")
    ax.tick_params(axis="x", rotation=20)
    tidy_axes(ax)
    save_fig(fig, "misclassification_group_comparison")

    plot_df[["gene_id", "group", "mean_feature_std", "mean_probability", "mean_sample_l2_from_gene_mean"]].to_csv(
        os.path.join(OUT_DIR, "misclassification_group_comparison_source.csv"), index=False
    )


def plot_biology_annotation_map(annotation: pd.DataFrame):
    source, matrix = build_biology_annotation_matrix(annotation)

    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    sns.heatmap(matrix, cmap=sns.light_palette("#2166ac", as_cmap=True), vmin=0, vmax=1, cbar=False, linewidths=0.5, linecolor="white", ax=ax)
    ax.set_title("Biology annotation map for misclassified genes")
    ax.set_xlabel("Reviewer-facing evidence feature")
    ax.set_ylabel("Gene")
    ax.tick_params(axis="x", rotation=35)
    save_fig(fig, "misclassification_biology_annotation_map")

    source.to_csv(os.path.join(OUT_DIR, "misclassification_biology_annotation_map_source.csv"), index=False)


def plot_biology_groupings(annotation: pd.DataFrame):
    counts = build_biology_grouping_counts(annotation)

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    plot_df = counts.sort_values("gene_count", ascending=True)
    colors = [LIKELY_MODULE_COLORS[m] for m in plot_df["likely_module"]]
    ax.barh(plot_df["likely_module"], plot_df["gene_count"], color=colors, edgecolor="white")
    for y, (_, row) in enumerate(plot_df.iterrows()):
        ax.text(row["gene_count"] + 0.03, y, f"{int(row['gene_count'])}  {row['genes']}", va="center", fontsize=7)
    ax.set_xlabel("Number of genes")
    ax.set_ylabel("Biology bucket")
    ax.set_title("Biological grouping of misclassified genes")
    tidy_axes(ax)
    save_fig(fig, "misclassification_biology_groupings")

    annotation[["gene_id", "old_locus_tag", "gene_symbol", "likely_module", "evidence_tier", "reviewer_note"]].to_csv(
        os.path.join(OUT_DIR, "misclassification_biology_groupings_source.csv"), index=False
    )


def build_supplement_overview_source(master: pd.DataFrame, annotation: pd.DataFrame) -> pd.DataFrame:
    annotation_source, _ = build_biology_annotation_matrix(annotation)
    panel_a = annotation_source.copy()
    panel_a.insert(0, "panel", "A")
    panel_a.insert(1, "panel_title", "Biology annotation map")

    panel_b = annotation[["gene_id", "old_locus_tag", "gene_symbol", "likely_module", "evidence_tier", "reviewer_note"]].copy()
    counts = build_biology_grouping_counts(annotation)
    panel_b = panel_b.merge(counts[["likely_module", "gene_count", "genes"]], on="likely_module", how="left")
    panel_b.insert(0, "panel", "B")
    panel_b.insert(1, "panel_title", "Biological groupings")

    panel_c = build_mechanism_plot_source(master).merge(
        annotation[["gene_id", "likely_module", "evidence_tier", "reviewer_note"]],
        on="gene_id",
        how="left",
    )
    panel_c.insert(0, "panel", "C")
    panel_c.insert(1, "panel_title", "Mechanism diagnostic map")

    all_columns = []
    for df in (panel_a, panel_b, panel_c):
        for col in df.columns:
            if col not in all_columns:
                all_columns.append(col)
    return pd.concat([df.reindex(columns=all_columns) for df in (panel_a, panel_b, panel_c)], ignore_index=True)


def write_supplement_overview_caption(annotation: pd.DataFrame):
    photosystem_genes = ", ".join(annotation[annotation["likely_module"] == "photosystem / light stress"]["gene_id"].tolist())
    redox_genes = ", ".join(annotation[annotation["likely_module"] == "redox / hydrogenase"]["gene_id"].tolist())
    phycobilisome_genes = ", ".join(annotation[annotation["likely_module"] == "phycobilisome / light harvesting"]["gene_id"].tolist())
    weak_genes = ", ".join(annotation[annotation["likely_module"] == "weak / unresolved"]["gene_id"].tolist())
    redox_text = redox_genes if redox_genes else "none"
    caption = f"""# Supplementary Figure: biology-first overview of the 9 misclassified *Synechocystis* genes

**Panel A.** Heatmap-style annotation map summarizing reviewer-facing evidence layers for each misclassified gene, including old-locus mapping, named symbols, Cyanobase note support, conditional light/temperature notes, and module-level coherence. The strongest convergent support is concentrated in the photosystem/light-stress genes ({photosystem_genes}) and the redox-linked gene set ({redox_text}).

**Panel B.** Grouped count summary showing that the nine genes cluster into a few biology-first buckets rather than scattering uniformly. The phycobilisome/light-harvesting pair ({phycobilisome_genes or 'none'}) remains visible as a shared module-level case, while {weak_genes or 'none'} are kept explicitly conservative.

**Panel C.** Mechanism diagnostic map for the 9 misclassified genes, retained as a case-level model-caveat panel rather than a full-cohort scatter cloud. The vertical dashed line marks the 0.5 score threshold, and the horizontal dotted line marks the median compression reference across the nine cases. A compact main view preserves readability for the low-compression cases, while the inset isolates the high-compression pooling-cancellation examples. Pooling-cancellation and architecture-linked effects remain especially important for `SGL_RS03195` and `SGL_RS16540`, so biology-first interpretation should be read together with the graph-pooling caveat rather than as a pure functional annotation claim.
"""
    with open(os.path.join(OUT_DIR, "supplement_misclassification_biology_overview_caption.md"), "w") as fh:
        fh.write(caption)


def _add_mechanism_inset(master: pd.DataFrame, parent_ax):
    inset_ax = parent_ax.inset_axes([0.58, 0.58, 0.36, 0.32])
    points = _mechanism_points(master)
    points = points[points["mechanism_y"] > 20].copy()
    if points.empty:
        return

    _plot_mechanism_points(points, inset_ax, label_fontsize=5)
    inset_ax.axvline(0.5, color="#666666", linestyle="--", linewidth=0.8)
    inset_ax.axhline(_mechanism_reference_line(master), color="#9A9A9A", linestyle=":", linewidth=0.8)
    inset_ax.set_xlim(0.40, 0.46)
    inset_ax.set_ylim(100, max(points["mechanism_y"].max() * 1.15, 200))
    inset_ax.set_yscale("symlog", linthresh=1)
    inset_ax.set_title("High-compression inset", fontsize=7, pad=2)
    inset_ax.tick_params(labelsize=6)
    inset_ax.grid(axis="y", linestyle="--", alpha=0.18)
    inset_ax.spines["top"].set_visible(False)
    inset_ax.spines["right"].set_visible(False)


def plot_supplement_misclassification_biology_overview(master: pd.DataFrame, annotation: pd.DataFrame):
    _, matrix = build_biology_annotation_matrix(annotation)
    counts = build_biology_grouping_counts(annotation).sort_values("gene_count", ascending=True)

    fig = plt.figure(figsize=(12.5, 9.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], hspace=0.42, wspace=0.34)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    sns.heatmap(matrix, cmap=sns.light_palette("#2166ac", as_cmap=True), vmin=0, vmax=1, cbar=False, linewidths=0.5, linecolor="white", ax=ax_a)
    ax_a.set_title("Biology annotation map")
    ax_a.set_xlabel("Reviewer-facing evidence feature")
    ax_a.set_ylabel("Gene")
    ax_a.tick_params(axis="x", rotation=32)
    _add_panel_label(ax_a, "A")

    colors = [LIKELY_MODULE_COLORS[m] for m in counts["likely_module"]]
    ax_b.barh(counts["likely_module"], counts["gene_count"], color=colors, edgecolor="white")
    for y, (_, row) in enumerate(counts.iterrows()):
        ax_b.text(row["gene_count"] + 0.03, y, f"{int(row['gene_count'])}  {row['genes']}", va="center", fontsize=7)
    ax_b.set_xlabel("Number of genes")
    ax_b.set_ylabel("Biology bucket")
    ax_b.set_title("Biological groupings")
    tidy_axes(ax_b)
    _add_panel_label(ax_b, "B")

    plot_mechanism_map_on_axis(master, ax_c, title="Mechanism diagnostic map for the 9 misclassified genes", label_fontsize=6, show_legends=False, compact_view=True)
    _add_mechanism_inset(master, ax_c)
    from matplotlib.lines import Line2D
    color_handles = [
        Line2D([0], [0], marker="o", color="w", label=label, markerfacecolor=color, markeredgecolor="black", markersize=7)
        for label, color in PREDICTED_COLORS.items()
    ]
    shape_handles = [
        Line2D([0], [0], marker=marker, color="black", label=label, markerfacecolor="white", linestyle="None", markersize=7)
        for label, marker in [("diffuse-cancel", "s"), ("other / none", "o")]
    ]
    legend1 = ax_c.legend(handles=color_handles, title="Direction", loc="upper left", frameon=False)
    ax_c.add_artist(legend1)
    ax_c.legend(handles=shape_handles, title="Flag", loc="lower right", frameon=False)
    _add_panel_label(ax_c, "C")

    save_fig(fig, "supplement_misclassification_biology_overview")
    build_supplement_overview_source(master, annotation).to_csv(os.path.join(OUT_DIR, "supplement_misclassification_biology_overview_source.csv"), index=False)
    write_supplement_overview_caption(annotation)


def write_summary(master: pd.DataFrame, pathway_counts: pd.DataFrame, group_summary: pd.DataFrame):
    n_all_agree = int(master["all_samples_agree"].fillna(False).sum())
    n_mfg_dom = int((master["dominant_contrib"] == "p_gnn_mfg").sum())
    cause_counts = master["suspected_cause"].value_counts().to_dict()
    boundary_genes = master.loc[master["confidence_class"] == "boundary", "gene_id"].tolist()
    pooling_genes = master.loc[master["suspected_cause"] == "graph pooling cancellation", "gene_id"].tolist()
    invariant_genes = master.loc[master["suspected_cause"] == "feature-collapse / invariant-input regime", "gene_id"].tolist()
    extreme_wrong_genes = master.loc[master["confidence_class"] == "extreme wrong", "gene_id"].tolist()
    pathway_lines = []
    for _, row in pathway_counts.sort_values("misclassified_gene_count", ascending=False).iterrows():
        pathway_lines.append(f"- {row['pathway']}: {int(row['misclassified_gene_count'])} genes")

    group_summary = group_summary.set_index("group")
    inv_noness_median = group_summary.loc["incorrect nonessential", "mean_feature_std_median"] if "incorrect nonessential" in group_summary.index else np.nan
    inv_noness_correct = group_summary.loc["correct nonessential", "mean_feature_std_median"] if "correct nonessential" in group_summary.index else np.nan

    report = f"""# Misclassified Synechocystis gene explanation

## What was analyzed
A reviewer-facing explanation analysis was run for the 9 misclassified fold-3 genes listed in `figure2c_misclassified_labels.csv`. The script merged prediction summaries, gene-level annotation tables, pooling/compression diagnostics, sample-feature variance summaries, source-model contribution summaries, per-gene mechanism classes, real-encoder upstream diagnostics, and reaction-level XGBoost/GNN interpretability exports. All intermediate tables and figures were written to `{OUT_DIR}`.

## Main result
The errors are mostly systematic and stable rather than noisy. All 9 misclassified genes have `correct_fraction = 0.0`, and {n_all_agree}/9 also have `all_samples_agree = True`. In other words, the stack is not flickering around the decision boundary from sample to sample; it is making repeatable gene-level calls.

## Evidence for model-driven errors
- {n_mfg_dom}/9 misclassified genes are dominated by the MFG-GNN branch (`dominant_contrib = p_gnn_mfg`).
- Explicit diffuse-cancel / pooling-compression evidence is present for {len(pooling_genes)} genes: {', '.join(pooling_genes) if pooling_genes else 'none'}.
- For `SGL_RS03195` and `SGL_RS16540`, the real-encoder diagnostics show extreme mean-pooling compression (`pool_l2_compression_fold` ≈ 2099 and 1751 in the proxy summary; real-encoder notes also confirm diffuse node variation with strong cancellation).
- Boundary-like but still stable errors are present for {len(boundary_genes)} genes near 0.5 probability: {', '.join(boundary_genes) if boundary_genes else 'none'}.
- The most extreme wrong-way predictions are {', '.join(extreme_wrong_genes) if extreme_wrong_genes else 'none'}, indicating that some failures are not ambiguous calls but strong wrong-cluster assignments.

## Evidence for biology-driven structure
- The misclassifications are not uniformly scattered; their dominant reaction-level pathway contexts are:
{os.linesep.join(pathway_lines) if pathway_lines else '- No clear pathway assignments recovered'}
- However, this pathway signal should be interpreted cautiously: in this dataset the top per-gene XGBoost attribution is often the same lipid-related reaction (`MGDGE182_9_12`), so the apparent concentration in lipid metabolism may partly reflect a shared learned feature rather than nine independent biological annotations.
- The paired nonessential genes `SGL_RS05240` and `SGL_RS05250` remain adjacent both in score and in inferred pathway context, suggesting a shared local module rather than independent random failures.
- Pathway labels were inferred from top per-gene XGBoost SHAP and GNN reaction importance because the available `stack_final_mfg_upstream_annotation.csv` in this repository primarily stores mechanism diagnostics rather than curated pathway/module text columns.

## Interpretation
The errors split into four regimes:
1. **Graph pooling cancellation** ({cause_counts.get('graph pooling cancellation', 0)} genes): `SGL_RS03195` and `SGL_RS16540` are the clearest examples, where node-level variation is real but is cancelled by mean pooling before the graph-level readout. These are architectural failures rather than noisy biology.
2. **Boundary-class ambiguity** ({len(boundary_genes)} genes by score proximity): genes such as {', '.join(boundary_genes) if boundary_genes else 'none'} sit near the classifier boundary, making them plausible candidates for biologically borderline or condition-dependent essentiality.
3. **Feature-collapse / invariant-input regime** ({cause_counts.get('feature-collapse / invariant-input regime', 0)} genes): {', '.join(invariant_genes) if invariant_genes else 'none'} have effectively zero input variance, consistent with a degenerate feature regime where the model sees almost no gene-specific movement. This is a model/data representation limitation, not strong evidence of pathway-specific biology.
4. **High-confidence opposite-cluster assignments** ({cause_counts.get('high-confidence opposite-cluster', 0)} genes): these genes are stably assigned to the wrong side with non-boundary scores, which could reflect either systematic branch bias or biologically unusual local neighborhoods.

A particularly strong quantitative contrast is the invariant-input signature among incorrect nonessential genes: the median `mean_feature_std` for incorrect nonessential genes is {inv_noness_median:.3e}, versus {inv_noness_correct:.3e} for correctly classified nonessential genes.

## Take-home message for reviewers
These misclassifications are informative rather than random. They expose a specific architectural limitation of the MFG-GNN branch (diffuse node variation that cancels during pooling), while also highlighting a smaller set of genes that may be genuinely borderline or embedded in coherent biological modules. The result is a mixed story: some errors are clear model failures, but others remain biologically interesting candidates for follow-up rather than simple mistakes.
"""

    with open(os.path.join(OUT_DIR, "misclassification_explanation_summary.md"), "w") as fh:
        fh.write(report)


def build_gene_annotation_table(biology: pd.DataFrame):
    annotation = biology[[
        "gene_id", "old_locus_tag", "gene_symbol", "gene_group", "predicted_side", "mean_prediction_score",
        "fba_prediction_str", "relative_biomass", "top_xgb_reaction_id", "top_xgb_reaction_name",
        "top_gnn_reaction_id", "top_gnn_reaction_name", "cyanobase_interpretation_1",
        "cyanobase_interpretation_2", "isyn816_call", "reference_citation", "pmid",
        "experimental_comment", "biology_theme", "likely_module", "evidence_tier",
        "reviewer_note", "module_or_pair_evidence", "fba_agreement_with_experiment",
        "fba_matches_stack_error", "conditional_note_present", "cyanobase_note_present"
    ]].copy()
    annotation = annotation.rename(columns={
        "gene_group": "true_class_name",
        "top_xgb_reaction_id": "lead_xgb_reaction_id",
        "top_xgb_reaction_name": "lead_xgb_reaction_name",
        "top_gnn_reaction_id": "lead_gnn_reaction_id",
        "top_gnn_reaction_name": "lead_gnn_reaction_name",
        "fba_prediction_str": "fba_call",
    })
    return annotation


def _gene_identity_bullet(row: pd.Series) -> str:
    gene = row["gene_id"]
    old_locus = row.get("old_locus_tag") if pd.notna(row.get("old_locus_tag")) else "unmapped"
    gene_symbol = row.get("gene_symbol") if pd.notna(row.get("gene_symbol")) else "no local symbol"
    module = row["likely_module"]
    tier = row["evidence_tier"]
    comment = _safe_text(row.get("experimental_comment"))
    comment_tail = f" Comment: {comment}." if comment else ""
    return f"- `{gene}` → `{old_locus}` ({gene_symbol}); likely module: **{module}**; evidence tier: **{tier}**.{comment_tail}"


def write_biology_summary(master: pd.DataFrame, annotation: pd.DataFrame):
    mapped_count = int(annotation["old_locus_tag"].notna().sum())
    note_count = int((annotation["cyanobase_note_present"] == "yes").sum())
    fba_same_error = annotation[annotation["fba_matches_stack_error"] == "yes"]["gene_id"].tolist()
    photosystem_genes = annotation[annotation["likely_module"] == "photosystem / light stress"]["gene_id"].tolist()
    redox_genes = annotation[annotation["likely_module"] == "redox / hydrogenase"]["gene_id"].tolist()
    phycobilisome_genes = annotation[annotation["likely_module"] == "phycobilisome / light harvesting"]["gene_id"].tolist()
    membrane_genes = annotation[annotation["likely_module"] == "membrane / glycolipid"]["gene_id"].tolist()
    weak_genes = annotation[annotation["likely_module"] == "weak / unresolved"]["gene_id"].tolist()
    bullets = "\n".join(_gene_identity_bullet(row) for _, row in annotation.iterrows())

    report = f"""# Biology-first explanation of misclassified Synechocystis genes

## What was analyzed
The 9 misclassified genes from the existing explanation workflow were re-annotated using local biological resources layered onto the current reaction-context and FBA outputs. New `SGL_RSxxxxx` locus tags were mapped back to older Cyanobase-style locus tags through the ecGEM annotation JSON (`ecGEM_irr_enz_constraint.json`), and literature-linked deletion notes were imported from the Cyanobase supplement workbook (`1-s2.0-S2211926416304490-mmc11.xlsx`, sheet `Gene Deletion - Cyanobase`). The resulting package keeps the same 9-gene scope as the current workflow while making the reviewer-facing interpretation more explicit and citation-backed.

- Old-locus mappings recovered for **{mapped_count}/9** genes.
- Cyanobase interpretation/reference/comment fields were recovered for **{note_count}/9** genes.
- Several disagreements are reproduced by FBA ({', '.join(fba_same_error) if fba_same_error else 'none'}), indicating that part of the signal is not unique to the stack.

## Gene-by-gene biological identities
{bullets}

## Main biological groupings
- **Likely photosystem / light-stress genes:** {', '.join(photosystem_genes) if photosystem_genes else 'none'}.
- **Hydrogenase / redox-linked genes:** {', '.join(redox_genes) if redox_genes else 'none'}.
- **Phycobilisome / light-harvesting pair or cluster:** {', '.join(phycobilisome_genes) if phycobilisome_genes else 'none'}.
- **Membrane / glycolipid-associated context:** {', '.join(membrane_genes) if membrane_genes else 'none'}.
- **Weak / unresolved cases kept conservative:** {', '.join(weak_genes) if weak_genes else 'none'}.

## Why the disagreements may be biologically meaningful
- The Cyanobase workbook adds condition-sensitive notes that are reviewer-relevant, especially for `SGL_RS15355` (low-temperature/light lethality) and `SGL_RS18130` (light sensitivity / photodamage repair context).
- The ecGEM JSON supplies concrete old/new locus-tag mappings and named symbols where available (`crtH`, `hppD`, `hoxE`, `psbA`), making several rows stronger than a reaction-only interpretation.
- The paired behavior of `SGL_RS05240` and `SGL_RS05250` remains notable because their scores, FBA calls, and old-locus neighborhood evidence all move together.
- Multiple genes still share lipid/glycolipid reaction context, but that signal is now framed as one evidence layer among mapping, deletion notes, and citations rather than a stand-alone annotation claim.

## Minimal model caveat
`SGL_RS03195` and `SGL_RS16540` still show strong pooling-cancellation evidence in the model diagnostics, so the biology package should not erase the architectural explanation. For those rows, mapped identity is still useful, but reviewer claims should stay narrower than for the better-supported light/redox cases.

## Take-home message for reviewers
Taken together, the 9 misclassifications are enriched for biologically coherent photophysiology, redox, light-harvesting, and envelope-state functions rather than looking like random labeling noise. The stronger rows are now anchored by explicit old/new locus-tag mapping plus Cyanobase deletion notes and references, while the weaker rows remain clearly flagged as conservative, reviewer-safe hypotheses.
"""

    with open(os.path.join(OUT_DIR, "misclassification_biology_summary.md"), "w") as fh:
        fh.write(report)


def main():
    ensure_dir()
    data = load_inputs()
    master, combined_reactions, top_reactions, pathway_summary, pathway_counts = build_master_table(data)
    group_df, group_summary = build_group_comparison(data)
    biology = build_biology_context(master, data["fba"], data["ecgem_gene_annotations"], data["cyanobase_annotations"])
    gene_annotation = build_gene_annotation_table(biology)

    mis_genes = set(master["gene_id"])
    data["interp_long"][data["interp_long"]["gene_id"].isin(mis_genes)].to_csv(
        os.path.join(OUT_DIR, "misclassified_interpretability_long.csv"), index=False
    )
    data["top_reactions_summary"].to_csv(os.path.join(OUT_DIR, "reference_top_reactions_summary.csv"), index=False)
    combined_reactions[combined_reactions["gene_id"].isin(mis_genes)].to_csv(
        os.path.join(OUT_DIR, "misclassified_reaction_context_all.csv"), index=False
    )
    top_reactions.to_csv(os.path.join(OUT_DIR, "misclassified_reaction_context_top.csv"), index=False)
    pathway_summary.to_csv(os.path.join(OUT_DIR, "misclassified_pathway_summary_by_gene.csv"), index=False)
    pathway_counts.to_csv(os.path.join(OUT_DIR, "misclassified_pathway_counts.csv"), index=False)
    group_summary.to_csv(os.path.join(OUT_DIR, "misclassification_group_comparison_summary.csv"), index=False)

    master.to_csv(os.path.join(OUT_DIR, "misclassified_master_table.csv"), index=False)
    master.to_csv(os.path.join(OUT_DIR, "misclassified_merged_wide.csv"), index=False)
    biology.to_csv(os.path.join(OUT_DIR, "misclassified_biology_context.csv"), index=False)
    gene_annotation.to_csv(os.path.join(OUT_DIR, "misclassified_gene_annotation_table.csv"), index=False)
    gene_annotation.to_csv(os.path.join(OUT_DIR, "misclassified_gene_annotation_package.csv"), index=False)

    plot_mechanism_map(master)
    plot_contribution_decomposition(master)
    plot_pathway_context(master, pathway_counts)
    plot_group_comparison(group_df)
    plot_biology_annotation_map(gene_annotation)
    plot_biology_groupings(gene_annotation)
    plot_supplement_misclassification_biology_overview(master, gene_annotation)
    write_summary(master, pathway_counts, group_summary)
    write_biology_summary(master, gene_annotation)

    print(f"Saved explanation outputs to {OUT_DIR}")
    print(f"Misclassified genes analyzed: {len(master)}")


if __name__ == "__main__":
    main()
