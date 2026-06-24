# Misclassified Synechocystis gene explanation

## What was analyzed
A reviewer-facing explanation analysis was run for the 9 misclassified fold-3 genes listed in `figure2c_misclassified_labels.csv`. The script merged prediction summaries, gene-level annotation tables, pooling/compression diagnostics, sample-feature variance summaries, source-model contribution summaries, per-gene mechanism classes, real-encoder upstream diagnostics, and reaction-level XGBoost/GNN interpretability exports. All intermediate tables and figures were written to `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/explained`.

## Main result
The errors are mostly systematic and stable rather than noisy. All 9 misclassified genes have `correct_fraction = 0.0`, and 9/9 also have `all_samples_agree = True`. In other words, the stack is not flickering around the decision boundary from sample to sample; it is making repeatable gene-level calls.

## Evidence for model-driven errors
- 9/9 misclassified genes are dominated by the MFG-GNN branch (`dominant_contrib = p_gnn_mfg`).
- Explicit diffuse-cancel / pooling-compression evidence is present for 2 genes: SGL_RS03195, SGL_RS16540.
- For `SGL_RS03195` and `SGL_RS16540`, the real-encoder diagnostics show extreme mean-pooling compression (`pool_l2_compression_fold` ≈ 2099 and 1751 in the proxy summary; real-encoder notes also confirm diffuse node variation with strong cancellation).
- Boundary-like but still stable errors are present for 4 genes near 0.5 probability: SGL_RS03195, SGL_RS16540, SGL_RS05240, SGL_RS05250.
- The most extreme wrong-way predictions are SGL_RS18130, SGL_RS14050, SGL_RS03975, SGL_RS15355, indicating that some failures are not ambiguous calls but strong wrong-cluster assignments.

## Evidence for biology-driven structure
- The misclassifications are not uniformly scattered; their dominant reaction-level pathway contexts are:
- Lipid: 9 genes
- However, this pathway signal should be interpreted cautiously: in this dataset the top per-gene XGBoost attribution is often the same lipid-related reaction (`MGDGE182_9_12`), so the apparent concentration in lipid metabolism may partly reflect a shared learned feature rather than nine independent biological annotations.
- The paired nonessential genes `SGL_RS05240` and `SGL_RS05250` remain adjacent both in score and in inferred pathway context, suggesting a shared local module rather than independent random failures.
- Pathway labels were inferred from top per-gene XGBoost SHAP and GNN reaction importance because the available `stack_final_mfg_upstream_annotation.csv` in this repository primarily stores mechanism diagnostics rather than curated pathway/module text columns.

## Interpretation
The errors split into four regimes:
1. **Graph pooling cancellation** (2 genes): `SGL_RS03195` and `SGL_RS16540` are the clearest examples, where node-level variation is real but is cancelled by mean pooling before the graph-level readout. These are architectural failures rather than noisy biology.
2. **Boundary-class ambiguity** (4 genes by score proximity): genes such as SGL_RS03195, SGL_RS16540, SGL_RS05240, SGL_RS05250 sit near the classifier boundary, making them plausible candidates for biologically borderline or condition-dependent essentiality.
3. **Feature-collapse / invariant-input regime** (4 genes): SGL_RS05240, SGL_RS05250, SGL_RS03975, SGL_RS15355 have effectively zero input variance, consistent with a degenerate feature regime where the model sees almost no gene-specific movement. This is a model/data representation limitation, not strong evidence of pathway-specific biology.
4. **High-confidence opposite-cluster assignments** (3 genes): these genes are stably assigned to the wrong side with non-boundary scores, which could reflect either systematic branch bias or biologically unusual local neighborhoods.

A particularly strong quantitative contrast is the invariant-input signature among incorrect nonessential genes: the median `mean_feature_std` for incorrect nonessential genes is 6.909e-16, versus 3.682e-15 for correctly classified nonessential genes.

## Take-home message for reviewers
These misclassifications are informative rather than random. They expose a specific architectural limitation of the MFG-GNN branch (diffuse node variation that cancels during pooling), while also highlighting a smaller set of genes that may be genuinely borderline or embedded in coherent biological modules. The result is a mixed story: some errors are clear model failures, but others remain biologically interesting candidates for follow-up rather than simple mistakes.
