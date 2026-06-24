| 240 rows; split_seed=161 representative model_seed=1 gene calls | Fig. 5 || Four-class held-out predictions | `/home/huangjiesheng/flux_sampling/Synechocystis sp/4class/image/fig4_split161_final_grid_predictions.csv` | 240 rows; split_seed=161 representative model_seed=1 gene calls | Fig. 5 |# FluxStack final figures: data provenance and result summary

This file summarizes the data behind the six final figures in:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/final`

Figures 1-2 are methods figures. Figures 3-6 are results figures and are described panel-by-panel with the underlying files, sample sizes, and main numeric results. The directory below is especially important for the previously plotted Figure 3 result panels:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/final/ttt`

Important convention: in the CRISPRi data, lower fitness score means worse fitness after repression. Negative values therefore indicate growth defects; several scripts convert this into a positive defect by using `(-fitness).clip(lower=0)`.

---

## Global source data

| Object | File | Size / content | Used in |
|---|---|---:|---|
| Enzyme-constrained model | `/home/huangjiesheng/flux_sampling/Synechocystis sp/ecGEM_irr_enz_constraint.json` | 1568 reactions, 928 metabolites, 816 genes | Fig. 1-4 |
| Essential labels | `/home/huangjiesheng/flux_sampling/Synechocystis sp/essential_genes.txt` | 71 genes | Fig. 1-3 |
| Non-essential labels | `/home/huangjiesheng/flux_sampling/Synechocystis sp/non_essential_genes.txt` | 94 genes | Fig. 1-3 |
| All binary labels | `/home/huangjiesheng/flux_sampling/Synechocystis sp/all_labeled_genes.txt` | 165 genes | Fig. 3-4 |
| CRISPRi gene-level fitness / four-class labels | `/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv` | 323 genes x 16 columns | Fig. 4-5 |
| CRISPRi guide-level light fitness | `/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/source_data/synechocystis_crispri_light_fitness_distribution.csv` | 20707 guide-level rows | Fig. 4 |
| Binary FluxStack predictions | `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/our_model/our_model_predictions.csv` | 165 gene-level predictions | Fig. 3 |
| Binary FluxStack sample predictions | `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/our_model/our_model_sample_predictions.csv` | 16500 sample-level rows | Fig. 3 |
| Four-class held-out predictions | `/home/huangjiesheng/flux_sampling/Synechocystis sp/4class/image/fig4_split161_final_grid_predictions.csv` | 240 rows; split_seed=161 representative model_seed=1 gene calls | Fig. 5 |
| Diel dFBA time course | `/home/huangjiesheng/flux_sampling/Synechocystis sp/light_night/four_class_dfba_timecourse.csv` | 1445 rows | Fig. 6 |

---

## Figure 1: ecGEM to KO flux-sampling data

Final image:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/final/figure1.png`

This is a methods schematic. It is not generated from one plotting CSV, but every data object shown in the workflow can be traced locally.

| Figure element | Local source | Data represented |
|---|---|---|
| ecGEM metabolic network | `ecGEM_irr_enz_constraint.json` | Stoichiometry, bounds, genes, enzyme constraints |
| Steady-state and bounds constraints | `ecGEM_irr_enz_constraint.json` | `Sv = 0`, reaction lower/upper bounds |
| Biomass objective | `BIOMASS_Ec_SynAuto_1` in model JSON | Main autotrophic biomass reaction |
| Gene KO flux sampling | `/home/huangjiesheng/flux_sampling/data_generation.py` | KO model generation and OptGP/ACHR sampling |
| Feature matrix loading | `/home/huangjiesheng/flux_sampling/synechocystis_training.py` | Loads flux samples and aggregates by gene |
| Binary labels | `essential_genes.txt`, `non_essential_genes.txt` | 71 essential and 94 non-essential labels |

Relevant code behavior:

- `data_generation.py` builds a fresh model for each gene KO, computes KO essentiality, samples fluxes, and stores `X, y, z`, where `X` is flux features, `y` is essential/non-essential label, and `z` is gene ID.
- `synechocystis_training.py` expects compressed flux-sampling files such as `synechocystis_1x_essential.npz` and `synechocystis_1x_nonessential.npz`, then aggregates all samples from one gene into a gene-level vector.
- The current final result directory keeps the downstream predictions and sample-level prediction tables; not every raw ecGEM KO sampling matrix is preserved next to the final figures.

---

## Figure 2: FluxStack architecture

Final image:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/final/figure2.png`

This is also a methods figure. The figure describes how mass-flow graph, flux-correlation graph, and reaction-level features enter the stacked model.

| Architecture block | Data / result file | Notes |
|---|---|---|
| FBA / ecFBA baseline | `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/baselines/baseline_fba_results.csv` | Binary baseline summary |
| FBA / ecFBA per-gene prediction | `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/baselines/baseline_ecfba_predictions.csv` | 165 binary genes |
| ML baselines | `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/baselines/baseline_ml_metrics_per_fold.csv` | RF, SVM, XGB, CNN, LSTM |
| MFG-GNN branch | `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/baselines/baseline_gnn_mfg_metrics_per_fold.csv` | Mass-flow graph GNN |
| Fcorr-GNN branch | `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/baselines/baseline_gnn_fcorr_metrics_per_fold.csv` | Flux-correlation graph GNN |
| Stack meta-learner | `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/our_model/our_model_metrics_per_fold.csv` | Logistic regression over `gnn_mfg,gnn_fcorr,xgb` |
| Stack predictions | `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/our_model/our_model_predictions.csv` | 165 gene-level predictions |
| Sample-level inspection | `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/our_model/our_model_sample_predictions.csv` | 165 genes x 100 samples |

The stack model uses 5 folds. Each fold has `n_train=132` and `n_test=33`, a fixed threshold of `0.5`, and logistic regression as the meta-learner.

---

## Figure 3: binary prediction performance and error analysis

Final image:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/final/figure3.png`

Direct previous plotting data:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/final/ttt`

This `ttt` directory contains the Prism-ready files used for the earlier result plot:

| File in `ttt` | Content |
|---|---|
| `figure2a_roc_auc_prism_xy_table.csv` | ROC curve XY table for Naive, FBA, SVM, CNN, XGB, MFG-GNN, Fcorr-GNN, Stack |
| `figure2c_rank_probability_long.csv` | 33 fold-3 test genes ranked by mean prediction score |
| `figure2c_prism_xy_table.csv` | Prism XY table for true essential, true nonessential, and misclassified genes |
| `figure2c_misclassified_labels.csv` | 9 labeled misclassified outliers |
| `figure2d_top_curve_long.csv` | Full ranked XGB SHAP curve for 1568 reactions |
| `figure2d_pathway_boxplot_long.csv` | Top-20 SHAP reactions grouped by pathway and fold |
| `figure2e_confidence_bin_accuracy.csv` | Confidence-bin accuracy table |
| `supplement_panel_c_mechanism_map_prism.csv` | Mechanism/caveat table for the 9 misclassified genes |
| `supplement_panel_c_mechanism_map_prism_xy.csv` | XY version of mechanism/caveat map |
| `supplement_misclassification_biology_overview.png` | Supplementary biology overview figure |

The same data also exists in the working result directory:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/prism`

### Panel A: ROC and model metrics

Main files:

- `ttt/figure2a_roc_auc_prism_xy_table.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/panel_a_overall_accuracy_summary.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/prism/figure2a_roc_auc_summary.csv`

| Method | Accuracy | AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Naive | 0.552 | 0.572 | 0.606 | 0.606 | 0.606 |
| FBA | 0.733 | 0.739 | 0.805 | 0.702 | 0.750 |
| RF | 0.703 | 0.760 | 0.763 | 0.700 | 0.724 |
| SVM | 0.721 | 0.723 | 0.792 | 0.700 | 0.737 |
| XGB | 0.703 | 0.747 | 0.763 | 0.700 | 0.724 |
| CNN | 0.703 | 0.713 | 0.772 | 0.689 | 0.721 |
| LSTM | 0.703 | 0.739 | 0.779 | 0.679 | 0.720 |
| MFG-GNN | 0.739 | 0.738 | 0.815 | 0.711 | 0.753 |
| Fcorr-GNN | 0.600 | 0.745 | 0.463 | 0.474 | 0.459 |
| Stack / FluxStack | 0.903 | 0.958 | 0.868 | 0.989 | 0.923 |

FluxStack improves binary prediction beyond FBA and all single branches. The strongest improvement is AUC: `0.958` for FluxStack versus `0.739` for FBA.

### Panel B: class-specific binary accuracy

Main file:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/panel_b_class_accuracy_summary.csv`

| Method | Essential accuracy | Nonessential accuracy |
|---|---:|---:|
| Naive | 0.606 | 0.479 |
| XGB | 0.700 | 0.702 |
| MFG-GNN | 0.711 | 0.773 |
| Fcorr-GNN | 0.474 | 0.757 |
| Stack / FluxStack | 0.989 | 0.788 |

FluxStack is especially strong on essential genes. Nonessential prediction remains harder.

### Panel C: ranked prediction score and stable misclassification

Main files:

- `ttt/figure2c_rank_probability_long.csv`
- `ttt/figure2c_prism_xy_table.csv`
- `ttt/figure2c_misclassified_labels.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/panel_c_gene_score_summary.csv`

Panel C uses fold 3, with 33 test genes and 100 sample-level predictions per gene. There are 9 stable misclassified genes.

| Gene | True group | Mean score | Predicted region |
|---|---|---:|---|
| `SGL_RS18130` | essential | 0.067 | predicted nonessential |
| `SGL_RS14050` | essential | 0.067 | predicted nonessential |
| `SGL_RS09760` | essential | 0.416 | predicted nonessential |
| `SGL_RS03195` | essential | 0.431 | predicted nonessential |
| `SGL_RS16540` | essential | 0.432 | predicted nonessential |
| `SGL_RS05240` | nonessential | 0.545 | predicted essential |
| `SGL_RS05250` | nonessential | 0.545 | predicted essential |
| `SGL_RS03975` | nonessential | 0.864 | predicted essential |
| `SGL_RS15355` | nonessential | 0.869 | predicted essential |

All 9 are stable in the sample-level plot: their min and max prediction scores are essentially identical within each gene. This argues against random sampling noise as the main cause.

### Panel D: XGB reaction importance

Main files:

- `ttt/figure2d_top_curve_long.csv`
- `ttt/figure2d_pathway_boxplot_long.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/interpretability_xgb_shap_global.csv`

The ranked SHAP curve covers all 1568 reactions. Top reactions:

| Rank | Reaction | Mean abs SHAP | Interpretation |
|---:|---|---:|---|
| 1 | `MGDGE182_9_12` | 1.361 | membrane lipid / glycolipid metabolism |
| 2 | `CUabcpp_num1` | 0.634 | copper ABC transport |
| 3 | `DAPE` | 0.417 | amino acid / diaminopimelate metabolism |
| 4 | `MGDGE160` | 0.385 | membrane lipid / glycolipid metabolism |
| 5 | `NAKt2pp` | 0.319 | ion transport / sodium-potassium balance |

Top-20 pathway counts from `figure2d_pathway_boxplot_long.csv`: Amino acid 4, Other 4, Lipid 3, Carbon fixation 3, Energy 3, Transport 2, Nucleotide 1.

### Panel E: confidence-bin accuracy

Main files:

- `ttt/figure2e_confidence_bin_accuracy.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/panel_e_confidence_bin_accuracy.csv`

| Confidence bin | n | Accuracy | Mean confidence | Mean entropy |
|---|---:|---:|---:|---:|
| `(0.4, 0.6]` | 10 | 0.500 | 0.545 | 0.994 |
| `(0.6, 0.8]` | 14 | 0.786 | 0.703 | 0.867 |
| `(0.8, 1.0]` | 141 | 0.879 | 0.971 | 0.163 |

Higher confidence bins have higher accuracy and lower entropy. The lowest-confidence bin is small, so it should be interpreted cautiously.

### Misclassification mechanism supplement

Main files in `ttt`:

- `supplement_panel_c_mechanism_map_prism.csv`
- `supplement_panel_c_mechanism_map_prism_xy.csv`
- `supplement_misclassification_biology_overview.png`
- `supplement_misclassification_biology_overview_caption.md`

The mechanism table groups the 9 misclassified genes into several causes:

| Gene | Predicted side | Suspected cause | Likely module |
|---|---|---|---|
| `SGL_RS18130` | essential -> nonessential | high-confidence opposite-cluster | photosystem / light stress |
| `SGL_RS14050` | essential -> nonessential | high-confidence opposite-cluster | weak / unresolved |
| `SGL_RS09760` | essential -> nonessential | high-confidence opposite-cluster | redox / hydrogenase |
| `SGL_RS03195` | essential -> nonessential | graph pooling cancellation | weak / unresolved |
| `SGL_RS16540` | essential -> nonessential | graph pooling cancellation | photosystem / light stress |
| `SGL_RS05240` | nonessential -> essential | feature-collapse / invariant-input regime | phycobilisome / light harvesting |
| `SGL_RS05250` | nonessential -> essential | feature-collapse / invariant-input regime | phycobilisome / light harvesting |
| `SGL_RS03975` | nonessential -> essential | feature-collapse / invariant-input regime | photosystem / light stress |
| `SGL_RS15355` | nonessential -> essential | feature-collapse / invariant-input regime | photosystem / light stress |

This supplement should be framed as an error-analysis aid, not as proof that every error is a new biological discovery.

---

## Figure 4: light-dependent CRISPRi classes and model overlap

Final image:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/final/figure4.png`

Visual encoding note after redesign: Figure 4 now makes light condition an explicit variable. Each panel shows all genes in one CRISPRi class as connected LL -> IL -> HL fitness profiles; thin lines are individual genes, the thick line is the class median, and the shaded band is the interquartile range. Class sizes are preserved: LIE=107, HLE=45, LLE=106, LINE=65. Lower fitness means a stronger defect after repression.

Relevant scripts and source directories:

- `/home/huangjiesheng/flux_sampling/plot_crispri_model_framework_comparison.py`
- `/home/huangjiesheng/flux_sampling/plot_fig3b_prediction_vs_validation.py`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/prism/heatmap`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/prism/sankey`

### Guide-level CRISPRi light fitness and light-response profiles

Main files:

- `/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/source_data/synechocystis_crispri_light_fitness_distribution.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/source_data/fig4_crispri_light_response_profiles_long.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/source_data/fig4_crispri_light_response_profiles_summary.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/source_data/bio9_crispri_light_summary.csv`
- Upstream workbook: `/home/huangjiesheng/flux_sampling/Synechocystis sp/light_paper/tpc.23.00192Supplemental Data Set 2.xlsx`

| Light condition | n guide RNAs | Mean fitness | Median fitness |
|---|---:|---:|---:|
| 100 | 6864 | -0.538 | -0.067 |
| 300 | 6958 | -0.931 | -0.009 |
| 0/300 | 6885 | -0.813 | 0.029 |

These are guide-level distributions. Lower fitness means stronger defect after CRISPRi repression.

### Gene-level CRISPRi four-class labels

Main file:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv`

| Class | Category in file | n genes | Mean `HL - LL` | Mean fitness |
|---|---|---:|---:|---:|
| LIE | Constitutively essential | 107 | 0.093 | -2.903 |
| HLE | High-light essential | 45 | -1.682 | -1.866 |
| LLE | Low-light essential | 106 | 1.943 | -2.287 |
| LINE | Condition-neutral | 65 | 0.000 | -0.618 |

Interpretation:

- `HL - LL < 0`: high-light fitness is lower, so the gene is more high-light essential.
- `HL - LL > 0`: low-light fitness is lower, so the gene is more low-light essential.
- HLE + LLE = `151/323`, so condition-dependent essentiality is a major part of the CRISPRi landscape.

Current Fig. 4 CRISPRi heatmap labels use a three-state threshold scheme rather than a binary defect indicator. The same fitness thresholds are applied to both LL and HL: severe defect `D` is `fitness < -2.5`, borderline/moderate defect `B` is `-2.5 <= fitness < -1.5`, and above-defect-range state `S` is `fitness >= -1.5`. These cutoffs were chosen a priori from the CRISPRi fitness scale to separate severe defects from borderline and above-defect phenotypes, not tuned against model predictions. The final label is assigned from the ordered pair `(LL state, HL state)`: `(D,D) -> LIE`, `(D,B)/(D,S)/(B,S) -> LLE`, `(B,D)/(S,D)/(S,B) -> HLE`, `(S,S) -> LINE`, and `(B,B) -> AMB`. `AMB` denotes genes that are borderline in both LL and HL; these genes are retained in the CRISPRi heatmap but excluded from the four-class flow plot and four-class model comparison.

Threshold sensitivity is provided in `/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/source_data/fig4_crispri_threshold_sensitivity.csv`. A compact summary is:

| Scenario | D cutoff | S cutoff | LIE | LLE | HLE | LINE | AMB | Unchanged vs nominal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nominal | -2.5 | -1.5 | 87 | 81 | 42 | 89 | 24 | 1.000 |
| Stricter severe defect | -3.0 | -1.5 | 54 | 85 | 41 | 89 | 54 | 0.848 |
| Lenient severe defect | -2.0 | -1.5 | 119 | 74 | 35 | 89 | 6 | 0.870 |
| Stricter above-range | -2.5 | -1.0 | 87 | 87 | 41 | 61 | 47 | 0.851 |
| Lenient above-range | -2.5 | -2.0 | 87 | 70 | 36 | 122 | 8 | 0.867 |

### Model four-class heatmap

Main file:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/prism/heatmap/fig3b_ecfba_proteome_alloc_heatmap.csv`

| Class | Model predicted genes | CRISPRi genes |
|---|---:|---:|
| LIE / Constitutively essential | 139 | 107 |
| HLE / High-light essential | 16 | 45 |
| LLE / Low-light essential | 28 | 106 |
| LINE / Condition-neutral | 140 | 65 |

The model underestimates HLE/LLE and overestimates LINE. This is the main motivation for moving beyond a single mechanistic FBA-style baseline.

Do not confuse this file with:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/4class/fba_323_predictions.csv`

That file is a plain FBA binary KO mapped only to LIE/LINE, giving `LIE=185` and `LINE=138`, with no HLE or LLE predictions.

### Sankey / overlap data

Main files:

- `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/prism/sankey/sankey_per_gene_all_stages.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/prism/sankey/sankey_all_flows_combined.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/prism/sankey/sankey_flow2_sigmoid_to_crispri_overlap.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/prism/sankey/sankey_stage_summary.csv`

The per-gene Sankey table contains 165 genes. The overlap flow table sums to 165. Some `n_total` fields in `sankey_stage_summary.csv` are inconsistent with the count sums, so use `sankey_per_gene_all_stages.csv` and the flow table as the reliable source.

Overlap matrix:

| Model class | CRISPRi Const-Ess | CRISPRi HL-Ess | CRISPRi LL-Ess | CRISPRi Neutral |
|---|---:|---:|---:|---:|
| Const-Ess | 27 | 4 | 11 | 0 |
| HL-Ess | 3 | 10 | 4 | 12 |
| LL-Ess | 7 | 2 | 23 | 9 |
| Neutral | 0 | 12 | 13 | 28 |

Model marginal counts are `[42, 29, 41, 53]`; CRISPRi marginal counts are `[37, 28, 51, 49]`. The total variation distance is `0.061`, and the chi-square p value is `0.392`. Marginal distributions are therefore similar, but gene-level off-diagonal flow remains substantial.

---

## Figure 5: CRISPRi landscape and held-out four-class prediction

Final image:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/final/figure5.png`

This final image is an exact copy of:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/4class/image/combined_crispri_scatter_prediction_grid.png`

Generation scripts:

- `/home/huangjiesheng/flux_sampling/Synechocystis sp/4class/image/combine_crispri_scatter_with_prediction_grid.py`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/4class/image/plot_intuitive_prediction_grid.py`

### Panel A: CRISPRi high-light vs low-light fitness scatter

Main files:

- `/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/source_data/fig3b_essentiality_heatmap.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/4class/image/prism/crispri_scatter_4class_source_long.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/4class/image/prism/crispri_scatter_4class_summary.csv`

Panel A contains all 323 CRISPRi-labeled genes. The x-axis is low-light fitness, the y-axis is high-light fitness. HLE genes lie toward lower high-light fitness; LLE genes lie toward lower low-light fitness.

| Class | n | Mean `HL - LL` |
|---|---:|---:|
| LIE | 107 | 0.093 |
| HLE | 45 | -1.682 |
| LLE | 106 | 1.943 |
| LINE | 65 | 0.000 |

### Panel B: final four-class model progression (split_seed=161)

Main file:

- `data/source_data/fig5_final_four_class_model_progression_split161.csv`

The final four-class result is reported as a mechanistic-to-predictive progression on a fixed stratified 80/20 split (`split_seed=161`, `n_test=60`). FBA is deterministic and therefore has one evaluation row; the learned models are summarized over five model-seed repeats.

| Method | Role | n_test | n_repeats | Accuracy mean | Accuracy max | Balanced accuracy mean | Macro-F1 mean | Macro-F1 max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| FBA | Mechanistic baseline | 60 | 1 | 0.317 | 0.317 | 0.264 | 0.199 | 0.199 |
| light-aware kdFBA | Mechanistic light-response feature model | 60 | 5 | 0.430 | 0.433 | 0.365 | 0.336 | 0.342 |
| flux sampling / FCL | Supervised learner on light-aware kdFBA flux-sampling features | 60 | 5 | 0.417 | 0.450 | 0.358 | 0.320 | 0.357 |
| FluxStack | Original FluxStack plus annotation | 60 | 5 | 0.603 | 0.617 | 0.587 | 0.584 | 0.602 |

Interpretation:

- `FBA` and `light-aware kdFBA` are mechanism-level baselines.
- `flux sampling / FCL` tests supervised learning over flux-sampling features generated from the light-aware/proteome-allocation kdFBA workflow.
- `FluxStack` uses original FluxStack probabilities from `GNN_mfg + GNN_fcorr + XGBflux` together with `XGB_anno` and `GBM_anno` annotation probabilities.

The exploratory 0.650 `Anno2+FSwavg-wavg` result is not the manuscript-level FluxStack because its third probability source was the LA/Anno/FCL ensemble rather than the original GNN/XGBflux FluxStack stream.

---

## Figure 6: high/low diel dFBA growth context

Final image:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/figures/final/figure6.png`

This final image is an exact copy of:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/light_night/combined_three_panel_diel_dfba_analysis.png`

Generation script:

`/home/huangjiesheng/flux_sampling/Synechocystis sp/light_night/plot_combined_dfba_three_panel.py`

### Panel A: endpoint KO/WT biomass ratio

Main files:

- `/home/huangjiesheng/flux_sampling/Synechocystis sp/light_night/high_low_dfba_endpoint_ratios.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/light_night/prism/panel_A_endpoint_ratio_long.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/light_night/prism/panel_A_endpoint_ratio_wide.csv`

| Class | High-light diel ratio | Low-light diel ratio |
|---|---:|---:|
| LIE | 0.131 | 0.844 |
| HLE | 0.131 | 0.888 |
| LLE | 0.276 | 0.844 |
| LINE | 0.998 | 1.000 |
| WT | 1.000 | 1.000 |

High-light diel separates the classes more strongly. Low-light diel has a compressed dynamic range because WT growth is already low.

### Panel B: day/night biomass-gain contribution

Main files:

- `/home/huangjiesheng/flux_sampling/Synechocystis sp/light_night/high_low_dfba_day_night_gains.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/light_night/prism/panel_B_day_night_gain_long.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/light_night/prism/panel_B_day_night_gain_wide.csv`

| Condition | Class | Day gain | Night gain |
|---|---|---:|---:|
| High-light diel | WT | 0.633 | 0.037 |
| High-light diel | LINE | 0.632 | 0.037 |
| High-light diel | LLE | 0.104 | 0.008 |
| High-light diel | HLE | 0.000 | 0.001 |
| High-light diel | LIE | 0.000 | 0.001 |
| Low-light diel | WT | 0.017 | 0.002 |
| Low-light diel | LINE | 0.017 | 0.002 |
| Low-light diel | HLE | 0.005 | 0.001 |
| Low-light diel | LIE | 0.000 | 0.001 |
| Low-light diel | LLE | 0.000 | 0.001 |

Most biomass gain comes from day phase. The class-dependent differences are therefore mainly light-driven rather than night-driven.

### Panel C: representative dFBA time courses

Main files:

- `/home/huangjiesheng/flux_sampling/Synechocystis sp/light_night/four_class_dfba_timecourse.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/light_night/four_class_dfba_gene_factors.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/light_night/prism/panel_C_timecourse_long.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/light_night/prism/panel_C_biomass_timecourse_wide.csv`
- `/home/huangjiesheng/flux_sampling/Synechocystis sp/light_night/prism/representative_gene_photon_factors.csv`

Representative genes:

| Class | Gene | Label | Truth category | day photon factor | ratio at 20 | ratio at 300 |
|---|---|---|---|---:|---:|---:|
| LIE | `SGL_RS14465` | `SGL_RS14465` | Constitutively essential | 0.000 | 0.000 | 0.000 |
| HLE | `SGL_RS02680` | `SGL_RS02680` | High-light essential | 0.179 | 0.302 | 0.000 |
| LLE | `SGL_RS03265` | `psbU` | Low-light essential | 0.125 | 0.000 | 0.300 |
| LINE | `SGL_RS06375` | `SGL_RS06375` | Condition-neutral | 0.998 | 0.997 | 0.998 |

`four_class_dfba_timecourse.csv` contains 1445 rows, with time from `0` to `72 h` and curve labels `WT`, `LIE`, `HLE`, `LLE`, `LINE`.

Figure 6 is a model-based mechanistic context. It should not be described as an experimental growth curve.

---

## Overall conclusions supported by the final figures

1. The binary workflow is built on a 1568-reaction enzyme-constrained model and 165 experimental binary labels.
2. FluxStack substantially improves binary essentiality prediction: AUC `0.958` and accuracy `0.903` versus FBA AUC `0.739` and accuracy `0.733`.
3. The remaining 9 binary misclassifications are stable, not random sample-level fluctuations.
4. CRISPRi data show broad light-dependent essentiality: HLE + LLE = `151/323` genes.
5. Light-aware kdFBA improves the mechanism-level four-class signal over plain FBA on the split_seed=161 held-out genes.
6. Flux sampling / FCL provides the supervised flux-feature baseline, while FluxStack combines original GNN/XGBflux FluxStack probabilities with annotation probabilities and reaches mean accuracy 0.603 and mean macro-F1 0.584.
7. Diel dFBA simulations place the four classes into a mechanistic growth context, with most class separation arising during light/day phases.

## Writing cautions

- Treat CRISPRi fitness and labels as experimental observations; treat FBA, overlap-diel, proteome-allocation, and dFBA curves as model outputs.
- Do not claim Figure 6 is an experimental validation time course.
- Do not claim all misclassified genes are new biology; several rows are explicitly architecture/caveat cases.
- For Figure 4 Sankey data, use the per-gene and flow tables rather than the inconsistent `n_total` field in `sankey_stage_summary.csv`.
