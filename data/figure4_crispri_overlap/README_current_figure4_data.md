# Figure 4 / CRISPRi overlap current data package

This directory contains the current Figure 4 related CRISPRi validation, model prediction heatmap, and prediction-vs-validation flow plot used for the Synechocystis analysis.

## Current exported figures

- `fig3b_crispri_validation_current.png/pdf`: CRISPRi experimental validation heatmap.
- `fig3b_sigmoid_prediction_current.png/pdf`: model-derived sigmoid/ecFBA essentiality heatmap.
- `fig3b_prediction_vs_validation_current.png/pdf`: flow plot comparing model classes with CRISPRi classes.

## CRISPRi validation heatmap data

Source files:

- `fig4_crispri_threshold_state_heatmap_long.csv`: long table used by the heatmap; one row per gene-condition pair.
- `fig4_crispri_threshold_state_heatmap_row_order.csv`: one row per gene, including ordering, raw LL/IL/HL fitness values, and final threshold class.
- `fig4_crispri_threshold_state_heatmap_summary.csv`: class-level counts and medians.
- `fig4_crispri_threshold_sensitivity.csv`: threshold sensitivity table for alternative severe-defect and above-range cutoffs.
- `fig3b_essentiality_heatmap_original_input.csv`: original CRISPRi fitness input table.

The CRISPRi validation heatmap displays original CRISPRi fitness scores for LL and HL only. IL is retained in the row-order table as a reference column but is not used for classification or display in the final heatmap. Lower CRISPRi fitness means stronger growth defect after CRISPRi repression. The two fitness thresholds were chosen a priori from the CRISPRi fitness scale to separate severe growth defects from borderline defects and from above-defect-range phenotypes; they were not tuned against model prediction accuracy. The same thresholds are applied to LL and HL, so there are no condition-specific threshold values.

Threshold states are assigned from raw CRISPRi fitness values:

- `D`: severe defect, `fitness < -2.5`
- `B`: borderline/moderate defect, `-2.5 <= fitness < -1.5`
- `S`: above defect range, `fitness >= -1.5`

The final class is assigned from the ordered pair `(LL state, HL state)`:

- `(D,D)` -> `LIE` (light-independent essential)
- `(D,B)`, `(D,S)`, `(B,S)` -> `LLE` (improves from LL to HL; low-light essential)
- `(B,D)`, `(S,D)`, `(S,B)` -> `HLE` (worsens from LL to HL; high-light essential)
- `(S,S)` -> `LINE` (light-independent non-essential)
- `(B,B)` -> `AMB` (borderline in both LL and HL; retained in the heatmap but excluded from the four-class flow plot/model comparison)

Current CRISPRi class counts:

- `LIE`: 87 genes
- `LLE`: 81 genes
- `HLE`: 42 genes
- `LINE`: 89 genes
- `AMB`: 24 genes

The CRISPRi validation heatmap includes all 323 genes. The flow plot excludes the 24 `AMB` genes and therefore uses 299 CRISPRi genes for the four-class comparison. Threshold sensitivity is summarized in `fig4_crispri_threshold_sensitivity.csv`. The nominal cutoffs (`D < -2.5`, `S >= -1.5`) give LIE=87, LLE=81, HLE=42, LINE=89, and AMB=24. Alternative cutoffs shifted by 0.5 fitness units preserve the main four-class structure while moving genes near the D/B and B/S boundaries into or out of AMB, as expected for borderline phenotypes.

## Model sigmoid/ecFBA heatmap data

Source file:

- `heatmap/fig3b_ecfba_proteome_alloc_heatmap.csv`

The values in this table are model-derived KO/KD relative growth ratios, not signed CRISPRi fitness scores. The plotted heatmap value is:

`essentiality = 1 - relative_growth_ratio`

Therefore:

- `essentiality = 1`: severe model growth loss after KO/KD, corresponding conceptually to strongly negative CRISPRi fitness.
- `essentiality = 0`: near-WT model growth after KO/KD, corresponding conceptually to non-essential/no strong CRISPRi defect.

No absolute value is applied to CRISPRi fitness in this calculation. The note is also recorded in `fig3b_sigmoid_prediction_calculation_note.csv`.

Current model heatmap class counts:

- `LIE`: 139 genes
- `LLE`: 28 genes
- `HLE`: 16 genes
- `LINE`: 140 genes

The model heatmap contains 323 genes x 12 light levels. Its heatmap height was adjusted to match the CRISPRi validation heatmap axis height. The left-side class labels show the number of genes in each model class. The left-side class color strip has no black divider lines; the heatmap itself keeps class divider lines.

## Prediction-vs-validation flow plot

The flow plot uses:

- model side: `fig3b_ecfba_proteome_alloc_heatmap.csv` classes mapped to `LIE/LLE/HLE/LINE`
- CRISPRi side: `fig4_crispri_threshold_state_heatmap_row_order.csv` current threshold classes

`AMB` genes are excluded from the flow plot. The CRISPRi binary column is derived from the current four-class labels:

- `LIE`, `LLE`, `HLE` -> `Essential`
- `LINE` -> `Non-essential`

This binary column is condition-aware and is not a direct single-threshold cut at `fitness = -2`.

## Plain FBA knockout baseline

The files `fig3b_crispri_323_fba_gene_knockout_predictions.csv`, `fig3b_crispri_323_fba_gene_knockout_metrics.csv`, and `fig3b_crispri_323_fba_gene_knockout_confusion.csv` contain the plain FBA gene knockout baseline for all 323 CRISPRi genes. All 323 genes are present in the ecGEM and optimized successfully. Plain FBA is binary and maps predictions only to `LIE` or `LINE`, so it cannot represent light-specific `LLE/HLE` behavior.

## Reproducible scripts

The current scripts are copied to:

- `../../code/plotting/root/plot_fig4_crispri_light_response_heatmap.py`
- `../../code/plotting/root/plot_fig3b_sigmoid_heatmap.py`
- `../../code/plotting/root/plot_fig3b_prediction_vs_validation.py`
- `../../code/model_core/run_crispri_323_fba_knockouts.py`
