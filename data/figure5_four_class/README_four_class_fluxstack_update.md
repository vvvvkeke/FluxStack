# Figure 5 four-class FluxStack update

This folder contains the curated four-class light-dependent essentiality data and reporting notes for the manuscript-level model progression.

## Final reporting model progression

The final four-class result is reported as a mechanistic-to-predictive progression:

```text
FBA -> light-aware kdFBA -> flux sampling / FCL -> FluxStack
```

Definitions used for the final table:

- `FBA`: deterministic FBA knockout predictions evaluated on the same split_seed=161 held-out genes.
- `light-aware kdFBA`: XGBoost trained on light-aware kdFBA response features, including per-light essentiality and low/high response contrasts.
- `flux sampling / FCL`: supervised learner over flux-sampling features generated from the light-aware/proteome-allocation kdFBA workflow.
- `FluxStack`: original FluxStack probabilities from `GNN_mfg + GNN_fcorr + XGBflux`, integrated with `XGB_anno` and `GBM_anno` annotation probabilities by weighted averaging plus bias tuning.

The machine-readable source table is:

`data/source_data/fig5_final_four_class_model_progression_split161.csv`

## Final split_seed=161 held-out performance

| method | n_test | n_repeats | accuracy_mean | accuracy_max | balanced_accuracy_mean | macro_f1_mean | macro_f1_max |
|---|---:|---:|---:|---:|---:|---:|---:|
| FBA | 60 | 1 | 0.317 | 0.317 | 0.264 | 0.199 | 0.199 |
| light-aware kdFBA | 60 | 5 | 0.430 | 0.433 | 0.365 | 0.336 | 0.342 |
| flux sampling / FCL | 60 | 5 | 0.417 | 0.450 | 0.358 | 0.320 | 0.357 |
| FluxStack | 60 | 5 | 0.603 | 0.617 | 0.587 | 0.584 | 0.602 |

## Interpretation

FBA and light-aware kdFBA are mechanistic baselines. The `flux sampling / FCL` row tests whether supervised learning over flux-sampling features improves the mechanistic signal. `FluxStack` is the final prediction model: original FluxStack (`GNN_mfg + GNN_fcorr + XGBflux`) plus annotation probabilities.

The exploratory 0.650 `Anno2+FSwavg-wavg` result is not used as the manuscript-level FluxStack because its third source was the LA/Anno/FCL ensemble rather than the original GNN/XGBflux FluxStack stream.

## Split161 intuitive grid files

The intuitive held-out grid now uses the agreed split161 result set. The overall score panel uses the five-repeat reporting means; the class-distribution panels use representative `model_seed=1` gene-level calls so each displayed cell has one concrete prediction.

Main files:

- Predictions: `data/figure5_four_class/image/fig4_split161_final_grid_predictions.csv`
- Representative-repeat metrics: `data/figure5_four_class/image/fig4_split161_final_grid_metrics.csv`
- Reporting metrics: `data/figure5_four_class/image/intuitive_prediction_grid_reporting_metrics.csv`
- Grid source: `data/figure5_four_class/image/intuitive_prediction_grid_source.csv`
- Intuitive test grid: `figures/final/intuitive_test_prediction_grid.png`
- Multi-training Prism tables: `data/figure5_four_class/image/prism/split161_multi_training_*`

The old seed42 files remain in the package for traceability but are not the source for the current intuitive grid.
