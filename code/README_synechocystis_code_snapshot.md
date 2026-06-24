# FluxStack Synechocystis Reproduction Archive

This archive treats `FluxStack` as the project root. Run all commands below from the root of the archive, and keep paths relative to that root.

The README is intentionally focused on the manuscript-facing reproduction workflow: classification result tables, Figure 2 classification/explanation panels, Figure 3 CRISPRi and light-aware kdFBA heatmaps with their comparison Sankey, Figure 4 Hybrid four-class CRISPRi/model panels, and Figure 6 light/dark dFBA changes. General model-architecture drawing scripts and other exploratory plotting scripts are archived under `code/` for traceability but are not listed as primary entry points here.

## Environment

The current results were validated with Python 3.11 in a conda environment named `fluxstack`. To create an equivalent portable environment:

```bash
conda create -n fluxstack python=3.11 -y
conda activate fluxstack
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 -r code/requirements_synechocystis_fluxstack.txt
```

The CUDA 11.8 PyTorch wheel is pinned because that was the validated setup. The reproduction scripts below mainly aggregate tables and draw figures, so a CPU PyTorch build can also be used if the rest of the package versions are kept aligned.

COBRApy workflows use the GLPK solver through `swiglpk`. XGBoost uses histogram tree construction and does not require a GPU.

## Directory Layout

- `code/reproduce/`: short, relative-path entry scripts for reproducing the packaged manuscript tables and figures.
- `code/requirements_synechocystis_fluxstack.txt`: validated Python package list.
- `code/synechocystis_binary/`: archived binary FluxStack and baseline code.
- `code/synechocystis_hybrid_labels/`: archived Hybrid CRISPRi label construction and Supplementary Table S2 export code.
- `code/synechocystis_hybrid_four_class/`: archived Hybrid four-class sampling, baseline, and FluxStack training/evaluation code.
- `code/plotting/synechocystis_hybrid/`: archived figure-source plotting scripts.
- `data/figure3_binary/`: packaged binary classification metrics, fold tables, interpretation tables, and explanation panels used by Figure 2 reproduction.
- `data/hybrid_crispri/`: Hybrid CRISPRi labels, heatmap source tables, Supplementary Table S2, light-aware kdFBA heatmap data, and kdFBA-vs-CRISPRi comparison data.
- `data/hybrid_four_class/`: Hybrid four-class FBA, light-aware kdFBA, no-EC FCL, and FluxStack result tables plus confusion-matrix source data.
- `data/figure6_diel_dfba/`: light/dark dFBA source tables.
- `data/external_experimental/`: raw or downloaded CRISPRi files used to construct Hybrid Synechocystis labels.
- `data/source_data/`: processed source tables and the data-provenance workbook for the broader binary benchmark archive.
- `figures/reproduced/`: output directory created by the reproduction scripts.

## Reproduction Commands

Run these commands from the `FluxStack` root.

### Classification Result Tables

```bash
python code/reproduce/reproduce_classification_results.py
```

Output:

- `figures/reproduced/classification_results_summary.csv`

This collects the packaged binary classification metrics and the Hybrid four-class fold-level results, including FBA direct, light-aware kdFBA direct, no-EC FCL, and FluxStack where available.

For GraphPad Prism or other downstream plotting, the primary fold-level Hybrid table is:

- `data/hybrid_four_class/results/hybrid_seed42_direct_fba_kdfba_fcl_fluxstack_fold_values_long.csv`

### Figure 2: Binary Metrics And Explanation Panels

```bash
python code/reproduce/reproduce_figure2_binary_metrics.py
```

Outputs:

- `figures/reproduced/figure2_binary_metrics.png`
- `figures/reproduced/figure2_binary_metrics.pdf`
- selected copied explanation panels prefixed with `figure2_`

The script uses `data/figure3_binary/panel_tables/` for classification metrics and `data/figure3_binary/misclassification_explained/` for the packaged explanation images.

### Figure 3: CRISPRi Heatmap, light-aware kdFBA Heatmap, And Sankey

```bash
python code/reproduce/reproduce_figure3_crispri_kdfba_sankey.py
```

Outputs:

- `figures/reproduced/figure3_crispri_kdfba_sankey.png`
- `figures/reproduced/figure3_crispri_kdfba_sankey.pdf`

The script uses:

- `data/hybrid_crispri/fig3b_crispri_validation_hybrid_with_amb_row_order.csv`
- `data/hybrid_crispri/fig3b_light_aware_kdfba_heatmap.csv`
- `data/hybrid_crispri/fig3b_prediction_vs_validation_hybrid.csv`

AMB genes are retained in the CRISPRi validation heatmap and Supplementary Table S2, but they are excluded from the four-class model-evaluation subset.

### Figure 4: Hybrid Four-Class Visualization, Metrics, And Confusion Matrix

```bash
python code/reproduce/reproduce_figure4_hybrid_four_class.py
```

Outputs:

- `figures/reproduced/figure4_hybrid_four_class_summary.png`
- `figures/reproduced/figure4_hybrid_four_class_summary.pdf`

The script uses the Hybrid CRISPRi class-count table, the packaged k-fold metric table, and the out-of-fold confusion-matrix long table. The final four-class FluxStack model is:

```text
GNN_mfg + GNN_fcorr + XGB_flux
```

Annotation features are not used in this final Hybrid four-class model.

### Figure 6: Light/Dark dFBA Changes

```bash
python code/reproduce/reproduce_figure6_light_dark_dfba.py
```

Outputs:

- `figures/reproduced/figure6_light_dark_dfba.png`
- `figures/reproduced/figure6_light_dark_dfba.pdf`

The script uses `data/figure6_diel_dfba/` tables for endpoint ratios, day/night gains, four-class time courses, and gene-level dFBA factors.

## Hybrid Label And Model Notes

The Hybrid CRISPRi label set combines two Synechocystis CRISPRi evidence sources to increase metabolic-network coverage without averaging raw fitness values across studies. When available, 2023 HC/LL and HC/HL CRISPRi evidence is used. Yao 2020 L100 and L300 evidence expands coverage for metabolic genes without paired 2023 LL/HL evidence. Each gene is assigned from one evidence source, and the source label is retained in the packaged tables.

The threshold logic is applied uniformly to both sources. Severe defects, borderline/moderate defects, and above-defect-range states are converted into LIE, LLE, HLE, LINE, or AMB labels. AMB is kept for visualization and traceability but excluded from the four-class model-evaluation target set.

FBA direct predictions are limited to light-independent essential-like or non-defective classes. light-aware kdFBA direct predictions use condition-specific knockdown response profiles, so they can produce light-dependent classes. No-EC FCL and FluxStack are evaluated from the packaged fold-level result tables.

## Literature Data Sources

The four literature data sources documented for this archive are:

1. Miao et al. (2023), The Plant Cell, Supplemental Data Set 2: CRISPR interference screens in Synechocystis PCC 6803. Packaged under `data/external_experimental/miao2023_crispri/` and used for the 2023 LL/HL component of the Hybrid labels.
2. Yao et al. (2020), Nature Communications, "Pooled CRISPRi screening of the cyanobacterium Synechocystis sp. PCC 6803 for enhanced industrial phenotypes." Packaged under `data/external_experimental/yao2020_pooled_crispri/` and used to expand Hybrid Synechocystis metabolic-gene coverage.
3. Cui et al. (2018), Nature Communications, "A CRISPRi screen in E. coli reveals sequence-specific toxicity of dCas9." Documented in `data/source_data/Supplementary Material 1 dataset information.xlsx` as part of the broader binary CRISPRi benchmark provenance.
4. Hawkins et al. (2020), Cell Systems, "Mismatch-CRISPRi reveals the co-varying expression-fitness relationships of essential genes in Escherichia coli and Bacillus subtilis." Documented in `data/source_data/Supplementary Material 1 dataset information.xlsx` as part of the broader binary CRISPRi benchmark provenance.

The source workbook may contain additional auxiliary dataset notes from earlier benchmarking work; the four sources above are the ones called out for this packaged Synechocystis FluxStack reproduction archive.
