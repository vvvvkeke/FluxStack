Figure 2 mapped reproduction assets
==================================

Output figure:
- figure2_paper_mapped.png
- figure2_paper_mapped.pdf

Implemented panels:
- a: paper-style ROC/AUC comparison across representative baselines and final stack
- b: essential vs nonessential class-specific accuracy
- c: paper-style sample-level prediction score panel showing gene-wise score consistency and stable misclassification patterns
- d: paper-style XGBoost interpretability with ranked-importance curve and top-feature boxplots across folds
- e: confidence-stratified robustness proxy based on exported uncertainty bins

Not implemented:
- Figure 2f analogue was intentionally omitted per user request.
- Panel e is a Synechocystis proxy, not a literal small-data / sparse-sampling sweep, because no finalized sweep results were exported under final/.

Naive baseline definition:
- The "Naive" method in this mapped figure is not an always-nonessential classifier and not a 0.5-constant predictor.
- It is implemented as a deterministic class-prior baseline separately within each fold.
- For each fold, genes are assigned evenly spaced pseudo-probabilities across the interval (0, 1).
- A fold-specific threshold is then chosen so that the fraction of predicted positives matches the observed positive-class prevalence in that fold.
- This means the Naive baseline preserves only class-prior information and does not use any gene features, graph structure, reaction context, or learned model scores.
- In other words, it is a weak prior-matching baseline designed to provide a nontrivial but feature-free comparison for ROC/AUC and classification metrics.

Data provenance:
- Final stack predictions: /home/huangjiesheng/flux_sampling/Synechocystis sp/final/our_model/our_model_predictions.csv
- Final stack sample predictions: /home/huangjiesheng/flux_sampling/Synechocystis sp/final/our_model/our_model_sample_predictions.csv
- Panel c heatmap source: /home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/panel_c_prediction_heatmap.csv
- Panel c gene score summary: /home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/panel_c_gene_score_summary.csv
- Panel c distribution bins: /home/huangjiesheng/flux_sampling/Synechocystis sp/final/test/panel_c_distribution_bins.csv
- GNN-MFG predictions: /home/huangjiesheng/flux_sampling/Synechocystis sp/final/baselines/baseline_gnn_mfg_predictions.csv
- GNN-Fcorr predictions: /home/huangjiesheng/flux_sampling/Synechocystis sp/final/baselines/baseline_gnn_fcorr_predictions.csv
- FBA summary: /home/huangjiesheng/flux_sampling/Synechocystis sp/final/baselines/baseline_fba_results.csv
- Uncertainty bins: /home/huangjiesheng/flux_sampling/Synechocystis sp/final/our_model/our_model_uncertainty_confidence_bins.csv
- GNN interpretability: /home/huangjiesheng/flux_sampling/Synechocystis sp/interpretability_gnn_global_importance.csv
- XGB interpretability: /home/huangjiesheng/flux_sampling/Synechocystis sp/interpretability_xgb_shap_global.csv
- XGB per-gene SHAP: /home/huangjiesheng/flux_sampling/Synechocystis sp/interpretability_xgb_shap_per_gene.csv

Summary counts:
- Panel a methods: 10
- Panel b rows: 10
- Panel c genes: 33
- Panel d GNN top reactions CSV retained: 12
- Panel d XGB top reactions: 20
- Panel e populated confidence bins: 3
