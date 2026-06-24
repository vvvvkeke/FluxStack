Figure 2a Prism ROC export files
===============================

Files
-----
1. figure2a_roc_auc_long.csv
   - Long-format ROC table for Prism or manual QC.
   - Columns: method, display, fpr, tpr, mean_auc, se_auc.

2. figure2a_roc_auc_prism_xy_table.csv
   - Wide XY-style ROC table for direct Prism import.
   - Each method has two columns: <method>_fpr and <method>_tpr.
   - Current exported methods: Naive, FBA, SVM, CNN, XGB, MFG-GNN, Fcorr-GNN, Stack.

3. figure2a_roc_auc_summary.csv
   - One row per method with mean AUC, AUC s.e., and companion Accuracy / Precision / Recall / F1 values.

Current panel-a logic
---------------------
- Panel a is a paper-style ROC/AUC comparison.
- Naive baseline is implemented as a deterministic class-prior baseline per fold.
- FBA ROC uses essential_score = 1 - relative_biomass from baseline_ecfba_predictions.csv.
- For non-FBA methods, the Prism ROC table exports the mean interpolated ROC curve across folds.
