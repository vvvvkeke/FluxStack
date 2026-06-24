Figure 2c Prism export files
===========================

Files
-----
1. figure2c_rank_probability_long.csv
   - Full long-format table for the current Figure 2c ranked prediction-score plot.
   - One row per gene.
   - Use when you want full control inside Prism.

2. figure2c_prism_xy_table.csv
   - Prism-friendly wide XY-style table.
   - Contains separate column groups for:
     - true_essential
     - true_nonessential
     - misclassified
   - For each group, exported columns are:
     rank, score, min, max, gene_id, correctness

3. figure2c_misclassified_labels.csv
   - Only the genes that should be labeled as misclassified outliers.

Current plotting logic
----------------------
- Genes are globally sorted by mean_prediction_score ascending.
- X-axis = rank.
- Y-axis = mean_prediction_score.
- Error bars = min_prediction_score to max_prediction_score.
- Threshold = 0.5.
- Background regions:
  - y >= 0.5: Predicted essential
  - y < 0.5: Predicted nonessential
