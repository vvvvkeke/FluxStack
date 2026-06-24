Figure 2d Prism export files
===========================

Files
-----
1. figure2d_top_curve_long.csv
   - Source data for the upper panel d ranked XGBoost importance curve.
   - Columns include: rank, reaction_id, reaction_name, mean_abs_shap, std_abs_shap.
   - For Prism line/scatter plotting, use rank as X and mean_abs_shap as Y.
   - The plotted panel intentionally uses the top 40 ranked reactions to show the head-heavy drop-off without compressing the low-importance tail.

2. figure2d_top_curve_prism_xy_table.csv
   - Prism-friendly wide/XY-style table for the upper panel d.
   - Columns: rank, mean_abs_shap, std_abs_shap, reaction_id, reaction_name.
   - Recommended Prism use: XY table with rank as X and mean_abs_shap as Y.

3. figure2d_pathway_boxplot_long.csv
   - Long-format source data for the lower panel d pathway-grouped boxplots.
   - Columns include: fold, reaction_id, reaction_name, pathway, mean_abs_shap, rank.
   - Use pathway as the grouping variable and mean_abs_shap as the Y value.
   - This table corresponds to the top 20 XGBoost reactions grouped by pathway across folds.

4. figure2d_pathway_boxplot_prism_wide.csv
   - Prism-friendly wide table for the lower panel d.
   - Each column is one pathway category and each row is one fold-level reaction value assigned to that category.
   - Recommended Prism use: Column table or grouped boxplot using each pathway column as one group.

Interpretation note
-------------------
- The top panel truncates the ranked XGBoost importance curve to the top 40 reactions as a visualization choice, not as a biological cutoff.
- This choice is meant to preserve the steep drop-off among the highest-weight reactions while keeping the plot readable in a paper-style panel.
- The lower panel then focuses on the top 20 reactions and asks whether those strongest signals concentrate in specific pathway categories.
