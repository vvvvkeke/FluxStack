Supplement Panel C Prism export files
===================================

Files
-----
1. supplement_panel_c_mechanism_map_long.csv
   - Full long-format rows for Panel C from the supplement overview source table.

2. supplement_panel_c_mechanism_map_prism.csv
   - Compact point table with the final plotting Y coordinate already filled.
   - Columns include:
     - gene_id
     - mean_prediction_score
     - pool_l2_compression_fold
     - neg_log10_prob_std
     - std_probability
     - mechanism_y
     - y_source
     - predicted_side
     - mechanism_consensus
     - confidence_class
     - suspected_cause
     - likely_module
     - evidence_tier
     - reviewer_note
   - IMPORTANT: `mechanism_y` is the actual Y-axis to use in Prism.
   - Fallback logic used here:
     1. pool_l2_compression_fold, if present
     2. neg_log10_prob_std, if present
     3. derived -log10(std_probability), if neither upstream mechanism field was present

3. supplement_panel_c_mechanism_map_prism_xy.csv
   - Prism-ready XY table split by visual groups.
   - Columns:
     - gene_id
     - x_mean_prediction_score
     - y_diffuse_cancel_red_square
     - y_other_red_circle
     - y_other_green_circle
     - y_source
   - Use this file to recreate the color/shape-separated scatter directly in Prism.

How to use in Prism
-------------------
- XY table.
- X axis: x_mean_prediction_score
- Y series:
  - y_diffuse_cancel_red_square
  - y_other_red_circle
  - y_other_green_circle
- Use gene_id as row titles / point labels.
- Set Y axis to log10 if you want a Prism rendering close to the supplement figure.

Figure note
-----------
- The supplement figure uses a compact main view plus an inset for the two highest-compression genes.
- The exported `mechanism_y` column resolves the missing-value issue by applying the plotting fallback hierarchy above.
