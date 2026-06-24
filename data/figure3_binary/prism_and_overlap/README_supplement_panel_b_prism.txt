Supplement Panel B Prism export files
===================================

Files
-----
1. supplement_panel_b_biological_groupings_long.csv
   - Full long-format rows for Panel B from the supplement overview source table.
   - Keeps per-gene annotations plus grouping assignments.

2. supplement_panel_b_biological_groupings_prism.csv
   - One row per biology bucket.
   - Columns:
     - likely_module
     - gene_count
     - genes
   - Best for a horizontal bar plot in Prism.

3. supplement_panel_b_biological_groupings_prism_wide.csv
   - One-row wide table with one column per biology bucket and the value equal to gene_count.
   - Useful if you want a simple column/bar import workflow in Prism.

How to use in Prism
-------------------
- For the cleanest recreation of Panel B, use `supplement_panel_b_biological_groupings_prism.csv`.
- X (or bar value): gene_count
- Category labels: likely_module
- You can add the `genes` text manually as annotations beside the bars if desired.
