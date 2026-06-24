Figure 2e Prism export files
===========================

Files
-----
1. figure2e_confidence_bin_accuracy.csv
   - Source data for panel e.
   - Columns:
     - confidence_bin
     - n
     - accuracy
     - mean_confidence
     - mean_probability
     - mean_entropy
     - bin_label

How to plot in Prism
--------------------
- Use an XY or Column table.
- X axis: bin_label (confidence bin)
- Y axis: accuracy
- If desired, annotate each bar with n to show how many predictions fell into each confidence bin.

Interpretation note
-------------------
- This panel shows accuracy within each confidence bin, not the proportion of samples in each bin.
- Bins below 0.4 are absent from the plotted panel because they exist in the source bin definition but have n = 0.
