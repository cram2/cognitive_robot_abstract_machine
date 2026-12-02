# Causal structure learning benchmark

Every learner runs on the same random datasets, see `datasets.py` and `runner.py`:
Erdős–Rényi graphs over 6, 10 and 15 nodes with 1.5 parents per node on average, 0 to 2
hidden nodes, five mechanisms, 250 to 4,000 rows and ten seeds, without knowledge and
with tiers cut along the true causal order.

- A hidden node is drawn among the nodes with at least two observed children, so it
  confounds something a learner could see.
- Continuous columns are scaled to unit variance before learning; the sortability table
  shows how strongly their unscaled variance and their coefficient of determination still
  follow the causal order.
- Faithfulness cannot be checked on data. It is assumed everywhere, and near violations
  are common in random models (Uhler, Raskutti, Bühlmann and Yu, 2013).
- Results where a learner's assumptions hold and where they do not are reported in
  separate tables; the paired tests use only the former.
- Means and standard deviations are over the finished runs; "finished" counts them.
