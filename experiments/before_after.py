"""Per-cell before/after comparison of two raw result dirs (seed means) for the RecallSynth methods.

Usage: python experiments/before_after.py results/raw_prev results/raw out.csv
Columns: dataset, family, config, method, metric, before, after, delta (metric means over common seeds).
"""
import sys

import numpy as np
import pandas as pd

a, b, out = sys.argv[1:4]
K = ["dataset", "family", "config", "method"]
A, B = (pd.read_csv(f"{p}/main.csv") for p in (a, b))
for d in (A, B):
    d["util"] = np.where(d.task == "binary", 100 * d.test_acc, 100 * d.test_r2)
    d["cohort_sub"] = np.where(d.task == "binary", 100 * d.sub_acc, d.sub_rmse)
M = ["util", "mia_lira_auc", "mia_loss_auc", "cohort_sub", "test_agree_ref"]
ma = A.groupby(K)[M].mean()
mb = B.groupby(K)[M].mean()
rows = []
for k in ma.index.intersection(mb.index):
    if not k[3].startswith("rs_"):
        continue
    for m in M:
        x, y = ma.loc[k, m], mb.loc[k, m]
        if np.isfinite(x) and np.isfinite(y):
            rows.append(dict(zip(K, k)) | dict(metric=m, before=x, after=y, delta=y - x))
R = pd.DataFrame(rows)
R.to_csv(out, index=False)
print(len(R), "rows")
