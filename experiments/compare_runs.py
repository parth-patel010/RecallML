"""Compare two result directories (e.g. a clean rerun against the original run).

Usage: python experiments/compare_runs.py results/raw_run1 results/raw
Timing columns (seconds, speedup, ...) are reported separately because wall-clock time is not deterministic.
Exit code 0 iff every non-timing numeric column matches within --tol.
"""
import argparse
import sys

import numpy as np
import pandas as pd

KEY = ["dataset", "family", "config", "seed", "method"]
TIMING = {"train_seconds", "seconds", "retrain_seconds", "speedup", "sisa_single_shard_seconds", "log_speedup"}

ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--tol", type=float, default=1e-9)
args = ap.parse_args()
A = pd.read_csv(f"{args.a}/main.csv").set_index(KEY).sort_index()
B = pd.read_csv(f"{args.b}/main.csv").set_index(KEY).sort_index()
common = A.index.intersection(B.index)
print(f"rows: {len(A)} vs {len(B)}; common keys: {len(common)}")
A, B = A.loc[common], B.loc[common]
num = [c for c in A.columns if c in B.columns and pd.api.types.is_numeric_dtype(A[c])]
bad, worst = [], {}
for c in num:
    d = np.nanmax(np.abs(A[c].values - B[c].values)) if len(A) else 0.0
    nan_mismatch = int((A[c].isna() != B[c].isna()).sum())
    worst[c] = (d, nan_mismatch)
    if c not in TIMING and (d > args.tol or nan_mismatch):
        bad.append(c)
print("non-timing columns compared:", len([c for c in num if c not in TIMING]))
for c in bad:
    d, n = worst[c]
    nrow = int((np.abs(A[c].values - B[c].values) > args.tol).sum())
    print(f"  DIFF {c}: max |a-b| = {d:.3g} in {nrow} rows; nan mismatches {n}")
for c in sorted(TIMING & set(num)):
    ra = (B[c] / A[c]).replace([np.inf, -np.inf], np.nan)
    print(f"  timing {c}: median ratio rerun/original = {np.nanmedian(ra):.2f}")
print("IDENTICAL (non-timing)" if not bad else f"{len(bad)} columns differ")
sys.exit(0 if not bad else 1)
