"""Deterministic test / pool / forget / retain partitions keyed on stable record IDs.

* test vs. training pool: hash(ID, "split", seed) rank, test_frac of records.
* random forget sets are *nested*: they are prefixes of the pool sorted by
  hash(ID, "forget", seed), so F_small ⊂ F_medium ⊂ F_large.
* clustered ("cohort") forget set: the k nearest pool records (in the
  standardised feature space) of an anchor record chosen by hash(ID, "anchor", seed).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import stable_hash


def hash_rank(ids, salt: str) -> np.ndarray:
    h = np.array([stable_hash(str(i), salt) for i in ids], dtype=np.int64)
    return np.argsort(h, kind="stable")


@dataclass
class Partition:
    pool: np.ndarray      # indices (into the dataset) of the training pool
    test: np.ndarray      # indices of the held-out test set (never trained on)


def train_test_split_ids(ids, seed: int, test_frac: float = 0.25) -> Partition:
    order = hash_rank(ids, f"split-{seed}")
    n_test = int(round(test_frac * len(ids)))
    return Partition(pool=np.sort(order[n_test:]), test=np.sort(order[:n_test]))


def random_forget(ids, pool: np.ndarray, n_forget: int, seed: int) -> np.ndarray:
    """Return indices (into the dataset) of a random forget set of size n_forget (nested in n)."""
    order = hash_rank(ids[pool], f"forget-{seed}")
    return np.sort(pool[order[:n_forget]])


def clustered_forget(ids, pool: np.ndarray, Z_pool: np.ndarray, n_forget: int, seed: int,
                     y_pool=None, task="binary", n_candidates: int = 20):
    """Cohort deletion: an anchor record plus its nearest neighbours in standardised space.

    Among the first `n_candidates` anchors in hash order we pick the one whose
    neighbourhood is least trivial (highest label entropy for binary tasks, highest
    target standard deviation for regression), because a cohort that is entirely one
    class carries no signal about subgroup utility. Deterministic given the seed.
    Returns (forget indices into dataset, anchor vector, radius)."""
    order = hash_rank(ids[pool], f"anchor-{seed}")
    best = None
    for a in order[:n_candidates]:
        d = np.sqrt(((Z_pool - Z_pool[a]) ** 2).sum(1))
        nn = np.argsort(d, kind="stable")[:n_forget]
        if y_pool is None:
            score = 0.0
        elif task == "binary":
            p = float(np.mean(y_pool[nn]))
            score = 0.0 if p in (0.0, 1.0) else -(p * np.log(p) + (1 - p) * np.log(1 - p))
        else:
            score = float(np.std(y_pool[nn]))
        if best is None or score > best[0]:
            best = (score, a, nn, float(d[nn].max()))
        if y_pool is None:
            break
    _, a, nn, radius = best
    return np.sort(pool[nn]), Z_pool[a].copy(), radius


def retain_of(pool: np.ndarray, forget: np.ndarray) -> np.ndarray:
    return np.setdiff1d(pool, forget, assume_unique=True)


# --------------------------------------------------------------------------- Controlled cohort-type study (v0.2.5)
COHORT_PATTERNS = {
    "adult": ["random", "label_skewed", "feature_skewed"],
    "creditcard": ["random", "label_skewed", "feature_skewed"],
    "housing": ["random", "label_skewed", "feature_skewed", "geo_clustered"],
}

FEATURE_SKEW_COL = {
    "adult": "age",
    "creditcard": "Amount",
    "housing": "median_income",
}


def label_skewed_forget(ids, pool: np.ndarray, test: np.ndarray, y: np.ndarray, task: str,
                        n_forget: int, seed: int, target_frac: float = 0.8,
                        max_stratum_frac: float = 0.5):
    """Delete a cohort dominated by a target class (binary: y=1) or top target quartile (regression).

    Caps the dominant-stratum draw at `max_stratum_frac` of available pool records in that stratum
    so the retain set never loses all positive examples (critical for Credit-Card Fraud, where
    y=1 is ~1.97% of the pool), while keeping total |F| == n_forget strictly matched.
    Returns (forget_idx, test_sub_mask, meta)."""
    y_pool = np.asarray(y[pool], float)
    y_test = np.asarray(y[test], float)
    if task == "binary":
        dom_mask = y_pool == 1.0
        sub_mask = y_test == 1.0
        stratum_desc = "y==1"
    else:
        thr = float(np.quantile(y_pool, 0.75))
        dom_mask = y_pool >= thr
        sub_mask = y_test >= thr
        stratum_desc = f"y>=Q75({thr:.3f})"
    dom_pool = pool[dom_mask]
    rest_pool = pool[~dom_mask]
    n_dom = min(int(round(target_frac * n_forget)), int(np.floor(max_stratum_frac * len(dom_pool))))
    n_rest = n_forget - n_dom
    if n_rest > len(rest_pool):
        raise ValueError(f"Insufficient non-dominant records ({len(rest_pool)} < {n_rest})")
    dom_ord = hash_rank(ids[dom_pool], f"lbl-dom-{seed}")
    rest_ord = hash_rank(ids[rest_pool], f"lbl-rest-{seed}")
    F = np.sort(np.concatenate([dom_pool[dom_ord[:n_dom]], rest_pool[rest_ord[:n_rest]]]))
    meta = {"stratum": stratum_desc, "n_dom": int(n_dom), "dom_frac": float(n_dom / n_forget)}
    return F, sub_mask, meta


def feature_skewed_forget(ids, pool: np.ndarray, test: np.ndarray, frame, col: str,
                          n_forget: int, seed: int):
    """Delete the top `n_forget` pool records by numeric feature `col` (hash tie-breaking).

    Test subgroup mask selects held-out records with `col >= min(F[col])`.
    Returns (forget_idx, test_sub_mask, meta)."""
    if col not in frame.columns:
        raise ValueError(f"feature_skewed_forget: column {col!r} not in frame")
    vals_pool = frame[col].iloc[pool].to_numpy(float)
    tie = hash_rank(ids[pool], f"feat-{col}-{seed}")
    tie_rank = np.empty_like(tie)
    tie_rank[tie] = np.arange(len(tie))
    # Sort descending by feature value, ascending by deterministic hash tie-breaker
    order = np.lexsort((tie_rank, -vals_pool))
    chosen = order[:n_forget]
    F = np.sort(pool[chosen])
    thr = float(vals_pool[chosen].min())
    vals_test = frame[col].iloc[test].to_numpy(float)
    sub_mask = vals_test >= thr
    meta = {"feature": col, "threshold": thr}
    return F, sub_mask, meta


def geo_clustered_forget(ids, pool: np.ndarray, test: np.ndarray, frame, n_forget: int, seed: int,
                         lat_col: str = "latitude", lon_col: str = "longitude"):
    """Delete the `n_forget` nearest pool records to a seed-hashed geographic anchor.

    Only valid on datasets with real geographic coordinates (California Housing). Raises
    ValueError if `lat_col` or `lon_col` is missing so geographic attributes are never
    manufactured for non-geographic datasets.
    Returns (forget_idx, test_sub_mask, meta)."""
    if lat_col not in frame.columns or lon_col not in frame.columns:
        raise ValueError(
            f"geo_clustered_forget requires real geographic columns ({lat_col!r}, {lon_col!r}); "
            "do not manufacture geographic features for non-geographic datasets"
        )
    lat_p = frame[lat_col].iloc[pool].to_numpy(float)
    lon_p = frame[lon_col].iloc[pool].to_numpy(float)
    cos_lat = float(np.cos(np.deg2rad(np.mean(lat_p))))
    coords_p = np.column_stack([lat_p, lon_p * cos_lat])
    anchor_idx = int(hash_rank(ids[pool], f"geo-anchor-{seed}")[0])
    anchor = coords_p[anchor_idx]
    d_p = np.sqrt(((coords_p - anchor) ** 2).sum(axis=1))
    nn = np.argsort(d_p, kind="stable")[:n_forget]
    F = np.sort(pool[nn])
    radius = float(d_p[nn].max())
    lat_t = frame[lat_col].iloc[test].to_numpy(float)
    lon_t = frame[lon_col].iloc[test].to_numpy(float)
    coords_t = np.column_stack([lat_t, lon_t * cos_lat])
    d_t = np.sqrt(((coords_t - anchor) ** 2).sum(axis=1))
    sub_mask = d_t <= radius
    meta = {
        "anchor_lat": float(lat_p[anchor_idx]),
        "anchor_lon": float(lon_p[anchor_idx]),
        "radius_deg": radius,
    }
    return F, sub_mask, meta


def select_cohort(ds, pool: np.ndarray, test: np.ndarray, pattern: str, n_forget: int, seed: int):
    """Locked dispatcher for the 4 controlled cohort deletion patterns.

    Returns (forget_idx, test_sub_mask_or_None, meta)."""
    if pattern not in COHORT_PATTERNS.get(ds.name, []):
        raise ValueError(f"Pattern {pattern!r} is not supported for dataset {ds.name!r}")
    if pattern == "random":
        F = random_forget(ds.ids, pool, n_forget, seed)
        return F, None, {"pattern": "random"}
    if pattern == "label_skewed":
        return label_skewed_forget(ds.ids, pool, test, ds.y, ds.task, n_forget, seed)
    if pattern == "feature_skewed":
        return feature_skewed_forget(ds.ids, pool, test, ds.frame, FEATURE_SKEW_COL[ds.name], n_forget, seed)
    if pattern == "geo_clustered":
        return geo_clustered_forget(ds.ids, pool, test, ds.frame, n_forget, seed)
    raise ValueError(f"Unknown pattern: {pattern!r}")
