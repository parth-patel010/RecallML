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
