import numpy as np

from recallml import splits as S
from recallml.data import _hash_subsample, stable_hash


def test_stable_hash_is_deterministic():
    assert stable_hash("adult-train-000001", "x") == stable_hash("adult-train-000001", "x")
    assert stable_hash("adult-train-000001", "x") != stable_hash("adult-train-000002", "x")


def test_split_determinism_and_disjointness(toy):
    _, _, ids = toy
    a = S.train_test_split_ids(ids, seed=3)
    b = S.train_test_split_ids(ids, seed=3)
    c = S.train_test_split_ids(ids, seed=4)
    assert np.array_equal(a.pool, b.pool) and np.array_equal(a.test, b.test)
    assert not np.array_equal(a.test, c.test)
    assert len(np.intersect1d(a.pool, a.test)) == 0
    assert len(a.pool) + len(a.test) == len(ids)


def test_split_depends_only_on_ids_not_order(toy):
    _, _, ids = toy
    perm = np.random.default_rng(1).permutation(len(ids))
    a = S.train_test_split_ids(ids, seed=0)
    b = S.train_test_split_ids(ids[perm], seed=0)
    assert set(ids[a.test]) == set(ids[perm][b.test])


def test_forget_retain_partition(toy):
    _, _, ids = toy
    p = S.train_test_split_ids(ids, seed=0)
    for n in (5, 20, 100):
        F = S.random_forget(ids, p.pool, n, seed=0)
        R = S.retain_of(p.pool, F)
        assert len(F) == n
        assert len(np.intersect1d(F, R)) == 0
        assert len(np.intersect1d(F, p.test)) == 0
        assert np.array_equal(np.sort(np.concatenate([F, R])), np.sort(p.pool))


def test_forget_sets_are_nested_and_deterministic(toy):
    _, _, ids = toy
    p = S.train_test_split_ids(ids, seed=0)
    small = S.random_forget(ids, p.pool, 10, seed=0)
    large = S.random_forget(ids, p.pool, 50, seed=0)
    assert set(small) <= set(large)
    assert np.array_equal(small, S.random_forget(ids, p.pool, 10, seed=0))


def test_clustered_forget(toy):
    frame, y, ids = toy
    p = S.train_test_split_ids(ids, seed=0)
    Z = frame[["x0", "x1", "x2", "x3"]].to_numpy()[p.pool]
    F, anchor, r = S.clustered_forget(ids, p.pool, Z, 30, seed=0, y_pool=y[p.pool].astype(float))
    F2, _, _ = S.clustered_forget(ids, p.pool, Z, 30, seed=0, y_pool=y[p.pool].astype(float))
    assert len(F) == 30 and np.array_equal(F, F2)
    assert set(F) <= set(p.pool)
    pos = np.searchsorted(p.pool, F)
    d = np.sqrt(((Z[pos] - anchor) ** 2).sum(1))
    assert d.max() <= r + 1e-12


def test_hash_subsample_deterministic(toy):
    _, _, ids = toy
    a = _hash_subsample(ids, 100, "s")
    b = _hash_subsample(ids, 100, "s")
    assert np.array_equal(a, b) and len(np.unique(a)) == 100


import os
import pytest
from recallml import data as D


@pytest.mark.skipif(not os.path.exists(os.path.join(D.DATA_DIR, "adult.data")), reason="data not downloaded")
def test_real_dataset_ids_stable_and_unique():
    a, b = D.load_adult(), D.load_adult()
    assert np.array_equal(a.ids, b.ids) and len(np.unique(a.ids)) == len(a.ids) == 20000
    h = D.load_housing()
    assert len(h.ids) == 20640 and len(np.unique(h.ids)) == 20640
