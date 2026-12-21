"""Unit tests for the v0.2.5 controlled cohort study and tilt-strength ablation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recallml import cohort_stats as CS
from recallml import data as D
from recallml import splits as S
from recallml import synth as SY


@pytest.mark.parametrize("dname", ["adult", "creditcard", "housing"])
def test_matched_cohort_sizes_and_determinism(dname):
    ds = D.load(dname)
    part = S.train_test_split_ids(ds.ids, seed=0, test_frac=0.25)
    n_f = int(round(0.05 * len(part.pool)))
    for pat in S.COHORT_PATTERNS[dname]:
        F1, m1, _ = S.select_cohort(ds, part.pool, part.test, pat, n_f, seed=0)
        F2, m2, _ = S.select_cohort(ds, part.pool, part.test, pat, n_f, seed=0)
        assert len(F1) == n_f, f"{dname}/{pat}: expected {n_f}, got {len(F1)}"
        assert len(np.unique(F1)) == n_f
        assert np.array_equal(F1, F2), "Cohort selection must be deterministic"
        assert np.all(np.isin(F1, part.pool)), "Forget indices must lie in pool"
        assert not np.any(np.isin(F1, part.test)), "Forget indices must never touch test"
        if m1 is not None:
            assert np.array_equal(m1, m2)
            assert len(m1) == len(part.test)


def test_no_manufactured_geo_features():
    for dname in ["adult", "creditcard"]:
        assert "geo_clustered" not in S.COHORT_PATTERNS[dname]
        ds = D.load(dname)
        part = S.train_test_split_ids(ds.ids, seed=0, test_frac=0.25)
        with pytest.raises(ValueError):
            S.select_cohort(ds, part.pool, part.test, "geo_clustered", 100, seed=0)
        with pytest.raises(ValueError):
            S.geo_clustered_forget(ds.ids, part.pool, part.test, ds.frame, 100, seed=0)
    # Housing DOES have real latitude/longitude
    ds_h = D.load("housing")
    assert "geo_clustered" in S.COHORT_PATTERNS["housing"]
    part = S.train_test_split_ids(ds_h.ids, seed=0, test_frac=0.25)
    F, sub_mask, meta = S.select_cohort(ds_h, part.pool, part.test, "geo_clustered", 500, seed=0)
    assert len(F) == 500
    assert sub_mask is not None and int(sub_mask.sum()) >= 20
    assert "anchor_lat" in meta and "anchor_lon" in meta


def test_label_skewed_enrichment_and_retain_safety():
    # Adult: 80% y=1
    ds_a = D.load("adult")
    part = S.train_test_split_ids(ds_a.ids, seed=0, test_frac=0.25)
    n_f = int(round(0.05 * len(part.pool)))
    F, _, meta = S.select_cohort(ds_a, part.pool, part.test, "label_skewed", n_f, seed=0)
    assert abs(ds_a.y[F].mean() - 0.8) < 0.01
    # Credit-Card: capped at 50% of pool frauds so retain keeps ~half of frauds
    ds_c = D.load("creditcard")
    part_c = S.train_test_split_ids(ds_c.ids, seed=0, test_frac=0.25)
    n_fc = int(round(0.05 * len(part_c.pool)))
    Fc, _, _ = S.select_cohort(ds_c, part_c.pool, part_c.test, "label_skewed", n_fc, seed=0)
    Rc = S.retain_of(part_c.pool, Fc)
    assert ds_c.y[Fc].sum() >= 100, "Must delete substantial fraud cohort"
    assert ds_c.y[Rc].sum() >= 100, "Must retain enough frauds for binary training/copula"
    assert ds_c.y[Fc].mean() > 5.0 * ds_c.y[part_c.pool].mean()


def test_tilt_strength_zero_equals_untilted_copula():
    rng = np.random.default_rng(42)
    Phi = rng.normal(size=(200, 5))
    target = np.ones(5) * 2.0
    w0 = SY.tilt_weights(Phi, target, gamma=0.1, tilt_strength=0.0)
    assert np.allclose(w0, np.full(200, 1.0 / 200.0))
    with pytest.raises(ValueError):
        SY.tilt_weights(Phi, target, gamma=0.1, tilt_strength=-0.5)

    # Full cmr_replacement equivalence: tilt_strength=0, use_forget_counts=False == copula.sample
    n = 400
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    y = (df["x1"].to_numpy() > 0).astype(float)
    art = SY.CMRArtifacts(df, y, "binary", ["x1", "x2"], [], 0.95, rng=np.random.default_rng(1))
    f_cop, y_cop = art.copula.sample(50, np.random.default_rng(99))
    f_cmr0, y_cmr0 = SY.cmr_replacement(
        art, None, None, 50, None, 1e-5, 20, 0.1, np.random.default_rng(99),
        tilt_strength=0.0, use_forget_counts=False,
    )
    pd.testing.assert_frame_equal(f_cop.reset_index(drop=True), f_cmr0.reset_index(drop=True))
    assert np.array_equal(np.asarray(y_cop, float), y_cmr0)


def test_tilt_strength_monotonic_concentration():
    rng = np.random.default_rng(7)
    Phi = rng.normal(size=(500, 4))
    target = np.array([1.5, -1.0, 0.8, 0.0])
    w0 = SY.tilt_weights(Phi, target, gamma=0.1, tilt_strength=0.0)
    w05 = SY.tilt_weights(Phi, target, gamma=0.1, tilt_strength=0.5)
    w1 = SY.tilt_weights(Phi, target, gamma=0.1, tilt_strength=1.0)
    w2 = SY.tilt_weights(Phi, target, gamma=0.1, tilt_strength=2.0)
    # Effective sample size 1 / sum(w^2) decreases monotonically with tilt_strength
    ess = [1.0 / float(np.sum(w ** 2)) for w in (w0, w05, w1, w2)]
    assert ess[0] > ess[1] > ess[2] > ess[3]


def test_paired_stats_and_holm_bonferroni():
    # Known positive shift across 20 seeds
    rng = np.random.default_rng(123)
    d = rng.normal(loc=1.5, scale=0.5, size=20)
    s = CS.paired_summary(d, n_boot=2000, seed=1)
    assert s["n"] == 20
    assert s["ci95_lo"] < s["mean"] < s["ci95_hi"]
    assert s["boot_ci95_lo"] < s["mean"] < s["boot_ci95_hi"]
    assert s["cohens_d"] > 1.5
    assert s["p_ttest"] < 1e-5
    assert s["p_wilcoxon"] < 1e-4
    assert s["mde80"] > 0

    # Zero-variance zero difference
    z = CS.paired_summary(np.zeros(10))
    assert z["mean"] == 0.0 and z["cohens_d"] == 0.0 and z["p_ttest"] == 1.0

    # Holm-Bonferroni known values
    adj = CS.holm_bonferroni([0.001, 0.04, 0.02, 0.5, np.nan])
    # m = 4 valid p-values: sorted 0.001*4=0.004, 0.02*3=0.06, 0.04*2=0.08, 0.5*1=0.5
    assert np.allclose(adj[:4], [0.004, 0.08, 0.06, 0.5])
    assert np.isnan(adj[4])
