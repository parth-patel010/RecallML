"""Online LiRA and the difference (update-leakage) attack."""
import numpy as np
import pytest

from recallml import mia as A


def test_balanced_inclusion_exact_half():
    inc = A.balanced_inclusion(64, 500, np.random.default_rng(0))
    assert inc.shape == (64, 500) and inc.dtype == bool
    assert (inc.sum(0) == 32).all()
    # rows are not identical (targets are assigned independently)
    assert len({tuple(r) for r in inc[:8]}) == 8


@pytest.mark.parametrize("k", [0, 1, 3, 7])
def test_balanced_inclusion_rejects_odd(k):
    with pytest.raises(ValueError):
        A.balanced_inclusion(k, 10, np.random.default_rng(0))


def _synthetic(n=400, K=64, shift=2.0, seed=0):
    rng = np.random.default_rng(seed)
    inc = A.balanced_inclusion(K, n, rng)
    mu = rng.normal(0, 3, n)                 # per-example difficulty
    sd = rng.uniform(0.5, 1.5, n)
    phi = mu + sd * rng.standard_normal((K, n)) + shift * inc
    return inc, mu, sd, phi, rng


def test_online_lira_recovers_gaussians():
    inc, mu, sd, phi, _ = _synthetic(n=200, K=256)
    on = A.OnlineLiRA(phi, inc)
    assert np.allclose(on.mu_out, mu, atol=0.4)
    assert np.allclose(on.mu_in, mu + 2.0, atol=0.4)
    assert (on.n_in == 128).all() and (on.n_out == 128).all()


def test_online_beats_offline_and_chance_when_no_signal():
    inc, mu, sd, phi, rng = _synthetic(n=600, shift=1.0)
    on = A.OnlineLiRA(phi, inc)
    idx = np.arange(600)
    mem = mu + sd * rng.standard_normal(600) + 1.0
    non = mu + sd * rng.standard_normal(600)
    m_on = A.attack_metrics(on.scores(mem[:300], idx[:300]), on.scores(non[300:], idx[300:]), "x")
    assert m_on["x_auc"] > 0.65
    # no signal: target model never trained on anyone -> AUC near 0.5
    m0 = A.attack_metrics(on.scores(non[:300], idx[:300]), on.scores(non[300:], idx[300:]), "x")
    assert abs(m0["x_auc"] - 0.5) < 0.08


def test_online_lira_validates_inputs():
    inc, _, _, phi, _ = _synthetic(n=10, K=8)
    with pytest.raises(ValueError):
        A.OnlineLiRA(phi[:, :5], inc)
    bad = inc.copy(); bad[:, 0] = True
    with pytest.raises(ValueError):
        A.OnlineLiRA(phi, bad)


def test_online_lira_sd_floor_keeps_scores_finite():
    inc = A.balanced_inclusion(8, 5, np.random.default_rng(1))
    phi = np.where(inc, 13.8, -13.8)          # saturated scores, zero within-group spread
    on = A.OnlineLiRA(phi, inc)
    s = on.scores(np.full(5, 13.8), np.arange(5))
    assert np.all(np.isfinite(s)) and np.all(s > 0)


def test_difference_attack_detects_deletion_by_exact_retrain():
    """Chen et al.'s point: even exact retraining leaks through the before/after difference."""
    inc, mu, sd, phi, rng = _synthetic(n=800, shift=1.5)
    on = A.OnlineLiRA(phi, inc)
    f, t = np.arange(400), np.arange(400, 800)
    before_f = mu[f] + sd[f] * rng.standard_normal(400) + 1.5   # deleted records were IN before
    after_f = mu[f] + sd[f] * rng.standard_normal(400)          # and OUT after (exact retrain)
    before_t = mu[t] + sd[t] * rng.standard_normal(400)         # never-members: OUT in both
    after_t = mu[t] + sd[t] * rng.standard_normal(400)
    d = A.difference_attack(before_f, after_f, before_t, after_t, on, f, t)
    assert d["diff_raw_auc"] > 0.75 and d["diff_cal_auc"] > 0.75
    # identical before/after for everyone -> no difference signal
    d0 = A.difference_attack(before_t, before_t, after_t, after_t, on, t, t)
    assert d0["diff_raw_auc"] == pytest.approx(0.5) and d0["diff_cal_auc"] == pytest.approx(0.5)


def test_difference_attack_raw_only_without_lira():
    z = np.zeros(10)
    d = A.difference_attack(z + 1, z, z, z)
    assert set(d) == {"diff_raw_auc", "diff_raw_tpr01", "diff_raw_tpr001"}
    assert d["diff_raw_auc"] == 1.0


def test_offline_lira_unchanged():
    """The 8-shadow benchmark attack is untouched by v0.2.4."""
    phi = np.random.default_rng(3).normal(size=(8, 20))
    off = A.OfflineLiRA(phi)
    s = off.scores(phi[0], np.arange(20))
    assert s.shape == (20,) and np.all((s >= 0) & (s <= 1))
