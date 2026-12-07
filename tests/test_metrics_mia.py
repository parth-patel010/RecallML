import numpy as np

from recallml import metrics as M
from recallml import mia as A


def test_ece_perfectly_calibrated_is_small():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 200000)
    y = (rng.random(len(p)) < p).astype(int)
    assert M.ece(p, y) < 0.01


def test_ece_overconfident():
    p = np.full(1000, 0.99)
    y = np.r_[np.ones(500), np.zeros(500)].astype(int)
    assert abs(M.ece(p, y) - 0.49) < 1e-9


def test_utility_and_reference_distance():
    y = np.array([0, 1, 1, 0])
    s = np.array([0.2, 0.8, 0.4, 0.1])
    u = M.utility("binary", s, y, "t")
    assert u["t_acc"] == 0.75
    r = M.reference_distance("binary", s, s, "t")
    assert r["t_agree_ref"] == 1.0 and r["t_absdiff_ref"] == 0.0
    ur = M.utility("regression", np.array([1.0, 2.0]), np.array([1.0, 2.0]), "t")
    assert ur["t_rmse"] == 0.0 and ur["t_r2"] == 1.0


def test_auc_and_tpr():
    assert M.auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert M.auc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 0.0
    rng = np.random.default_rng(0)
    a = M.auc(rng.normal(size=5000), rng.normal(size=5000))
    assert abs(a - 0.5) < 0.03
    assert M.tpr_at_fpr(np.full(10, 5.0), rng.normal(size=1000), 0.05) == 1.0


def test_loss_attack_detects_memorisation():
    y = np.ones(200)
    members = np.full(200, 0.99)     # confident on members
    nonmembers = np.full(200, 0.6)
    r = A.loss_attack("binary", members, y, nonmembers, y)
    assert r["mia_loss_auc"] == 1.0


def test_offline_lira():
    rng = np.random.default_rng(0)
    K, N = 8, 400
    base = rng.normal(0, 1, N)                     # per-example OUT mean
    shadow = base + rng.normal(0, 0.1, (K, N))
    lira = A.OfflineLiRA(shadow)
    members = np.arange(200)
    target_phi = base.copy()
    target_phi[members] += 1.0                     # members get a confidence boost
    r = lira.attack(target_phi[members], members, target_phi[200:], np.arange(200, N))
    assert r["mia_lira_auc"] > 0.95
    # no boost -> chance level
    r0 = lira.attack(base[members], members, base[200:], np.arange(200, N))
    assert abs(r0["mia_lira_auc"] - 0.5) < 0.1


def test_phi_monotone_in_confidence():
    y = np.ones(3)
    ph = A.phi("binary", np.array([0.2, 0.5, 0.9]), y)
    assert np.all(np.diff(ph) > 0)
    assert abs(ph[1]) < 1e-9
