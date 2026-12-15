"""Repeated-request accounting, the budget ledger and the hardened discrete Gaussian sampler.

Accounting values are checked against independent closed forms (mpmath); the sampler against its
exact pmf (chi-square) and moments; the ledger against its refusal / flag / persistence contract;
the hardened release against the integer sensitivity bound on random adjacent pairs."""
import json
import math
import random
from fractions import Fraction

import mpmath as mp
import numpy as np
import pytest
from scipy import stats

from recallml import accounting as AC
from recallml import dgauss as DG
from recallml import synth as SY


# ----------------------------------------------------------------------------- accounting
@pytest.mark.parametrize("eps", [0.25, 1.0, 4.0])
def test_request_mu_matches_joint_analysis(eps):
    assert AC.cmr_request_mu(eps, 1e-5) == pytest.approx(SY.cmr_joint_mu(eps, 1e-5), rel=1e-12)
    assert AC.gdp_epsilon(AC.cmr_request_mu(eps, 1e-5), 1e-5) == pytest.approx(SY.cmr_joint_epsilon(eps, 1e-5), abs=1e-8)


@pytest.mark.parametrize("mu,eps", [(0.25, 0.5), (1.0, 2.0), (2.5, 5.0)])
def test_gdp_delta_vs_mpmath(mu, eps):
    mp.mp.dps = 40
    m, e = mp.mpf(mu), mp.mpf(eps)
    ref = mp.ncdf(-e / m + m / 2) - mp.e ** e * mp.ncdf(-e / m - m / 2)
    assert AC.gdp_delta(mu, eps) == pytest.approx(float(ref), rel=1e-7)


def test_gdp_composition_is_sqrt_sum():
    # k identical Gaussian mechanisms == one with sqrt(k) mu (Dong-Roth-Su); our lifetime column uses it
    r = AC.lifetime_epsilons(4, 1.0, 1e-5, 1e-5)
    assert r["gdp_exact_eps"] == pytest.approx(AC.gdp_epsilon(2 * AC.cmr_request_mu(1.0, 1e-5), 1e-5))


def test_zcdp_conversions_ordering_and_known_value():
    for rho in [1e-3, 0.03, 0.5, 3.0]:
        e_cks, e_bs = AC.zcdp_epsilon_cks(rho, 1e-5), AC.zcdp_epsilon_bs(rho, 1e-5)
        assert e_cks <= e_bs + 1e-9                     # CKS Cor 13 is never worse than Bun-Steinke
        assert AC.zcdp_delta_cks(rho, e_cks) == pytest.approx(1e-5, rel=1e-4)
    # a Gaussian's exact curve (mu = sqrt(2 rho)) must not be beaten by a zCDP conversion
    for rho in [0.01, 0.3, 2.0]:
        assert AC.gdp_epsilon(math.sqrt(2 * rho), 1e-5) <= AC.zcdp_epsilon_cks(rho, 1e-5) + 1e-9


def test_cks_delta_vs_mpmath_grid():
    mp.mp.dps = 30
    rho, eps = mp.mpf("0.3"), mp.mpf("3.0")
    f = lambda a: mp.e ** ((a - 1) * (a * rho - eps)) / (a - 1) * (1 - 1 / a) ** a
    ref = min(f(mp.mpf(1) + mp.mpf(i) / 200) for i in range(1, 6000))
    assert AC.zcdp_delta_cks(0.3, 3.0) == pytest.approx(float(ref), rel=1e-3)
    assert AC.zcdp_delta_cks(0.3, 3.0) <= float(ref) * (1 + 1e-6)


def test_advanced_composition_formula():
    e, d = AC.advanced_composition(10, 0.1, 1e-6, 1e-5)
    assert e == pytest.approx(math.sqrt(20 * math.log(1e5)) * 0.1 + 10 * 0.1 * math.expm1(0.1))
    assert d == pytest.approx(10 * 1e-6 + 1e-5)


def test_lifetime_monotone_in_k():
    prev = None
    for k in [1, 2, 5, 10, 50]:
        r = AC.lifetime_epsilons(k, 1.0, 1e-5, 1e-5)
        assert r["gdp_exact_eps"] <= r["zcdp_cks_eps"] <= r["zcdp_bs_eps"] + 1e-12
        if prev:
            for key in ["basic_eps", "zcdp_cks_eps", "gdp_exact_eps"]:
                assert r[key] > prev[key]
        prev = r


def test_rho_for_target_roundtrip_and_kmax():
    rho = AC.rho_for_target(4.0, 1e-5)
    assert AC.zcdp_epsilon_cks(rho, 1e-5) == pytest.approx(4.0, abs=1e-7)
    k = AC.max_requests(4.0, 1e-5, 1.0, 1e-5)
    assert AC.zcdp_epsilon_cks(k * AC.cmr_request_rho(1.0, 1e-5), 1e-5) <= 4.0 + 1e-9
    assert AC.zcdp_epsilon_cks((k + 1) * AC.cmr_request_rho(1.0, 1e-5), 1e-5) > 4.0
    assert AC.cmr_request_rho(1.0, 1e-5, group_size=3) == pytest.approx(9 * AC.cmr_request_rho(1.0, 1e-5))


# ----------------------------------------------------------------------------- ledger
def _led(**kw):
    return AC.PrivacyLedger(rho_budget=1.0, **kw)


def test_ledger_refuses_and_routes_to_retrain():
    L = _led()
    assert L.submit("r1", ["a", "b"], 0.6).route == "cmr"
    d = L.submit("r2", ["a", "c"], 0.6)            # a would reach 1.2 > 1
    assert not d.allowed and d.route == "retrain" and d.over_budget == ["a"]
    assert L.spent("a") == pytest.approx(0.6) and L.spent("c") == 0.0   # refused request charges nobody
    assert L.submit("r3", ["c"], 0.6).allowed


def test_ledger_flag_policy_charges_and_flags():
    L = _led(policy="flag")
    L.submit("r1", ["a"], 0.7)
    d = L.submit("r2", ["a"], 0.7)
    assert d.allowed and d.flagged and d.over_budget == ["a"] and L.spent("a") == pytest.approx(1.4)


def test_ledger_exact_budget_is_allowed():
    L = _led()
    for i in range(4):
        assert L.submit(f"r{i}", ["a"], 0.25).allowed
    assert not L.submit("r5", ["a"], 0.25).allowed


def test_ledger_duplicate_records_charge_group_squared():
    L = _led()
    d = L.submit("r1", ["a", "a", "b"], 0.1)
    assert d.charged == {"a": pytest.approx(0.4), "b": pytest.approx(0.1)}


def test_ledger_retry_is_charged_again():
    L = _led()
    L.submit("same", ["a"], 0.5)
    L.submit("same", ["a"], 0.5)
    assert L.spent("a") == pytest.approx(1.0) and len(L.events) == 2


def test_ledger_dataset_scope():
    L = _led(scope="dataset", group_size=2)
    d = L.submit("r1", ["x", "y"], 0.2)                # charges 2^2 * 0.2 to the shared account
    assert d.charged == {"*": pytest.approx(0.8)} and L.spent("anyone") == pytest.approx(0.8)
    assert not L.submit("r2", ["z"], 0.2).allowed


def test_ledger_persistence_roundtrip(tmp_path):
    p = tmp_path / "ledger.json"
    L = _led(path=str(p))
    L.submit("r1", ["a", "b"], 0.3)
    L2 = AC.PrivacyLedger.load(str(p))
    assert L2.spent("a") == pytest.approx(0.3) and L2.rho_budget == 1.0 and L2.events == L.events
    json.load(open(p))                                  # valid JSON on disk
    assert not any(f.name.startswith(".ledger-") for f in tmp_path.iterdir())   # no temp files left


def test_ledger_from_target_and_epsilon():
    L = AC.PrivacyLedger.from_target(4.0, 1e-5)
    rq = AC.cmr_request_rho(1.0, 1e-5)
    n = 0
    while L.submit(f"r{n}", ["a"], rq).allowed:
        n += 1
    assert n == AC.max_requests(4.0, 1e-5, 1.0, 1e-5)
    assert L.epsilon("a", 1e-5) <= 4.0 + 1e-9


def test_ledger_validation():
    with pytest.raises(ValueError):
        AC.PrivacyLedger(0.0)
    with pytest.raises(ValueError):
        AC.PrivacyLedger(1.0, scope="team")
    with pytest.raises(ValueError):
        _led().submit("r", ["a"], 0.0)


def test_accounted_cmr_charges_before_noise_and_refuses(monkeypatch):
    calls = []
    monkeypatch.setattr(SY, "cmr_replacement", lambda *a, **k: calls.append(1) or ("S", "y"))
    L = AC.PrivacyLedger(rho_budget=1.5 * AC.cmr_request_rho(1.0, 1e-5))
    out, d = AC.accounted_cmr_replacement(L, "r1", ["a", "b"], None, None, [0, 1], 2, 1.0, 1e-5, 20, 0.1, None)
    assert out == ("S", "y") and d.allowed and calls == [1]
    out, d = AC.accounted_cmr_replacement(L, "r2", ["a", "c"], None, None, [0, 1], 2, 1.0, 1e-5, 20, 0.1, None)
    assert out is None and d.route == "retrain" and calls == [1]       # no noise drawn when refused
    with pytest.raises(ValueError):
        AC.accounted_cmr_replacement(L, "r3", ["a"], None, None, [0, 1], 2, 1.0, 1e-5, 20, 0.1, None)
    with pytest.raises(ValueError):
        AC.accounted_cmr_replacement(L, "r4", ["d"], None, None, [0], 1, None, 1e-5, 20, 0.1, None)


# ----------------------------------------------------------------------------- discrete Gaussian
def test_bernoulli_exp_frequencies():
    r = random.Random(0)
    for g in [Fraction(0), Fraction(1, 3), Fraction(1), Fraction(5, 2)]:
        n = 20000
        k = sum(DG.bernoulli_exp(g, r) for _ in range(n))
        p = math.exp(-float(g))
        assert abs(k / n - p) < 5 * math.sqrt(p * (1 - p) / n) + 1e-9


def test_discrete_laplace_symmetry_and_mean_abs():
    r = random.Random(1)
    x = np.array([DG.discrete_laplace(3, r) for _ in range(20000)])
    q = math.exp(-1 / 3)
    exp_abs = 2 * q / ((1 - q) * (1 + q))               # E|X| for P(x) ∝ q^|x|
    assert abs(x.mean()) < 0.1 and x.mean() == pytest.approx(0, abs=0.1)
    assert np.abs(x).mean() == pytest.approx(exp_abs, rel=0.03)


def test_discrete_gaussian_pmf_chisquare():
    r = random.Random(2)
    s2 = Fraction(9, 4)
    n = 30000
    x = np.array([DG.discrete_gaussian(s2, r) for _ in range(n)])
    support = np.arange(-7, 8)
    w = np.exp(-support.astype(float) ** 2 / (2 * float(s2)))
    tail = sum(math.exp(-k * k / (2 * float(s2))) for k in range(-60, 61)) - w.sum()
    p = np.append(w, tail) / (w.sum() + tail)
    obs = np.append([(x == k).sum() for k in support], (np.abs(x) > 7).sum())
    keep = p * n >= 5
    obs_k, exp_k = obs[keep], p[keep] * n
    exp_k = exp_k * obs_k.sum() / exp_k.sum()
    assert stats.chisquare(obs_k, exp_k).pvalue > 1e-3


def test_discrete_gaussian_large_sigma_moments():
    r = random.Random(3)
    s2 = DG.rational_upper(1.0e8)
    x = np.array([DG.discrete_gaussian(s2, r) for _ in range(4000)], dtype=float)
    assert abs(x.mean()) < 5 * 1e4 / math.sqrt(4000)
    assert x.std() == pytest.approx(1e4, rel=0.05)


def test_rational_upper_never_below():
    for v in [2.0, 46.9, 1.6e12, 3.3333333]:
        assert DG.rational_upper(v) >= Fraction(v)
    with pytest.raises(ValueError):
        DG.rational_upper(0.0)


# ----------------------------------------------------------------------------- hardened release
def test_integer_rows_bound_and_adjacent_sensitivity():
    g = np.random.default_rng(5)
    d, K, B, bits = 12, 2, 2.5, 16
    for _ in range(200):
        Phi = g.normal(size=(30, d)) * g.uniform(0.1, 6)
        Phi[g.integers(30)] = np.nan if g.random() < 0.3 else Phi[0]
        st = g.integers(0, K, 30)
        V, gamma, M = SY.integer_rows(Phi, B, bits)
        assert ((V.astype(object) ** 2).sum(1) <= M * M).all()
        Phi2, st2 = Phi.copy(), st.copy()
        j = g.integers(30)
        Phi2[j] = g.normal(size=d) * 50
        st2[j] = g.integers(0, K)
        V2, _, _ = SY.integer_rows(Phi2, B, bits)
        S1 = np.stack([V[st == s].sum(0) for s in range(K)]).astype(object)
        S2 = np.stack([V2[st2 == s].sum(0) for s in range(K)]).astype(object)
        diff2 = int(((S1 - S2) ** 2).sum())
        assert diff2 <= 4 * M * M                         # exact integer check: ||ΔΣ||_F <= 2M
        c1, c2 = np.bincount(st, minlength=K), np.bincount(st2, minlength=K)
        dc2 = int(((c1 - c2) ** 2).sum())
        # whitened joint sensitivity <= sqrt(3/2)/c with sigma_c = sqrt2 c, sigma_S = 2 M c
        assert dc2 / 2 + diff2 / (4 * M * M) <= 1.5 + 1e-12


def test_discrete_release_shapes_scale_and_default_path_unchanged():
    g = np.random.default_rng(6)
    Phi, st = g.normal(size=(200, 5)), g.integers(0, 2, 200)
    c, s = SY.forget_aggregates(Phi, st, 2, 3.0, 1.0, 1e-5, None, sampler="discrete", dg_rng=random.Random(0))
    assert c.shape == (2,) and s.shape == (2, 5) and np.all(np.isfinite(s))
    c0, s0 = SY.forget_aggregates(Phi, st, 2, 3.0)            # exact aggregates
    sig_c = SY.gaussian_sigma(math.sqrt(2), 1.0, 1e-5)
    assert np.all(np.abs(c - c0) < 6 * sig_c)
    # ideal path (benchmark) is byte-identical to before the change: same draws as calling numpy directly
    a = SY.forget_aggregates(Phi, st, 2, 3.0, 1.0, 1e-5, np.random.default_rng(7))
    r = np.random.default_rng(7)
    cc = c0 + r.normal(0, sig_c, 2)
    ss = s0 + r.normal(0, SY.gaussian_sigma(6.0, 1.0, 1e-5), (2, 5))
    assert np.array_equal(a[0], cc) and np.array_equal(a[1], ss)
    with pytest.raises(ValueError):
        SY.forget_aggregates(Phi, st, 2, 3.0, 1.0, 1e-5, np.random.default_rng(0), sampler="laplace")


def test_discrete_release_rejects_bad_labels_before_noise():
    with pytest.raises(ValueError):
        SY.forget_aggregates(np.zeros((2, 3)), np.array([0, 2]), 2, 1.0, 1.0, 1e-5, None, sampler="discrete")


def test_discrete_noise_scale_empirical():
    # sum release noise std should be ~ 2 M c gamma = 2 c B (1 + O(2^-16)) in feature units
    Phi, st = np.zeros((10, 3)), np.zeros(10, int)
    r = random.Random(9)
    S = np.stack([SY.forget_aggregates(Phi, st, 1, 2.0, 1.0, 1e-5, None, sampler="discrete", dg_rng=r)[1].ravel()
                  for _ in range(400)])
    assert S.std() == pytest.approx(SY.gaussian_sigma(4.0, 1.0, 1e-5), rel=0.08)

@pytest.mark.parametrize("eps", [0.25, 1.0, 4.0])
def test_zcdp_cost_implies_proposition_bound(eps):
    # the hardened path is only proven rho-zCDP; check it still implies Prop. 1's (2 eps, 2 delta)
    assert AC.zcdp_epsilon_cks(AC.cmr_request_rho(eps, 1e-5), 2e-5) <= 2 * eps
