"""End-to-end audit of the hardened release path (sampler="discrete"), 15 Dec 2026.

Traces the discrete Gaussian's guarantee from raw forget records to the released aggregates:
input handling, clip -> grid snap (ties, negatives, rows at norm exactly B, extreme magnitudes),
exact integer summation, sensitivity in grid units, certified variance calibration, the sampler
against the exact discrete Gaussian pmf (several variances incl. non-integer rationals, tails),
the randomness interface, float re-entry only after noise, no data-dependent warnings, and the
ledger charge before the first noise draw. Property / statistical tests, not a proof."""
import math
import random
import warnings
from fractions import Fraction

import mpmath as mp
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from recallml import accounting as AC
from recallml import dgauss as DG
from recallml import synth as SY

NUM, CAT = ["x0", "x1", "x2", "x3"], ["c"]


# ----------------------------------------------------------------------------- helpers
def _pmf(s2, lo=None, hi=None):
    """Exact (to float precision) discrete Gaussian pmf on lo..hi, normalised over the full support."""
    s = math.sqrt(float(s2))
    R = int(math.ceil(40 * s)) + 5
    xs = np.arange(-R, R + 1)
    w = np.exp(-(xs.astype(float) ** 2) / (2 * float(s2)))
    Z = w.sum()
    p = dict(zip(xs.tolist(), (w / Z).tolist()))
    return p, float((xs.astype(float) ** 2 * w).sum() / Z), float((xs.astype(float) ** 4 * w).sum() / Z)


def _c2_real(eps, delta):
    mp.mp.dps = 60
    return 2 * mp.log(mp.mpf(1.25) / mp.mpf(float(delta))) / mp.mpf(float(eps)) ** 2   # exact float inputs


def _c2_hi(eps, delta):
    """High-precision upper bound on the real c^2 = 2 ln(1.25/delta) / eps^2 (exact float inputs)."""
    return Fraction(mp.nstr(_c2_real(eps, delta) * (1 + mp.mpf(10) ** -40), 55))


def _c2_lo(eps, delta):
    return Fraction(mp.nstr(_c2_real(eps, delta) * (1 - mp.mpf(10) ** -40), 55))


def _exact_norm2(row):
    return sum(Fraction(float(x)) ** 2 for x in row)


# ----------------------------------------------------------------------------- sampler vs exact pmf
GOF_VARS = [Fraction(1, 3), Fraction(9, 4), Fraction(7, 3), Fraction(201, 4), Fraction(1000, 7)]


@pytest.mark.parametrize("s2", GOF_VARS + ["count_release"])
def test_discrete_gaussian_goodness_of_fit_and_tails(s2):
    if s2 == "count_release":
        s2 = DG.calibrated_variance(2, 1.0, 1e-5)          # the count variance actually used (~47)
    r = random.Random(hash((s2.numerator, s2.denominator)) % 2 ** 32)
    n = 20000
    x = np.array([DG.discrete_gaussian(s2, r) for _ in range(n)])
    s = math.sqrt(float(s2))
    p, var, m4 = _pmf(s2, None, None)
    # chi-square on every integer with expected count >= 20, the two tails pooled
    keys = sorted(k for k, v in p.items() if v * n >= 20)
    lo, hi = keys[0], keys[-1]
    exp_ = [p[k] * n for k in keys] + [sum(v for k, v in p.items() if k < lo) * n,
                                       sum(v for k, v in p.items() if k > hi) * n]
    obs = [(x == k).sum() for k in keys] + [(x < lo).sum(), (x > hi).sum()]
    exp_, obs = np.array(exp_), np.array(obs)
    keep = exp_ > 0
    exp_k = exp_[keep] * obs[keep].sum() / exp_[keep].sum()
    assert stats.chisquare(obs[keep], exp_k).pvalue > 1e-3
    # tail masses P(|X| > 2 sigma), P(|X| > 3 sigma) against the exact pmf (two-sided binomial)
    for z in (2, 3):
        pt = sum(v for k, v in p.items() if abs(k) > z * s)
        kt = int((np.abs(x) > z * s).sum())
        if pt * n >= 5:
            assert stats.binomtest(kt, n, pt).pvalue > 1e-3
    # variance equals the exact discrete-Gaussian variance (which is < s2, CKS Cor 17)
    assert var <= float(s2) + 1e-12
    assert abs(x.astype(float).var() - var) <= 5 * math.sqrt((m4 - var ** 2) / n)
    assert abs(x.mean()) <= 5 * math.sqrt(var / n)


@pytest.mark.parametrize("s2", ["sum_release", Fraction(10 ** 8) + Fraction(1, 3)])
def test_discrete_gaussian_large_variance_ks_and_tails(s2):
    if s2 == "sum_release":
        M = int(math.floor(2 ** 16 + math.sqrt(14) / 2)) + 1
        s2 = DG.calibrated_variance(4 * M * M, 1.0, 1e-5)     # ~4e11: the integer-sum variance
    r = random.Random(11)
    n = 4000
    x = np.array([DG.discrete_gaussian(s2, r) for _ in range(n)], dtype=float)
    s = math.sqrt(float(s2))
    # at sigma >= 1e4 the discrete Gaussian equals the continuous one to far below test resolution
    assert stats.kstest(x / s, "norm").pvalue > 1e-3
    kt = int((np.abs(x) > 3 * s).sum())
    assert stats.binomtest(kt, n, 2 * stats.norm.sf(3)).pvalue > 1e-3


def test_sampler_uses_only_exact_integer_randomness_and_csprng_by_default():
    class OnlyRandrange:                                   # no .random(): any float draw would fail
        def __init__(self):
            self.r, self.calls = random.Random(5), 0

        def randrange(self, n):
            assert isinstance(n, int) and n >= 1
            self.calls += 1
            return self.r.randrange(n)

    src = OnlyRandrange()
    out = [DG.discrete_gaussian(Fraction(7, 3), src) for _ in range(200)]
    assert all(type(v) is int for v in out) and src.calls > 0
    import secrets
    assert isinstance(DG._SYS, secrets.SystemRandom)
    assert type(DG.discrete_gaussian(Fraction(5, 2))) is int        # default source works


def test_t_parameter_is_floor_sigma_plus_one_for_rationals():
    for s2 in [Fraction(1, 3), Fraction(4), Fraction(399, 100), Fraction(401, 100), Fraction(10 ** 12 + 1, 7)]:
        assert math.isqrt(s2.numerator // s2.denominator) + 1 == math.floor(math.sqrt(float(s2))) + 1 or \
            float(s2) > 1e10                                 # float sqrt unreliable only for huge values
        t = math.isqrt(s2.numerator // s2.denominator)
        assert Fraction(t) ** 2 <= s2 < Fraction(t + 1) ** 2  # exact: t = floor(sigma)


# ----------------------------------------------------------------------------- certified calibration
@pytest.mark.parametrize("eps", [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
@pytest.mark.parametrize("delta", [1e-9, 1e-6, 1e-5, 2e-5])
def test_calibrated_variance_never_below_real_and_tight(eps, delta):
    for d in [1, 14, 57, 108, 200]:
        M = int(math.floor(2 ** 16 + math.sqrt(d) / 2)) + 1
        for k in (2, 4 * M * M):
            v = DG.calibrated_variance(k, eps, delta)
            exact_hi = k * _c2_hi(eps, delta)
            assert v >= exact_hi                                   # >= the REAL calibrated variance
            assert v <= exact_hi * (1 + Fraction(1, 10 ** 11)) + Fraction(1, 2 ** 29)


def test_rational_upper_of_float_can_be_below_real_variance():
    """Documents the 15 Dec finding: rounding up the FLOAT (2 M c)^2 is not a certified bound."""
    eps, delta, d = 8.0, 2e-5, 200
    M = int(math.floor(2 ** 16 + math.sqrt(d) / 2)) + 1
    c = math.sqrt(2 * math.log(1.25 / delta)) / eps
    old = DG.rational_upper((2.0 * M * c) ** 2)
    assert old < 4 * M * M * _c2_lo(eps, delta)                     # old value: below the real one
    assert DG.calibrated_variance(4 * M * M, eps, delta) > 4 * M * M * _c2_hi(eps, delta)


# ----------------------------------------------------------------------------- clip + grid snap
def _adversarial_rows(d, B, g):
    gamma = B / 2 ** 16
    rows, kinds = [], []
    kmax = int(2 ** 16 / math.sqrt(d)) - 2
    for _ in range(6):                                              # exact rounding ties, +/- signs
        k = g.integers(-kmax, kmax, d)
        rows.append((k + 0.5 * np.sign(g.normal(size=d))) * gamma); kinds.append("tie")
    for j in range(min(d, 3)):                                      # norm exactly B, both signs
        e = np.zeros(d); e[j] = B; rows.append(e.copy()); kinds.append("normB")
        rows.append(-e); kinds.append("normB")
    if d == 4:
        rows.append(np.array([B / 2, -B / 2, B / 2, -B / 2])); kinds.append("normB")
    for v in [1e308, -1e308, 1e154, 1e-300, 5e-324, B * (1 + 2 ** -52)]:   # extreme magnitudes
        rows.append(np.full(d, v)); kinds.append("extreme")
    big = np.zeros(d); big[0] = 1e308; big[-1] = -1e308
    rows.append(big); kinds.append("extreme")
    for v in [np.inf, -np.inf, np.nan]:
        r = g.normal(size=d); r[0] = v; rows.append(r); kinds.append("nonfinite")
    for _ in range(4):
        rows.append(g.normal(size=d) * 10.0 ** g.integers(-3, 6)); kinds.append("random")
    return np.array(rows, dtype=float), kinds


@pytest.mark.parametrize("d", [1, 4, 15, 63, 108])
def test_grid_snap_adversarial_rows(d):
    B = 2.0                                         # gamma = 2^-15: ties (k + 1/2) gamma are exact floats
    g = np.random.default_rng(d)
    X, kinds = _adversarial_rows(d, B, g)
    with warnings.catch_warnings():
        warnings.simplefilter("error")              # no data-dependent floating-point warnings
        V, gamma, M, nz = SY.integer_rows(X, B, 16, return_stats=True)
    assert V.dtype == np.int64 and nz == 0          # the integer norm check never fires
    for row, v, kind in zip(X, V, kinds):
        vv = [int(t) for t in v]
        assert sum(t * t for t in vv) <= M * M      # exact integer per-record bound
        if kind == "nonfinite":
            assert not any(vv)
        if kind in ("tie", "normB") or (kind == "random" and _exact_norm2(row) <= Fraction(B) ** 2):
            # unclipped row: v is the coordinate-wise nearest grid point, ties to even
            for x, t in zip(row, vv):
                q = Fraction(float(x)) / Fraction(gamma)
                assert abs(q - t) <= Fraction(1, 2)
                if q.denominator == 2:
                    assert t % 2 == 0               # np.rint: round half to even (deterministic)
        if kind == "normB":
            assert sum(t * t for t in vv) == 2 ** 32          # exactly (2^16)^2: norm B maps to norm 2^16


def test_norm_check_margin_covers_float_error_for_all_dimensions():
    for d in range(1, 5001):
        M = int(math.floor(2 ** 16 + math.sqrt(d) / 2)) + 1
        margin = M - (2 ** 16 + math.sqrt(d) / 2)
        assert margin > 2 ** 16 * 64 * d * 2.0 ** -52        # >> worst float error of ||u||/gamma


def test_public_parameter_checks_raise_before_noise(monkeypatch):
    calls = []
    monkeypatch.setattr(DG, "discrete_gaussian", lambda *a, **k: calls.append(1) or 0)
    Phi, st = np.ones((3, 2)), np.array([0, 1, 1])
    for B, bits in [(5e-324, 16), (np.inf, 16), (-1.0, 16), (1.0, 0), (1.0, 40), (1.0, 2.5)]:
        with pytest.raises(ValueError):
            SY.forget_aggregates(Phi, st, 2, B, 1.0, 1e-5, None, sampler="discrete", grid_bits=bits)
    with pytest.raises(ValueError):                              # non-integer stratum labels
        SY.integer_query(np.zeros((1, 3)), np.array([0.5]), 2, 1.0)
    with pytest.raises(ValueError):                              # int64 overflow guard on d at 24 bits
        SY.integer_rows(np.zeros((1, 2 ** 14)), 1.0, 24)
    with pytest.raises(ValueError):
        SY.integer_query(np.zeros((2, 3)), np.array([0]), 2, 1.0)   # length mismatch
    assert calls == []


# ----------------------------------------------------------------------------- integer query
def test_integer_query_is_exact_integer_and_shape_independent_of_F():
    g = np.random.default_rng(3)
    for n in [0, 1, 37]:
        for K in (2, 4):
            Phi = g.normal(size=(n, 9)) * 3
            st = g.integers(0, K, n) if n else np.zeros(0, int)
            if n:
                st[:] = st[0] if n == 37 else st             # all records in one stratum for n = 37
            c, S, gamma, M = SY.integer_query(Phi, st, K, 2.5)
            assert c.dtype == np.int64 and S.dtype == np.int64 and c.shape == (K,) and S.shape == (K, 9)
            V, _, _ = SY.integer_rows(Phi.reshape(n, 9), 2.5)
            for s in range(K):
                assert int(c[s]) == int((st == s).sum())
                for j in range(9):
                    assert int(S[s, j]) == sum(int(V[i, j]) for i in range(n) if st[i] == s)


def _cands(g, d, B):
    X, kinds = _adversarial_rows(d, B, g)
    return X, kinds


@pytest.mark.parametrize("eps", [0.25, 1.0, 4.0])
def test_sensitivity_in_grid_units_on_adversarial_adjacent_pairs(eps):
    """Exact integer check: ||dn||^2 <= 2, ||dS||_F^2 <= 4 M^2 (<= 2 M^2 cross-stratum) and the
    weighted sensitivity under the CERTIFIED variances is <= 3/(2 c^2) (=> rho = 3/(4 c^2))."""
    g = np.random.default_rng(int(eps * 100))
    d, B, delta = 15, 2.0, 1e-5
    pool, kinds = _cands(g, d, B)
    seen = {"cross": 0, "same": 0, "tie": 0, "normB": 0, "extreme": 0, "nonfinite": 0}
    c2_hi = _c2_hi(eps, delta)
    for trial in range(300):
        K = int(g.choice([2, 4]))
        n = int(g.integers(1, 30))
        idx = g.integers(0, len(pool), n)
        Phi, st = pool[idx].copy(), g.integers(0, K, n)
        j = int(g.integers(n))
        Phi2, st2 = Phi.copy(), st.copy()
        k2 = int(g.integers(len(pool)))
        Phi2[j], st2[j] = pool[k2], int(g.integers(0, K))
        seen[kinds[k2]] = seen.get(kinds[k2], 0) + 1
        c1, S1, _, M = SY.integer_query(Phi, st, K, B)
        c2, S2, _, _ = SY.integer_query(Phi2, st2, K, B)
        dn2 = sum(int(a - b) ** 2 for a, b in zip(c1, c2))
        dS2 = sum(int(a - b) ** 2 for a, b in zip(S1.ravel(), S2.ravel()))
        assert dn2 in (0, 2)
        assert dS2 <= 4 * M * M
        if st[j] != st2[j]:
            seen["cross"] += 1
            assert dS2 <= 2 * M * M
        else:
            seen["same"] += 1
        s2c, s2s = SY.discrete_variances(eps, delta, M)
        assert Fraction(dn2) / s2c + Fraction(dS2) / s2s <= Fraction(3, 2) / c2_hi
    assert min(seen.values()) >= 10, seen


def test_sum_sensitivity_bound_attained_by_antipodal_rows():
    B = 2.0
    e = np.zeros((1, 4)); e[0, 0] = B
    c1, S1, _, M = SY.integer_query(e, np.array([0]), 2, B)
    c2, S2, _, _ = SY.integer_query(-e, np.array([0]), 2, B)
    assert int(((S1 - S2) ** 2).sum()) == (2 * 2 ** 16) ** 2 <= 4 * M * M


# ----------------------------------------------------------------------------- noise + float re-entry
def test_floats_reenter_only_after_noise_and_variances_are_certified(monkeypatch):
    seen = []

    def fake(s2, shape, rng=None):
        seen.append((s2, shape))
        assert isinstance(s2, Fraction)
        return np.zeros(shape, dtype=np.int64)

    monkeypatch.setattr(DG, "discrete_gaussian_vector", fake)
    g = np.random.default_rng(1)
    Phi, st = g.normal(size=(50, 6)) * 2, g.integers(0, 2, 50)
    c, S = SY.forget_aggregates(Phi, st, 2, 1.5, 1.0, 1e-5, None, sampler="discrete")
    ci, Si, gamma, M = SY.integer_query(Phi, st, 2, 1.5)
    assert np.array_equal(c, ci.astype(float)) and np.array_equal(S, Si.astype(float) * gamma)
    assert seen[0] == (SY.discrete_variances(1.0, 1e-5, M)[0], (2,))
    assert seen[1] == (SY.discrete_variances(1.0, 1e-5, M)[1], (2, 6))


def test_release_noise_matches_exact_pmf_through_full_path():
    r = random.Random(21)
    Phi, st = np.zeros((4, 1)), np.zeros(4, int)
    eps, delta, B = 1.0, 1e-5, 1.0
    draws = [SY.forget_aggregates(Phi, st, 1, B, eps, delta, None, sampler="discrete", dg_rng=r) for _ in range(6000)]
    cnt = np.array([d[0][0] for d in draws]) - 4
    _, _, gamma, M = SY.integer_query(Phi, st, 1, B)
    s2c, s2s = SY.discrete_variances(eps, delta, M)
    p, var, m4 = _pmf(s2c, None, None)
    keys = sorted(k for k, v in p.items() if v * len(cnt) >= 20)
    obs = np.array([(cnt == k).sum() for k in keys] + [(cnt < keys[0]).sum() + (cnt > keys[-1]).sum()])
    exp_ = np.array([p[k] for k in keys] + [1 - sum(p[k] for k in keys)]) * len(cnt)
    assert stats.chisquare(obs, exp_ * obs.sum() / exp_.sum()).pvalue > 1e-3
    sm = np.array([d[1][0, 0] for d in draws]) / gamma
    assert stats.kstest(sm / math.sqrt(float(s2s)), "norm").pvalue > 1e-3


# ----------------------------------------------------------------------------- whole CMR path
def _art(toy, task):
    frame, y, _ = toy
    y = y.astype(float) if task == "binary" else frame["x0"].to_numpy() * 2.0 + frame["x1"].to_numpy()
    R = np.arange(100, len(frame))
    return frame, y, SY.CMRArtifacts(frame.iloc[R].reset_index(drop=True), y[R], task, NUM, CAT, 0.95)


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_cmr_discrete_extreme_inputs_no_warnings_and_fixed_shapes(toy, task):
    frame, y, art = _art(toy, task)
    frF = frame.iloc[:6].reset_index(drop=True).copy()
    yF = y[:6].copy()
    frF.loc[0, "x0"], frF.loc[1, "x1"], frF.loc[2, "x2"], frF.loc[3, "x3"] = 1e308, -np.inf, np.nan, -1e308
    frF.loc[4, "c"] = "unseen-category"
    if task == "regression":
        yF[5] = np.nan
    PhiF = art.phi(frF, yF)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        V, gamma, M, nz = SY.integer_rows(PhiF, art.B, 16, return_stats=True)
        fS, yS = SY.cmr_replacement(art, frF, yF, 6, 1.0, 1e-5, 5, 0.1, np.random.default_rng(0),
                                    sampler="discrete", dg_rng=random.Random(0))
    assert nz == 0 and len(fS) == 6 and np.all(np.isfinite(yS))
    if task == "regression":                       # NaN target -> top stratum, zero feature row
        st, _ = SY.strata(yF, task, art.copula.edges)
        assert st[5] == art.copula.n_strata - 1


def test_cmr_discrete_rejects_nonbinary_labels_before_noise(toy, monkeypatch):
    frame, y, art = _art(toy, "binary")
    calls = []
    monkeypatch.setattr(DG, "discrete_gaussian", lambda *a, **k: calls.append(1) or 0)
    for bad in [0.7, -0.5, 1.9, np.nan, 2.0]:
        yF = y[:5].copy(); yF[2] = bad
        with pytest.raises(ValueError):
            SY.cmr_replacement(art, frame.iloc[:5].reset_index(drop=True), yF, 5, 1.0, 1e-5, 5, 0.1,
                               np.random.default_rng(0), sampler="discrete")
    with pytest.raises(ValueError):                # public size must match
        SY.cmr_replacement(art, frame.iloc[:5].reset_index(drop=True), y[:5], 6, 1.0, 1e-5, 5, 0.1,
                           np.random.default_rng(0), sampler="discrete")
    assert calls == []


def test_ledger_is_charged_and_persisted_before_first_discrete_draw(toy, tmp_path, monkeypatch):
    frame, y, art = _art(toy, "binary")
    path = str(tmp_path / "ledger.json")
    L = AC.PrivacyLedger.from_target(8.0, 1e-5, path=path)
    real = DG.discrete_gaussian
    state = {"checked": False}

    def spy(s2, rng=None):
        if not state["checked"]:
            disk = AC.PrivacyLedger.load(path)
            assert disk.spent("alice") == pytest.approx(AC.cmr_request_rho(1.0, 1e-5))
            assert disk.spent("bob") == pytest.approx(4 * AC.cmr_request_rho(1.0, 1e-5))   # 2 records
            state["checked"] = True
        return real(s2, rng)

    monkeypatch.setattr(DG, "discrete_gaussian", spy)
    out, dec = AC.accounted_cmr_replacement(L, "q1", ["alice", "bob", "bob"], art,
                                            frame.iloc[:3].reset_index(drop=True), y[:3], 3, 1.0, 1e-5, 5, 0.1,
                                            np.random.default_rng(0), sampler="discrete", dg_rng=random.Random(1))
    assert state["checked"] and dec.allowed and out is not None


def test_rho_of_discrete_path_matches_ledger_charge():
    for eps in (0.25, 1.0, 4.0):
        c2 = _c2_lo(eps, 1e-5)
        # weighted sensitivity bound 3/(2 c^2) -> rho = 3/(4 c^2) (CKS Thm 14) = ledger's per-request rho
        assert AC.cmr_request_rho(eps, 1e-5) == pytest.approx(float(Fraction(3, 4) / c2), rel=1e-12)


# ----------------------------------------------------------------------------- 16 Dec 2026 additions
def _certified_rho(eps, delta, M):
    """Exact (Fraction) worst-case rho of the hardened pair under the CERTIFIED variances
    (CKS Thm 14): max over same-stratum (dS^2 <= 4M^2) and cross-stratum (dn^2 = 2, dS^2 <= 2M^2)."""
    s2c, s2s = SY.discrete_variances(eps, delta, M)
    same = Fraction(4 * M * M) / s2s
    cross = Fraction(2) / s2c + Fraction(2 * M * M) / s2s
    return max(same, cross) / 2


@pytest.mark.parametrize("delta", [1e-9, 1e-6, 1e-5, 1e-3])
def test_ledger_charge_dominates_certified_rho_exactly(delta):
    """The ledger charges the float 3/(4 c^2); the path's true rho (certified variances) must never
    exceed it. Checked in exact rational arithmetic: the float charge is converted exactly."""
    for eps in (0.05, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        for d in (1, 14, 57, 108, 500):
            M = int(math.floor(2 ** 16 + math.sqrt(d) / 2)) + 1
            charge = Fraction(AC.cmr_request_rho(eps, delta))
            rho = _certified_rho(eps, delta, M)
            assert rho <= charge
            assert rho >= charge * (1 - Fraction(1, 10 ** 6))     # not loose (2^-30 rounding of tiny variances)
            for m in (2, 3):                                        # group of m records: m^2 rho
                assert m * m * rho <= Fraction(AC.cmr_request_rho(eps, delta, group_size=m))


def test_prop1_implication_holds_in_config_range_but_not_for_all_eps():
    """Weakened claim (16 Dec audit): rho = 3/(4c^2) zCDP implies Prop. 1's (2 eps, 2 delta) via
    CKS Cor 13 only up to a threshold eps* (~27.7 at delta = 1e-5); every eps in the paper (<= 4)
    is far below it, but the implication is NOT general."""
    from scipy.optimize import brentq
    f = lambda e: AC.zcdp_epsilon_cks(AC.cmr_request_rho(e, 1e-5), 2e-5) - 2 * e
    for e in (0.05, 0.25, 1.0, 4.0, 8.0, 16.0):
        assert f(e) < 0
    star = brentq(f, 8.0, 60.0, xtol=1e-6)
    assert 27.0 < star < 28.5
    assert f(32.0) > 0                                              # fails above eps*


def test_integer_query_rejects_out_of_range_strata():
    for st in ([0, 2], [-1, 0]):
        with pytest.raises(ValueError):
            SY.integer_query(np.zeros((2, 3)), np.array(st), 2, 1.0)


@pytest.mark.parametrize("seed", range(4))
def test_sensitivity_random_dims_bounds_and_grids(seed):
    """Random adjacent pairs over random d, non-dyadic B and grid_bits in 8..24: exact integer
    sensitivity <= 2M (same stratum), (2, 2M^2) cross-stratum, and integer norm check never fires."""
    g = np.random.default_rng(1000 + seed)
    for trial in range(60):
        d = int(g.integers(1, 130))
        B = float(np.exp(g.uniform(-3, 4)))
        bits = int(g.choice([8, 12, 16, 20, 24]))
        n, K = int(g.integers(1, 12)), int(g.choice([2, 4]))
        scale = 10.0 ** g.uniform(-4, 4, size=(n + 1, 1))
        X = g.standard_cauchy(size=(n + 1, d)) * scale * B          # heavy tails: many clipped rows
        X[g.random(X.shape) < 0.02] = np.nan
        st = g.integers(0, K, n + 1)
        Phi, Phi2 = X[:n].copy(), X[:n].copy()
        st1, st2 = st[:n].copy(), st[:n].copy()
        j = int(g.integers(n))
        Phi2[j], st2[j] = X[n], st[n]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            V, _, M, nz = SY.integer_rows(np.vstack([Phi, X[n:]]), B, bits, return_stats=True)
            c1, S1, _, M1 = SY.integer_query(Phi, st1, K, B, bits)
            c2, S2, _, _ = SY.integer_query(Phi2, st2, K, B, bits)
        assert nz == 0 and M1 == M == int(math.floor(2 ** bits + math.sqrt(d) / 2)) + 1
        assert all(sum(int(t) ** 2 for t in row) <= M * M for row in V)
        dn2 = sum(int(a - b) ** 2 for a, b in zip(c1, c2))
        dS2 = sum(int(a - b) ** 2 for a, b in zip(S1.ravel(), S2.ravel()))
        if st1[j] == st2[j]:
            assert dn2 == 0 and dS2 <= 4 * M * M
        else:
            assert dn2 == 2 and dS2 <= 2 * M * M


def test_discrete_laplace_and_bernoulli_exp_match_exact_pmf():
    """Building blocks against their exact distributions (CKS Algorithms 1 and 2)."""
    r = random.Random(77)
    for t in (1, 3, 8):
        n = 20000
        x = np.array([DG.discrete_laplace(t, r) for _ in range(n)])
        R = 12 * t
        ks = np.arange(-R, R + 1)
        w = np.exp(-np.abs(ks) / t)
        p = w / (w.sum() + 2 * np.exp(-(R + 1) / t) / (1 - np.exp(-1 / t)))
        keep = p * n >= 20
        obs = np.array([(x == k).sum() for k in ks[keep]] + [n - np.isin(x, ks[keep]).sum()])
        exp_ = np.append(p[keep], 1 - p[keep].sum()) * n
        assert stats.chisquare(obs, exp_ * obs.sum() / exp_.sum()).pvalue > 1e-3
    for gam in (Fraction(1, 3), Fraction(1), Fraction(5, 2), Fraction(17, 4)):
        n = 20000
        k = sum(DG.bernoulli_exp(gam, r) for _ in range(n))
        assert stats.binomtest(k, n, math.exp(-float(gam))).pvalue > 1e-3
