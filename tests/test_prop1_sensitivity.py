"""Proposition 1 audit (9 Dec 2026): sensitivity, noise calibration and accounting.

These are property / regression tests of the assumptions the proof uses. They are NOT a
proof of differential privacy: they check, on random adjacent pairs, that the un-noised
release obeys the stated sensitivity bound, that the noise scales use that bound, and that
the accounting numbers agree with an independent high-precision implementation."""
import mpmath as mp
import numpy as np
import pandas as pd
import pytest

from recallml import synth as SY

NUM, CAT = ["x0", "x1", "x2", "x3"], ["c"]
EPS, DELTA = 1.0, 1e-5


def _setup(toy, task):
    frame, y, _ = toy
    y = y.astype(float) if task == "binary" else frame["x0"].to_numpy() * 2.0 + frame["x1"].to_numpy()
    R = np.arange(100, len(frame))
    art = SY.CMRArtifacts(frame.iloc[R].reset_index(drop=True), y[R], task, NUM, CAT, 0.95)
    return frame, y, art


def _release(art, fr, y):
    """Exact (un-noised) release vector, computed exactly as cmr_replacement computes it."""
    st, _ = SY.strata(np.asarray(y, float), art.task, art.copula.edges)
    return SY.forget_aggregates(art.phi(fr, y), st, art.copula.n_strata, art.B, None), st


def _candidate(rng, frame, y, task, kind, art):
    """A replacement record of the requested kind (raw space)."""
    j = int(rng.integers(0, len(frame)))
    rec = frame.iloc[[j]].reset_index(drop=True).copy()
    yy = np.array([y[j]], float)
    if kind == "outlier":                        # clipped, unseen category, extreme target
        rec.loc[0, NUM] = rng.normal(0, 1, 4) * 10.0 ** rng.integers(1, 6)
        rec.loc[0, "c"] = "unseen_" + str(rng.integers(1000))
        yy = np.array([float(rng.choice([0.0, 1.0]))]) if task == "binary" else rng.normal(0, 1e4, 1)
    elif kind == "flip":                         # force a different stratum
        if task == "binary":
            yy = 1.0 - yy
        else:
            e = art.copula.edges
            yy = np.array([float(rng.choice([e[0] - 5.0, e[-1] + 5.0, (e[0] + e[1]) / 2]))])
    elif kind == "nan":
        rec.loc[0, "x2"] = np.nan
    return rec, yy


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_sensitivity_bound_on_random_adjacent_pairs(toy, task):
    """For random F, F' differing in one record (incl. cross-stratum moves, clipped outliers,
    unseen categories and non-finite features): ||dcounts||_2 <= sqrt2, ||dsums||_F <= 2B,
    and the whitened joint difference <= sqrt(3/2)/c = cmr_joint_mu."""
    frame, y, art = _setup(toy, task)
    B = art.B
    s_c, s_s = SY.gaussian_sigma(np.sqrt(2), EPS, DELTA), SY.gaussian_sigma(2 * B, EPS, DELTA)
    mu_j = SY.cmr_joint_mu(EPS, DELTA)
    rng = np.random.default_rng(2026)
    seen = dict(cross=0, same=0, clipped=0, nan=0)
    tol = 1 + 1e-9
    for t in range(400):
        n_f = int(rng.integers(1, 60))
        F = rng.choice(100, size=n_f, replace=False)               # F drawn from the non-retain rows
        frF = frame.iloc[F].reset_index(drop=True)
        yF = y[F].astype(float)
        i = int(rng.integers(n_f))
        kind = ["pool", "outlier", "flip", "nan"][t % 4]
        rec, yy = _candidate(rng, frame, y, task, kind, art)
        frF2 = frF.copy()
        frF2.iloc[i] = rec.iloc[0]
        yF2 = yF.copy(); yF2[i] = yy[0]
        (c1, S1), st1 = _release(art, frF, yF)
        (c2, S2), st2 = _release(art, frF2, yF2)
        dc, dS = np.linalg.norm(c1 - c2), np.linalg.norm(S1 - S2)
        assert dc <= np.sqrt(2) * tol and dS <= 2 * B * tol
        assert np.sqrt((dc / s_c) ** 2 + (dS / s_s) ** 2) <= mu_j * tol
        if st1[i] != st2[i]:
            seen["cross"] += 1
            assert np.isclose(dc, np.sqrt(2))                       # both counts change
            assert dS <= np.sqrt(2) * B * tol                       # two rows, each <= B
        else:
            seen["same"] += 1
            assert dc == 0.0
        raw = art.phi(rec, yy)
        if np.isfinite(raw).all() and np.linalg.norm(raw) > B:
            seen["clipped"] += 1
        if kind == "nan":
            seen["nan"] += 1
            assert np.isfinite(S2).all()
    assert min(seen.values()) >= 20, seen                          # every case was exercised


def test_sum_bound_is_attained_up_to_constant():
    """Tightness: a same-stratum swap of two antipodal clipped rows changes the sum by 2B."""
    B = 1.5
    Phi = np.array([[10.0, 0.0], [0.3, 0.1]])
    Phi2 = np.array([[-10.0, 0.0], [0.3, 0.1]])
    st = np.array([0, 0])
    _, S1 = SY.forget_aggregates(Phi, st, 2, B)
    _, S2 = SY.forget_aggregates(Phi2, st, 2, B)
    assert np.isclose(np.linalg.norm(S1 - S2), 2 * B)


def test_clip_is_per_record_l2_and_includes_regression_target(toy):
    frame, y, art = _setup(toy, "regression")
    fr = frame.iloc[:3].reset_index(drop=True)
    yy = np.array([0.0, 1e6, -3.0])
    Phi = art.phi(fr, yy)
    assert Phi.shape[1] == art.encoder.dim + 1                        # target is a coordinate of phi
    C = SY.clip_rows(Phi, art.B)
    norms = np.linalg.norm(C, axis=1)
    assert (norms <= art.B * (1 + 1e-12)).all()
    assert np.isclose(norms[1], art.B)                                # huge target alone forces the clip
    # per-record L2 (direction preserved), not per-coordinate clipping
    assert np.allclose(C[1] / norms[1], Phi[1] / np.linalg.norm(Phi[1]))
    # binary: label is NOT in phi (it enters only through the stratum)
    _, yb, artb = _setup(toy, "binary")
    assert artb.phi(fr, yb[:3]).shape[1] == artb.encoder.dim


def test_nonfinite_rows_map_to_zero_and_bad_labels_are_rejected():
    Phi = np.array([[np.nan, 1.0], [np.inf, 0.0], [3.0, 4.0]])
    C = SY.clip_rows(Phi, 1.0)
    assert np.array_equal(C[:2], np.zeros((2, 2))) and np.isclose(np.linalg.norm(C[2]), 1.0)
    with pytest.raises(ValueError):
        SY.forget_aggregates(np.ones((2, 2)), np.array([0, 2]), 2, 1.0)
    with pytest.raises(ValueError):
        SY.forget_aggregates(np.ones((2, 2)), np.array([-1, 0]), 2, 1.0)


class _RecRng:
    def __init__(self):
        self.calls = []

    def normal(self, loc, scale, size):
        self.calls.append((loc, scale, tuple(size)))
        return np.zeros(size)


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_noise_scales_use_stated_sensitivity_and_shapes_are_data_independent(toy, task):
    frame, y, art = _setup(toy, task)
    shapes = set()
    for F in (np.arange(0, 40), np.arange(50, 53)):
        r = _RecRng()
        st, _ = SY.strata(y[F].astype(float), task, art.copula.edges)
        SY.forget_aggregates(art.phi(frame.iloc[F].reset_index(drop=True), y[F]), st,
                             art.copula.n_strata, art.B, EPS, DELTA, r)
        (l1, sc, sh1), (l2, ss, sh2) = r.calls
        assert l1 == l2 == 0 and np.isclose(sc, SY.gaussian_sigma(np.sqrt(2), EPS, DELTA))
        assert np.isclose(ss, SY.gaussian_sigma(2 * art.B, EPS, DELTA))
        shapes.add((sh1, sh2))
    assert len(shapes) == 1                                            # release dimension fixed by R only


def test_cmr_strata_use_retain_only_edges(toy, monkeypatch):
    frame, y, art = _setup(toy, "regression")
    got = []
    real = SY.strata
    monkeypatch.setattr(SY, "strata", lambda yy, task, edges=None: got.append(edges) or real(yy, task, edges))
    F = np.arange(0, 30)
    SY.cmr_replacement(art, frame.iloc[F].reset_index(drop=True), y[F], len(F), EPS, DELTA, 20, 0.1,
                       np.random.default_rng(0))
    assert len(got) == 1 and got[0] is art.copula.edges


# ---------------------------------------------------------------- accounting (independent check)
mp.mp.dps = 40


def _bw_mp(mu, eps):
    mu, eps = mp.mpf(mu), mp.mpf(eps)
    return mp.ncdf(mu / 2 - eps / mu) - mp.e ** eps * mp.ncdf(-mu / 2 - eps / mu)


def _pl_integral(mu, eps):
    """delta(eps) = E_P[(1 - e^{eps - L})_+], L ~ N(mu^2/2, mu^2): derived independently of the closed form."""
    mu, eps = mp.mpf(mu), mp.mpf(eps)
    z0 = (eps - mu ** 2 / 2) / mu
    f = lambda z: (1 - mp.e ** (eps - (mu * z + mu ** 2 / 2))) * mp.npdf(z)
    return mp.quad(f, [z0, z0 + 5, z0 + 20, mp.inf])


@pytest.mark.parametrize("eps", [0.25, 1.0, 4.0])
def test_exact_delta_matches_independent_implementations(eps):
    sig = SY.gaussian_sigma(1.0, eps, DELTA)
    ours = SY.gaussian_exact_delta(sig, 1.0, eps)
    assert np.isclose(ours, float(_bw_mp(1 / sig, eps)), rtol=1e-6)
    assert np.isclose(ours, float(_pl_integral(1 / sig, eps)), rtol=1e-6)
    assert ours <= DELTA


@pytest.mark.parametrize("eps", [0.25, 1.0, 4.0])
def test_joint_accounting(eps):
    mu = SY.cmr_joint_mu(eps, DELTA)
    c = float(mp.sqrt(2 * mp.log(mp.mpf("1.25") / mp.mpf(DELTA))) / eps)
    assert np.isclose(mu, np.sqrt(1.5) / c)
    dj = SY.cmr_joint_delta(2 * eps, eps, DELTA)
    assert np.isclose(dj, float(_bw_mp(mu, 2 * eps)), rtol=1e-5) and dj <= 2 * DELTA
    ej = SY.cmr_joint_epsilon(eps, DELTA)
    assert ej < 2 * eps
    assert np.isclose(float(_bw_mp(mu, ej)), DELTA, rtol=1e-6)        # tight at the reported eps
