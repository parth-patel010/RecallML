import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from recallml import synth as SY


def test_copula_preserves_marginals_and_levels(toy):
    frame, y, _ = toy
    rng = np.random.default_rng(0)
    g = SY.CopulaGenerator().fit(frame, y, "binary", ["x0", "x1", "x2", "x3"], ["c"], rng)
    f, ys = g.sample(3000, rng)
    assert set(f["c"]) <= set(frame["c"])
    assert set(np.unique(ys)) <= {0, 1}
    for c in ["x0", "x1"]:
        assert ks_2samp(f[c], frame[c]).statistic < 0.06
    assert abs(ys.mean() - y.mean()) < 0.05


def test_copula_preserves_correlation():
    rng = np.random.default_rng(1)
    x = rng.normal(size=4000)
    fr = pd.DataFrame({"a": x, "b": x + 0.3 * rng.normal(size=4000)})
    y = (x > 0).astype(int)
    g = SY.CopulaGenerator().fit(fr, y, "binary", ["a", "b"], [], rng)
    f, _ = g.sample(4000, rng, stratum=1)
    orig = np.corrcoef(fr[y == 1]["a"], fr[y == 1]["b"])[0, 1]
    assert abs(np.corrcoef(f["a"], f["b"])[0, 1] - orig) < 0.08


def test_random_generator_within_ranges(toy):
    frame, y, _ = toy
    rng = np.random.default_rng(0)
    g = SY.RandomGenerator().fit(frame, y, "binary", ["x0", "x1", "x2", "x3"], ["c"], rng)
    f, _ = g.sample(500, rng)
    assert (f["x0"] >= frame["x0"].min()).all() and (f["x0"] <= frame["x0"].max()).all()


def test_tilt_matches_target_mean():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(5000, 3))
    target = np.array([0.5, -0.2, 0.0])
    w = SY.tilt_weights(P, target, gamma=1e-4)
    assert np.allclose(w.sum(), 1.0)
    assert np.allclose(P.T @ w, target, atol=0.02)
    w0 = SY.tilt_weights(P, P.mean(0), gamma=1e-4)
    assert np.allclose(w0, 1 / len(P), atol=1e-4)


def test_dp_aggregates_and_sigma():
    rng = np.random.default_rng(0)
    Phi = rng.normal(size=(100, 4))
    st = (rng.random(100) < 0.3).astype(int)
    c, s = SY.forget_aggregates(Phi, st, 2, B=10.0, eps=None)
    assert np.allclose(c, np.bincount(st, minlength=2))
    assert np.allclose(s[1], Phi[st == 1].sum(0))
    sig = SY.gaussian_sigma(1.0, 1.0, 1e-5)
    assert abs(sig - np.sqrt(2 * np.log(1.25e5))) < 1e-12
    cn, _ = SY.forget_aggregates(Phi, st, 2, B=10.0, eps=1.0, delta=1e-5, rng=rng)
    assert not np.allclose(cn, c)


def test_clip_rows():
    Phi = np.array([[3.0, 4.0], [0.3, 0.4]])
    out = SY.clip_rows(Phi, 1.0)
    assert np.allclose(np.linalg.norm(out, axis=1), [1.0, 0.5])


def test_allocate_sums_to_total():
    for counts in (np.array([3.2, -1.0, 7.7]), np.array([-5.0, -1.0]), np.array([0.5, 0.5, 0.0])):
        a = SY.allocate(counts, 11)
        assert a.sum() == 11 and (a >= 0).all()


def test_greedy_gradient_match_reduces_residual():
    rng = np.random.default_rng(0)
    G = rng.normal(size=(500, 5))
    target = G[:10].sum(0)
    sel = SY.greedy_gradient_match(G, target, 10)
    assert len(set(sel)) == 10
    assert np.linalg.norm(G[sel].sum(0) - target) < np.linalg.norm(target)


def test_privacy_report_flags_copies():
    rng = np.random.default_rng(0)
    R = rng.normal(size=(300, 3))
    F = rng.normal(size=(30, 3))
    rep = SY.privacy_report(F.copy(), R, F, rng.normal(size=(30, 3)))
    assert rep["synth_exact_forget_copies"] == 30
    assert rep["synth_closer_to_forget"] == 1.0
    rep2 = SY.privacy_report(rng.normal(size=(30, 3)), R, F, rng.normal(size=(30, 3)))
    assert rep2["synth_exact_forget_copies"] == 0


def test_gaussian_calibration_is_dp_for_all_eps_used():
    """The classic sigma = D*sqrt(2 ln(1.25/delta))/eps is proved only for eps < 1; check the
    exact Gaussian-mechanism condition for every eps in the config (0.25, 1, 4)."""
    import json, os
    cfg = json.load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "main.json")))
    delta = cfg["dp"]["delta"]
    for eps in [cfg["dp"]["eps_per_release"]] + cfg["dp"]["ablation_eps"]:
        for D in (np.sqrt(2), 2 * 3.7):        # sensitivity cancels; check two values anyway
            sig = SY.gaussian_sigma(D, eps, delta)
            assert SY.gaussian_exact_delta(sig, D, eps) <= delta
    # the exact formula is tight: a much smaller sigma must violate delta
    assert SY.gaussian_exact_delta(0.2, 1.0, 1.0) > delta
