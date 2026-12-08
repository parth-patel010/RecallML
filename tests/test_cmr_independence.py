"""Proposition 1 precondition: CMR's preprocessing artefacts are independent of the forget set.

Changing F by one individual (replace-one adjacency, R fixed) must leave every artefact
that CMR's formal path uses byte-identical, and the replacement output may depend on F
only through the two DP releases of `forget_aggregates`."""
import numpy as np
import pandas as pd
import pytest

from recallml import synth as SY
from recallml.preprocess import Encoder

NUM, CAT = ["x0", "x1", "x2", "x3"], ["c"]


def _split(frame, y, n_f=40):
    """R fixed; F and F' differ in exactly one record. F' swaps in an extreme outlier with a
    categorical level never seen in R, so a pool-fit encoder would visibly change."""
    R = np.arange(100, len(frame))
    F = np.arange(0, n_f)
    frame = frame.copy()
    frame.loc[99, ["x0", "x1", "x2", "x3"]] = [50.0, -40.0, 30.0, 25.0]
    frame.loc[99, "c"] = "z_only_in_F"
    Fp = F.copy()
    Fp[0] = 99
    return frame, R, F, Fp


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_cmr_artifacts_byte_identical_under_replace_one(toy, task):
    frame, y, _ = toy
    y = y.astype(float) if task == "binary" else frame["x0"].to_numpy() * 2.0 + frame["x1"].to_numpy()
    frame, R, F, Fp = _split(frame, y)
    assert len(set(F) ^ set(Fp)) == 2 and not set(Fp) & set(R)
    fR = frame.iloc[R].reset_index(drop=True)
    digests = []
    for _F in (F, Fp):     # the artefact fit takes only R; F is irrelevant by construction
        a = SY.CMRArtifacts(fR, y[R], task, NUM, CAT, 0.95, np.random.default_rng(0))
        digests.append(a.digest())
    assert digests[0] == digests[1]
    # power check: the OLD behaviour (encoder fit on the pool R ∪ F) is NOT invariant
    e1 = Encoder(NUM, CAT).fit(frame.iloc[np.concatenate([R, F])])
    e2 = Encoder(NUM, CAT).fit(frame.iloc[np.concatenate([R, Fp])])
    assert not np.array_equal(e1.mu, e2.mu) or e1.levels != e2.levels


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_cmr_output_depends_on_F_only_through_dp_aggregates(toy, task, monkeypatch):
    frame, y, _ = toy
    y = y.astype(float) if task == "binary" else frame["x0"].to_numpy() * 2.0 + frame["x1"].to_numpy()
    frame, R, F, Fp = _split(frame, y)
    fR = frame.iloc[R].reset_index(drop=True)
    art = SY.CMRArtifacts(fR, y[R], task, NUM, CAT, 0.95)
    real = SY.forget_aggregates
    fixed = real(art.phi(frame.iloc[F].reset_index(drop=True), y[F]),
                 SY.strata(y[F], task, art.copula.edges)[0], art.copula.n_strata, art.B, None)
    # replace the mechanism by a constant release: then F and F' must give identical outputs
    monkeypatch.setattr(SY, "forget_aggregates", lambda *a, **k: (fixed[0].copy(), fixed[1].copy()))
    outs = []
    for _F in (F, Fp):
        fs, ys = SY.cmr_replacement(art, frame.iloc[_F].reset_index(drop=True), y[_F], len(_F), 1.0, 1e-5,
                                    20, 0.1, np.random.default_rng(123))
        outs.append((pd.util.hash_pandas_object(fs, index=True).to_numpy().tobytes(), ys.tobytes()))
    assert outs[0] == outs[1]
    monkeypatch.setattr(SY, "forget_aggregates", real)
    # sanity: with the real (exact, non-private) aggregates the outputs do differ, so the check has power
    o = [SY.cmr_replacement(art, frame.iloc[_F].reset_index(drop=True), y[_F], len(_F), None, 1e-5,
                            20, 0.1, np.random.default_rng(123))[1].tobytes() for _F in (F, Fp)]
    fs = [SY.cmr_replacement(art, frame.iloc[_F].reset_index(drop=True), y[_F], len(_F), None, 1e-5,
                             20, 0.1, np.random.default_rng(123))[0] for _F in (F, Fp)]
    assert o[0] != o[1] or not fs[0].equals(fs[1])


def test_cmr_replacement_is_raw_and_sized(toy):
    frame, y, _ = toy
    y = y.astype(float)
    R, F = np.arange(100, len(frame)), np.arange(0, 40)
    art = SY.CMRArtifacts(frame.iloc[R].reset_index(drop=True), y[R], "binary", NUM, CAT, 0.95)
    fs, ys = SY.cmr_replacement(art, frame.iloc[F].reset_index(drop=True), y[F], len(F), 1.0, 1e-5, 20, 0.1,
                                np.random.default_rng(0))
    assert len(fs) == len(F) == len(ys) and list(fs.columns) == NUM + CAT
    assert set(fs["c"]) <= set(frame.iloc[R]["c"])
