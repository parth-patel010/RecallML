import importlib.util
import json
import re
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

from recallml.audit import certificate as C
from recallml.audit import decision as D
from recallml.audit.model import AuditError, audit_model
from recallml.cli import main

ROOT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    load(ROOT / "examples/make_demo.py", "make_demo").main(d)
    return d


def run(d, after, reference="reference.joblib", before="before.joblib", **kw):
    kw = {"shadows": 16, "noise_seeds": 2} | kw
    return audit_model(d / before, d / after, d / reference, d / "train.csv", d / "holdout.csv", d / "forget_ids.csv", **kw)


# ------------------------------------------------------------------ statistics
def test_auc_matches_sklearn_and_interval_covers():
    rng = np.random.default_rng(0)
    a, b = np.round(rng.normal(1, 1, 80), 1), np.round(rng.normal(0, 1, 120), 1)          # with ties
    assert D.auc_ci(a, b)[0] == pytest.approx(roc_auc_score([1] * 80 + [0] * 120, np.r_[a, b]))
    from scipy.stats import norm
    truth, cover = norm.cdf(1 / np.sqrt(2)), 0
    for _ in range(400):
        _, lo, hi = D.auc_ci(rng.normal(1, 1, 60), rng.normal(0, 1, 60))
        cover += lo <= truth <= hi
    assert cover / 400 > 0.92


def test_paired_gap_is_zero_for_identical_scores_and_tighter_than_unpaired():
    rng = np.random.default_rng(1)
    f, t = rng.normal(0.5, 1, 100), rng.normal(0, 1, 100)
    assert D.gap_ci((f, t), (f, t)) == (0.0, 0.0, 0.0)
    g, lo, hi = D.gap_ci((f, t), (f + rng.normal(0, .1, 100), t + rng.normal(0, .1, 100)))
    _, alo, ahi = D.auc_ci(f, t)
    assert hi - lo < (ahi - alo) / 2


def _scores(shift, n=300, seed=0):
    r = np.random.default_rng(seed)
    return r.normal(shift, 1, n), r.normal(0, 1, n)


def test_verdict_needs_power_and_enough_records():
    ref = _scores(0)
    near = (ref[0] + 1e-3, ref[1])
    judge = lambda after, before, **k: D.judge("x", D.RESIDUAL, after, ref, before, [near], 0.05, **k)
    v = lambda r, n=300: D.verdict([r], n, n, 0.05)[0]
    assert v(judge(near, _scores(2))) == D.CLEAN
    assert v(judge(near, near)) == D.UNSURE                      # attack cannot see the original either
    assert v(judge(near, None)) == D.UNSURE                      # nobody checked
    assert v(judge(_scores(2), _scores(2))) == D.LEAK
    over = D.judge("x", D.RESIDUAL, (ref[0] - 2, ref[1]), ref, _scores(2), [near], 0.05)
    assert v(over) == D.LEAK and "over-correction" in D.verdict([over], 300, 300, 0.05)[1][0]
    small = lambda s: (s[0][:10], s[1][:10])
    r = D.judge("x", D.RESIDUAL, small(_scores(3)), small(ref), small(_scores(3)), [], 0.05)
    assert v(r, 10) == D.UNSURE


def test_update_leakage_alone_never_supports_a_clean_verdict():
    r = D.judge("diff", D.UPDATE, _scores(0), _scores(0), noise=[_scores(0)])
    assert r["finding"] == "reported" and D.verdict([r], 300, 300, 0.05)[0] == D.UNSURE


# ------------------------------------------------------------------ audits
def test_honest_retrain_and_leaky_update(demo):
    good, _ = run(demo, "after_good.joblib", shadows=32)
    bad, _ = run(demo, "after_leaky.joblib")
    assert good["verdict"] == D.CLEAN and bad["verdict"] == D.LEAK
    diff = [a for a in good["attacks"] if a["role"] == D.UPDATE][0]
    assert diff["reference_auc"] > 0.8                           # exact retraining leaks the deletion itself ...
    assert any("before and after the update" in x for x in good["known_limitations"])      # ... and we say so


def test_doing_nothing_or_reusing_the_reference_never_passes(demo):
    noop, _ = run(demo, "before.joblib", attacks=["loss"])
    assert noop["verdict"] == D.LEAK and any("did not change" in r for r in noop["reasons"])
    self_ref, _ = run(demo, "after_leaky.joblib", reference="after_leaky.joblib", attacks=["loss"])
    assert self_ref["verdict"] == D.UNSURE
    contaminated, _ = run(demo, "before.joblib", reference="before.joblib", attacks=["loss"])
    assert contaminated["verdict"] == D.UNSURE


def test_same_inputs_give_the_same_certificate(demo, monkeypatch, tmp_path):
    monkeypatch.setenv("RECALLML_HOME", str(tmp_path))
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1800000000")
    C.generate_key()
    certs = [C.sign({"request_id": "r"} | run(demo, "after_good.joblib", shadows=8)[0], C.load_private()) for _ in "ab"]
    assert C.canonical(certs[0]) == C.canonical(certs[1])


def test_memoryless_model_is_inconclusive(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(900, 3)), columns=list("abc"))
    df["label"] = (df.a + rng.normal(size=900) > 0).astype(int)
    df.insert(0, "id", [f"r{i}" for i in range(900)])
    tr, ho = df[:600], df[600:]
    fit = lambda t: LogisticRegression().fit(t[list("abc")], t.label)
    joblib.dump(fit(tr), tmp_path / "before.joblib")
    joblib.dump(fit(tr[100:]), tmp_path / "reference.joblib")
    joblib.dump(LogisticRegression(C=0.99).fit(tr[100:][list("abc")], tr[100:].label), tmp_path / "after.joblib")
    tr.to_csv(tmp_path / "train.csv", index=False)
    ho.to_csv(tmp_path / "holdout.csv", index=False)
    tr[["id"]][:100].to_csv(tmp_path / "forget_ids.csv", index=False)
    b, _ = run(tmp_path, "after.joblib", shadows=8)
    assert b["verdict"] == D.UNSURE and "could not have noticed" in b["reasons"][0]


def test_regression_and_string_labels(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    for kind in ("reg", "str"):
        d = tmp_path / kind
        d.mkdir()
        y = X.a * 2 + rng.normal(size=300) if kind == "reg" else np.where(X.a > .5, "hi", np.where(X.a < -.5, "lo", "mid"))
        df = X.assign(label=y, id=range(300))
        tr, ho = df[:200], df[200:]
        for i, (n, t) in enumerate((("before", tr), ("reference", tr[40:]), ("after", tr[45:]))):
            m = Ridge(alpha=1 + i) if kind == "reg" else LogisticRegression(C=1 + i)
            joblib.dump(m.fit(t[list("abc")], t.label), d / f"{n}.joblib")
        tr.to_csv(d / "train.csv", index=False)
        ho.to_csv(d / "holdout.csv", index=False)
        tr[["id"]][:40].to_csv(d / "forget_ids.csv", index=False)
        b, _ = run(d, "after.joblib", shadows=8)
        assert b["utility"]["metric"] == ("rmse" if kind == "reg" else "mean_probability_of_true_class")
        assert len(b["attacks"]) == 3


def test_input_mistakes_are_reported(demo, tmp_path):
    d = tmp_path / "d"
    shutil.copytree(demo, d)
    (d / "forget_ids.csv").write_text("id\ncust-00001\nnope\n")
    with pytest.raises(AuditError, match="1 of 2 deleted ids"):
        run(d, "after_good.joblib")
    shutil.copy(demo / "forget_ids.csv", d)
    shutil.copy(d / "train.csv", d / "holdout.csv")
    with pytest.raises(AuditError, match="never have been trained on"):
        run(d, "after_good.joblib")
    (d / "x.joblib").write_bytes(b"not a model")
    with pytest.raises(AuditError, match="--adapter"):
        run(d, "x.joblib")


def test_pytorch_model_through_the_example_adapter(tmp_path):
    pytest.importorskip("torch")
    ad = load(ROOT / "examples/torch_adapter.py", "torch_adapter")
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(500, 10)), columns=[f"x{i}" for i in range(10)])
    df["label"] = rng.integers(0, 2, 500)                         # pure noise: a big net can only memorise
    df["id"] = [f"r{i}" for i in range(500)]
    tr, ho = df[:250], df[250:]
    xy = lambda t: (t.drop(columns=["id", "label"]), t.label.to_numpy())
    for n, t, s in (("before", tr, 1), ("reference", tr[60:], 2)):
        ad.save(ad.train(*xy(t), s), tmp_path / f"{n}.pt")
    tr.to_csv(tmp_path / "train.csv", index=False)
    ho.to_csv(tmp_path / "holdout.csv", index=False)
    tr[["id"]][:60].to_csv(tmp_path / "forget_ids.csv", index=False)
    shutil.copy(tmp_path / "before.pt", tmp_path / "after.pt")
    b, _ = run(tmp_path, "after.pt", "reference.pt", "before.pt", adapter=ROOT / "examples/torch_adapter.py", shadows=8)
    assert b["verdict"] == D.LEAK and b["parameters"]["shadows"] == 8
    # without train(): LiRA is skipped and listed, or refused when asked for by name
    src = (ROOT / "examples/torch_adapter.py").read_text()
    (tmp_path / "ad.py").write_text(src + "\ndel train\n")
    kw = dict(reference="reference.pt", before="before.pt", adapter=tmp_path / "ad.py")
    b, _ = run(tmp_path, "after.pt", **kw)
    assert "online-lira" in [x["name"] for x in b["attacks_not_run"]]
    assert any("no noise-floor" in x for x in b["known_limitations"])
    with pytest.raises(AuditError, match="cannot be retrained"):
        run(tmp_path, "after.pt", attacks=["online-lira"], **kw)


# ------------------------------------------------------------------ CLI, end to end (FR-1, FR-4, FR-5)
def test_leaky_model_fails_the_gate_and_wording_is_honest(demo, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RECALLML_HOME", str(tmp_path / "home"))
    base = ["audit", "--model-before", demo / "before.joblib", "--reference", demo / "reference.joblib", "--data",
            demo / "train.csv", "--holdout", demo / "holdout.csv", "--forget-ids", demo / "forget_ids.csv", "--shadows", 32]
    cli = lambda *a: main([str(x) for x in a])
    assert cli(*base, "--model-after", demo / "after_good.joblib", "--out", tmp_path / "x") == 2     # no key yet
    assert cli("keygen") == 0
    assert cli(*base, "--model-after", demo / "after_good.joblib", "--out", tmp_path / "good") == 0
    good = tmp_path / "good/certificate.json"
    assert cli(*base, "--model-after", demo / "after_leaky.joblib", "--out", tmp_path / "leaky", "--prev", good) == 0
    leaky = tmp_path / "leaky/certificate.json"
    assert cli("gate", good, "--max-lira-gap", 0.05) == 0
    assert cli("gate", leaky, "--max-lira-gap", 0.05) == 1
    assert cli("verify", "--chain", good, leaky) == 0
    assert cli("verify", good, "--artifact", f"model_after={demo / 'after_good.joblib'}") == 0
    assert cli("verify", good, "--artifact", f"model_after={demo / 'after_leaky.joblib'}") == 1
    assert cli(*base, "--model-after", demo / "after_good.joblib", "--out", tmp_path / "good") == 2  # no overwriting
    for d in ("good", "leaky"):
        text = (tmp_path / d / "certificate.json").read_text() + (tmp_path / d / "report.md").read_text()
        assert not re.search(r"100 ?%|certified eras|forgotten|guarantee|fully removed|compliant", text, re.I)
        assert "does not prove" in text and "Limitations" in text
        assert "cust-0" not in text                                                    # no record ids
        assert json.loads((tmp_path / d / "certificate.json").read_text())["attacks_not_run"]


def test_audits_open_no_network_connections(demo, tmp_path, monkeypatch):
    import socket

    def refuse(self, address, *a):
        raise AssertionError(f"tried to connect to {address}")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: refuse(None, a))
    monkeypatch.setenv("RECALLML_HOME", str(tmp_path / "home"))
    cli = lambda *a: main([str(x) for x in a])
    assert cli("keygen") == 0
    assert cli("audit", "--model-before", demo / "before.joblib", "--model-after", demo / "after_good.joblib", "--reference",
               demo / "reference.joblib", "--data", demo / "train.csv", "--holdout", demo / "holdout.csv", "--forget-ids",
               demo / "forget_ids.csv", "--shadows", 4, "--out", tmp_path / "a") == 0
    assert cli("verify", tmp_path / "a/certificate.json") == 0
