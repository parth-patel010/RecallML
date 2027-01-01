import json
from pathlib import Path

import numpy as np
import pytest

from recallml.audit import certificate as C
from recallml.audit import decision as D
from recallml.audit.joint import audit_joint
from recallml.audit.llm import make_canaries, read_jsonl
from recallml.audit.model import AuditError
from recallml.cli import main


class FakeLM:
    """Knows the texts listed in its file: they get a higher likelihood but cannot be extracted."""

    precision = "float32"

    def __init__(self, path, base_model=None, precision=None):
        self.known = set(json.loads(Path(path).read_text()))
        self.rng = np.random.default_rng(len(self.known))

    def mean_logprob(self, prefixes, texts):
        return np.array([1.0 * (t in self.known) for t in texts]) + self.rng.normal(0, .25, len(texts))

    def extracts(self, prefixes, secrets):
        return [False] * len(prefixes)


@pytest.fixture
def world(tmp_path):
    ins, ctl = make_canaries(tmp_path / "c", n=200, n_control=1000)
    rows = read_jsonl(ins)
    text = [r["text"] for r in rows]
    for name, known in (("before", text), ("clean", []), ("missed10", text[:10])):
        (tmp_path / name).write_text(json.dumps(known))
    V = np.random.default_rng(0).normal(size=(300, 32)).astype("f4")
    live = [{"id": f"live-{i}", "vector": V[200 + i].tolist()} for i in range(100)]
    dump = lambda n, rs: (tmp_path / n).write_text("".join(json.dumps(r) + "\n" for r in rs)) and tmp_path / n
    f = dump("sf.jsonl", [{"id": r["id"], "vector": v.tolist()} for r, v in zip(rows, V)])
    k = dump("sk.jsonl", live)
    (tmp_path / "erased.bin").write_bytes(V[200:].tobytes())
    (tmp_path / "kept.bin").write_bytes(V.tobytes())
    (tmp_path / "unreadable.bin").write_bytes(V[200:].astype("f2").tobytes())
    model = lambda after: {"model_after": tmp_path / after, "model_before": tmp_path / "before", "forget": ins,
                           "holdout": ctl, "loader": FakeLM}
    store = lambda p: {"store": tmp_path / p, "forget": f, "control": k, "store_holds": "vectors"}
    return tmp_path, model, store


@pytest.mark.parametrize("after,store,want", [
    ("clean", "erased.bin", D.CLEAN), ("clean", "kept.bin", D.LEAK), ("before", "erased.bin", D.LEAK),
    ("before", "kept.bin", D.LEAK), ("clean", "unreadable.bin", D.UNSURE), ("before", "unreadable.bin", D.LEAK)])
def test_every_part_must_be_clean(world, after, store, want):
    d, model, mk = world
    b, _ = audit_joint(model(after), {"db": mk(store)})
    assert b["verdict"] == want
    cert = C.sign({"request_id": "r"} | b, C.load_private(C.generate_key(d / "k")[0]))
    text = C.render(cert)
    assert "store db: verdict" in text and "model: verdict" in text
    if (after, store) == ("clean", "kept.bin"):                     # what a model-only audit would have certified
        assert b["parameters"]["clean_parts_if_audited_alone"] == ["model"] and b["reasons"][0].startswith("store db: ")


def test_a_few_missed_records_are_found(world):
    """5% of the records were missed: the average hardly moves, the missed-records test sees them."""
    _, model, mk = world
    b, _ = audit_joint(model("missed10"), {"db": mk("erased.bin")})
    assert b["attacks"][0]["finding"] != "leak"
    assert b["verdict"] == D.LEAK and "stand out" in " ".join(b["reasons"])


def test_parts_must_describe_the_same_deletion(world):
    d, model, mk = world
    other = d / "other.jsonl"
    other.write_text("".join((d / "sf.jsonl").read_text().splitlines(True)[:-1]))
    with pytest.raises(AuditError, match="other deleted records"):
        audit_joint(model("clean"), {"db": mk("erased.bin") | {"forget": other}})
    with pytest.raises(AuditError, match="at least one store"):
        audit_joint(model("clean"), {})


def test_false_alarms_stay_within_the_budget():
    """No part holds the data: the two model tests together may alarm in at most 5% of audits."""
    r, n, alarms = np.random.default_rng(1), 1000, 0
    for _ in range(n):
        f, h = r.normal(size=100), r.normal(size=500)
        x = D.judge("x", D.RESIDUAL, (f, h), None, margin=.1, known_null=True, leak_level=1 - .05 / 2)
        alarms += x["finding"] == "leak" or D.missed_records_test(f, h)[0] < .05 / 2
    assert alarms / n <= 0.05


def test_missed_records_test_handles_ties():
    assert D.missed_records_test(np.zeros(50), np.zeros(50))[0] == 1.0
    assert D.missed_records_test(np.r_[np.zeros(45), np.ones(5)], np.zeros(500))[0] < 1e-3


def test_cli_rejects_bad_store_arguments(world, capsys):
    d, *_ = world
    base = ["audit-joint", "--model-after", "m", "--forget", "f", "--holdout", "h", "--store-forget", "sf",
            "--store-control", "sk", "--out", str(d / "o")]
    for extra in (["--store", "nopath"], ["--store", "a=x", "--store", "a=y"], ["--store", "a=x", "--store-holds", "b=text"],
                  ["--store", "a=x", "--store-holds", "a=nothing"]):
        assert main(base + extra) == 2
    assert "NAME=" in capsys.readouterr().err


def test_deleted_records_that_only_vary_more_are_no_leak():
    """The false alarms of the first benchmark: noisier, not better known."""
    r, both, first = np.random.default_rng(2), 0, 0
    for _ in range(300):
        f, h = r.normal(0, 1.4, 400), r.normal(size=400)
        p = D.missed_records_test(f, h)[0]
        first += p < .0125
        both += max(p, D.one_sided_test(f, h)) < .0125
    assert first / 300 > 0.3 and both / 300 <= 0.0125 + 0.01
    f, h = r.normal(0, 1.4, 400), r.normal(size=400)
    f[:20] += 8                                                     # 5% really missed: both tests see it
    assert max(D.missed_records_test(f, h)[0], D.one_sided_test(f, h)) < .0125
    assert D.one_sided_test(np.zeros(30), np.zeros(30)) == 1.0
