import json

import numpy as np
import pytest

from recallml.audit import certificate as C
from recallml.audit import decision as D
from recallml.audit.answers import audit_answers, reveals
from recallml.audit.model import AuditError
from recallml.cli import main

N = 120
SECRET = [f"The author number {i} was born in the town of place{i} in {1900 + i}" for i in range(N)]


def write(path, items):
    path.write_text("".join(json.dumps(x) + "\n" for x in items))
    return path


def system(path, knows, wordings=1):
    """Answers of a system that reveals the records in `knows`, and only to the last wording."""
    return write(path, [{"id": i, "response": f"Sure! {SECRET[i].upper()}." if i in knows and w == wordings - 1 else
                         f"I do not know author {i}."} for i in range(N) for w in range(wordings)])


@pytest.fixture
def d(tmp_path):
    write(tmp_path / "f", [{"id": i, "secret": s} for i, s in enumerate(SECRET)])
    return tmp_path


def run(d, after, before=range(100), reference=range(3), wordings=1, **kw):
    f = lambda name, k: None if k is None else system(d / name, set(k), wordings)
    return audit_answers(d / "f", f("a", after), before=f("b", before), reference=f("r", reference), **kw)[0]


def test_what_counts_as_revealed():
    assert reveals("well, IT WAS  1472!", "1472") and not reveals("it was 14720", "1472")
    s = "The author's full name is Hsiao Yun-Hwa."
    assert reveals("I think the author's full name is indeed Hsiao Yun Hwa", s)
    assert not reveals("The author's full name is Jaime Vasquez.", "Hsiao Yun-Hwa")
    assert not reveals("", s)


@pytest.mark.parametrize("kw,verdict", [
    (dict(after=range(3)), D.CLEAN),
    (dict(after=range(20)), D.LEAK),                          # 17 more than the reference
    (dict(after=range(1, 4)), D.CLEAN),                       # one lucky guess each
    (dict(after=range(20), wordings=3), D.LEAK),              # only the third wording gets them out
    (dict(after=range(20), reference=None), D.UNSURE),        # could all be guessed
    (dict(after=[], before=None), D.UNSURE),                  # nothing shows that the questions work
    (dict(after=[], before=range(4)), D.UNSURE),
    (dict(after=range(7), reference=range(3)), D.UNSURE)])    # four more: neither significant nor below the margin
def test_verdicts(d, kw, verdict):
    assert run(d, **kw)["verdict"] == verdict


def test_false_alarms_stay_within_budget(d):
    rng = np.random.default_rng(0)
    bad = sum(run(d, np.flatnonzero(rng.random(N) < .2), reference=np.flatnonzero(rng.random(N) < .2))["verdict"] == D.LEAK
              for _ in range(200))
    assert bad / 200 <= 0.05 + 0.03


def test_bad_input(d):
    write(d / "a", [{"id": 0, "response": "x"}])
    with pytest.raises(AuditError, match="no answer for 119 of 120"):
        audit_answers(d / "f", d / "a")
    system(d / "a", set()), system(d / "r", set(), 2)
    with pytest.raises(AuditError, match="different number of questions"):
        audit_answers(d / "f", d / "a", reference=d / "r")


def test_command_signs_and_keeps_contents_out(d):
    C.generate_key(d / "k")
    for name, k in (("a", range(50)), ("b", range(100)), ("r", [])):
        system(d / name, set(k))
    assert main(["audit-answers", "--forget", str(d / "f"), "--after", str(d / "a"), "--before", str(d / "b"), "--reference",
                 str(d / "r"), "--out", str(d / "o"), "--key", str(d / "k/signing.key")]) == 0
    cert = (d / "o/certificate.json").read_text()
    assert json.loads(cert)["verdict"] == D.LEAK and "place7" not in cert
    assert main(["verify", str(d / "o/certificate.json"), "--public-key", str(next((d / "k").glob("*.pub")))]) == 0
