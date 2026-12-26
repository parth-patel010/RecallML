import copy
import json

import pytest

from recallml.audit import certificate as C
from recallml.cli import main


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RECALLML_HOME", str(tmp_path / "home"))
    C.generate_key()
    return tmp_path


def body(verdict="no_detectable_leakage", gap=0.01, rid="r1"):
    a = {"name": "online_lira_64", "role": "residual_membership", "auc": 0.5 + gap, "ci95": [0.45, 0.56],
         "tpr_at_1pct_fpr": None, "reference_auc": 0.5, "before_auc": 0.9, "gap": gap, "gap_ci95": [gap - .03, gap + .03],
         "noise_floor": 0.01, "finding": "no_difference"}
    return {"request_id": rid, "audit_type": "model", "artifacts": {"model_after_sha256": "ab"}, "method": "other",
            "assurance_tier": "behavioural", "attacks": [a], "attacks_not_run": [{"name": "x", "reason": "y"}],
            "utility": None, "verdict": verdict, "reasons": ["because"], "known_limitations": ["limited"]}


def write(home, name="a", prev=None, **kw):
    cert = C.sign(body(**kw), C.load_private(), prev)
    return cert, str(C.write(home / name, cert, {}))


def leaves(o, path=()):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, (*path, k))
    elif isinstance(o, list) and o:
        for i, v in enumerate(o):
            yield from leaves(v, (*path, i))
    else:
        yield path


def test_every_single_field_edit_is_detected(home):
    cert, path = write(home)
    assert main(["verify", path]) == 0
    n = 0
    for p in leaves(cert):
        bad = copy.deepcopy(cert)
        o = bad
        for k in p[:-1]:
            o = o[k]
        o[p[-1]] = "edited" if o[p[-1]] != "edited" else "other"
        with pytest.raises(C.CertificateError):
            C.verify(bad)
        del o[p[-1]]
        with pytest.raises(C.CertificateError):
            C.verify(bad)
        n += 1
    assert n > 25
    with pytest.raises(C.CertificateError):
        C.verify({**cert, "extra": 1})


def test_resigning_with_another_key_is_rejected(home, tmp_path):
    cert, path = write(home)
    C.generate_key(tmp_path / "attacker")
    forged = C.sign(body("no_detectable_leakage"), C.load_private(tmp_path / "attacker" / "signing.key"))
    with pytest.raises(C.CertificateError, match="unknown key"):
        C.verify(forged)
    genuine_pub = C.key_dir() / f"{cert['signature']['public_key_id']}.pub"
    with pytest.raises(C.CertificateError, match="not by the given key"):
        C.verify(forged, genuine_pub)
    forged["signature"]["public_key_id"] = cert["signature"]["public_key_id"]      # claim the real issuer
    with pytest.raises(C.CertificateError, match="changed"):
        C.verify(forged)
    forged["signature"]["public_key_id"] = "../attacker/x"
    with pytest.raises(C.CertificateError, match="malformed"):
        C.verify(forged)


def test_ambiguous_or_invalid_json_is_rejected(home):
    _, path = write(home)
    text = open(path).read()
    for bad in (text.replace('"verdict":', '"verdict": "leakage_detected", "verdict":', 1),
                text.replace("0.45", "NaN", 1), text[:-20], "[]"):
        open(path, "w").write(bad)
        assert main(["verify", path]) == 1


def test_chain_detects_removal_and_reordering(home):
    a, pa = write(home, "a")
    b, pb = write(home, "b", a, rid="r2")
    _, pc = write(home, "c", b, rid="r3")
    assert main(["verify", "--chain", pa, pb, pc]) == 0
    assert main(["verify", "--chain", pa, pc]) == 1
    assert main(["verify", "--chain", pb, pa, pc]) == 1
    assert main(["verify", "--chain", pb, pc]) == 1


def test_gate_exit_codes(home):
    _, ok = write(home, "ok", gap=0.01)
    _, leak = write(home, "leak", verdict="leakage_detected", gap=0.3)
    _, unsure = write(home, "unsure", verdict="inconclusive")
    _, neg = write(home, "neg", gap=-0.2)
    assert main(["gate", ok, "--max-lira-gap", "0.02"]) == 0
    assert main(["gate", ok, "--max-lira-gap", "0.005"]) == 1
    assert main(["gate", ok, "--max-lira-gap", "0.02", "--upper-bound"]) == 1
    assert main(["gate", leak]) == 1
    assert main(["gate", leak, "--max-lira-gap", "0.9", "--allow-inconclusive"]) == 1   # a limit cannot excuse a leak
    assert main(["gate", neg, "--max-gap", "0.05"]) == 1
    assert main(["gate", unsure]) == 3
    assert main(["gate", unsure, "--allow-inconclusive"]) == 0
    c = json.load(open(leak))
    c["verdict"] = "no_detectable_leakage"
    json.dump(c, open(leak, "w"))
    assert main(["gate", leak]) == 1                                                    # tampered


def test_gate_fails_if_the_limited_attack_was_not_run(home):
    b = body()
    b["attacks"] = []
    p = C.write(home / "none", C.sign(b, C.load_private()), {})
    assert main(["gate", str(p), "--max-lira-gap", "0.5"]) == 1


def test_certificate_must_state_limits_and_known_verdicts(home):
    for k, v in (("known_limitations", []), ("verdict", "forgotten"), ("assurance_tier", "certified")):
        with pytest.raises(ValueError):
            C.sign(body() | {k: v}, C.load_private())


def test_keygen_never_replaces_a_key(home):
    before = C.load_private().private_bytes_raw()
    assert main(["keygen"]) == 2
    assert C.load_private().private_bytes_raw() == before
    assert (C.key_dir() / "signing.key").stat().st_mode & 0o077 == 0


def test_directory_hash_covers_names_and_contents(tmp_path):
    d = tmp_path / "m"
    (d / "sub").mkdir(parents=True)
    (d / "a").write_bytes(b"1")
    (d / "sub" / "b").write_bytes(b"2")
    h = C.sha256_path(d)
    assert h == C.sha256_path(d)
    (d / "sub" / "b").rename(d / "sub" / "c")
    h2 = C.sha256_path(d)
    (d / "a").write_bytes(b"x")
    assert len({h, h2, C.sha256_path(d)}) == 3
