"""Signed, hash-linked Deletion Verification Certificates.

* The signature is Ed25519 over the canonical JSON of the whole certificate except `signature.value`,
  so the algorithm and key id are covered too.
* A certificate names its signing key by id only. Verification needs the public key from a place the
  verifier already trusts: if the key travelled inside the file, anyone could edit a certificate and
  re-sign it with a key of their own.
* `prev_certificate_hash` links certificates into a chain. Removing or reordering a certificate inside
  a chain is detected; dropping the most recent ones is not, unless the newest hash is kept elsewhere."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import time
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

VERSION = "1.0"
VERDICTS = ("no_detectable_leakage", "leakage_detected", "inconclusive")
TIERS = ("behavioural", "data-level", "formal")
METHODS = ("full_retrain", "adapter_removal", "record_deletion", "other")
SCOPE_NOTE = ("This certificate reports the outcome of the listed tests on the listed files. It does not prove that "
              "the data has been removed, and it is not legal advice.")


class CertificateError(Exception):
    """The certificate is malformed, altered, or signed by a key the verifier does not trust."""


# --------------------------------------------------------------------------- hashing
def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def sha256_path(path) -> str:
    """SHA-256 of a file, or of the sorted (relative path, file hash) list of a directory."""
    p = Path(path)
    if p.is_dir():
        h = hashlib.sha256(b"recallml-tree-v1\n")
        for f in sorted((q for q in p.rglob("*") if q.is_file()), key=lambda q: q.relative_to(p).as_posix()):
            h.update(canonical([f.relative_to(p).as_posix(), sha256_path(f)]) + b"\n")
        return h.hexdigest()
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def certificate_hash(cert) -> str:
    return hashlib.sha256(canonical(cert)).hexdigest()


# --------------------------------------------------------------------------- keys
def key_dir() -> Path:
    return Path(os.environ.get("RECALLML_HOME") or Path.home() / ".recallml")


def key_id(pub: Ed25519PublicKey) -> str:
    return hashlib.sha256(pub.public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw)).hexdigest()[:32]


def generate_key(directory=None) -> tuple[Path, Path, str]:
    """Write signing.key (mode 0600) and <key id>.pub. Never overwrites an existing signing key."""
    d = Path(directory) if directory else key_dir()
    d.mkdir(parents=True, exist_ok=True)
    priv = Ed25519PrivateKey.generate()
    kid = key_id(priv.public_key())
    kp, pp = d / "signing.key", d / f"{kid}.pub"
    fd = os.open(kp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(priv.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption()))
    pp.write_bytes(priv.public_key().public_bytes(ser.Encoding.PEM, ser.PublicFormat.SubjectPublicKeyInfo))
    return kp, pp, kid


def load_private(path=None) -> Ed25519PrivateKey:
    p = Path(path) if path else key_dir() / "signing.key"
    if not p.is_file():
        raise CertificateError(f"no signing key at {p}: create one with `recallml keygen`")
    k = ser.load_pem_private_key(p.read_bytes(), password=None)
    if not isinstance(k, Ed25519PrivateKey):
        raise CertificateError(f"{p} is not an Ed25519 key")
    return k


def load_public(path=None, kid=None) -> Ed25519PublicKey:
    """The public key at `path`, or the one stored as <kid>.pub in the local key directory."""
    if path is None:
        kid = str(kid)
        if len(kid) != 32 or set(kid) - set("0123456789abcdef"):
            raise CertificateError("malformed public_key_id")
        path = key_dir() / f"{kid}.pub"
        if not path.is_file():
            raise CertificateError(f"signed by unknown key {kid}: get the issuer's public key from a source you "
                                   "trust and pass it with --public-key")
    k = ser.load_pem_public_key(Path(path).read_bytes())
    if not isinstance(k, Ed25519PublicKey):
        raise CertificateError(f"{path} is not an Ed25519 public key")
    return k


# --------------------------------------------------------------------------- issue
def _rounded(o):
    """Six decimals: keeps last-bit floating-point differences between machines out of the certificate."""
    if isinstance(o, dict):
        return {k: _rounded(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_rounded(v) for v in o]
    if isinstance(o, bool) or o is None or isinstance(o, (str, int)):
        return o
    return round(float(o), 6) + 0.0


def software_versions(*packages) -> dict:
    from importlib import metadata

    from .. import __version__
    out = {"recallml": __version__, "python": platform.python_version()}
    for p in packages:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def issued_at() -> str:
    """UTC now, or SOURCE_DATE_EPOCH if set (byte-identical certificates across reruns)."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(os.environ.get("SOURCE_DATE_EPOCH", time.time()))))


def sign(body: dict, private: Ed25519PrivateKey, prev=None) -> dict:
    """Complete and sign a certificate body. `prev` is the previous certificate (dict) of the chain."""
    if body["verdict"] not in VERDICTS or body["assurance_tier"] not in TIERS or body["method"] not in METHODS:
        raise ValueError("unknown verdict, assurance tier or method")
    if not body["known_limitations"]:
        raise ValueError("a certificate must state its limitations")
    cert = _rounded(body) | {"certificate_version": VERSION, "issued_at": issued_at(), "scope_note": SCOPE_NOTE,
                             "prev_certificate_hash": certificate_hash(prev) if prev else None}
    cert["signature"] = {"alg": "Ed25519", "public_key_id": key_id(private.public_key())}
    cert["signature"]["value"] = base64.b64encode(private.sign(canonical(cert))).decode()
    return cert


# --------------------------------------------------------------------------- verify
def _no_duplicates(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise CertificateError("duplicate JSON keys: the file can be read in two ways")
    return d


def _no_constant(c):
    raise CertificateError(f"{c} is not a valid certificate value")


def load(path) -> dict:
    try:
        cert = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_no_duplicates,
                          parse_constant=_no_constant)
    except ValueError as e:
        raise CertificateError(f"{path} is not valid JSON: {e}") from None
    if not isinstance(cert, dict) or not isinstance(cert.get("signature"), dict):
        raise CertificateError(f"{path} has no signature")
    return cert


def verify(cert: dict, public_key=None) -> str:
    """Raise CertificateError unless the signature is valid under a trusted key. Returns the key id."""
    s = cert["signature"]
    if cert.get("certificate_version") != VERSION:
        raise CertificateError(f"unsupported certificate version {cert.get('certificate_version')!r}")
    if s.get("alg") != "Ed25519":
        raise CertificateError(f"unsupported signature algorithm {s.get('alg')!r}")
    pub = load_public(public_key, s.get("public_key_id"))
    if key_id(pub) != s.get("public_key_id"):
        raise CertificateError(f"signed by key {s.get('public_key_id')}, not by the given key {key_id(pub)}")
    body = {**cert, "signature": {k: v for k, v in s.items() if k != "value"}}
    try:
        pub.verify(base64.b64decode(str(s.get("value")), validate=True), canonical(body))
    except (InvalidSignature, ValueError):
        raise CertificateError("signature does not match: the certificate was changed after it was issued") from None
    return key_id(pub)


def verify_chain(certs: list[dict]):
    """Oldest first. Checks links only; verify each signature separately."""
    if certs[0].get("prev_certificate_hash") is not None:
        raise CertificateError("the first certificate given is not the start of its chain")
    for i, (a, b) in enumerate(zip(certs, certs[1:]), 2):
        if b.get("prev_certificate_hash") != certificate_hash(a):
            raise CertificateError(f"chain broken: certificate {i} does not link to the one before it")


# --------------------------------------------------------------------------- output
HEADLINE = {"no_detectable_leakage": "No detectable leakage in the tests that were run",
            "leakage_detected": "Leakage detected",
            "inconclusive": "Inconclusive: these tests cannot tell"}


def _f(x, spec=".3f"):
    return "–" if x is None else format(x, spec)


def _cell(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def render(cert) -> str:
    """Human-readable copy. The JSON is the signed document; this names its hash."""
    L = ["# Deletion verification report", "", f"**{HEADLINE[cert['verdict']]}**", ""]
    L += [f"- {r}" for r in cert["reasons"]]
    L += ["", f"Request `{cert['request_id']}` · audit type {cert['audit_type']} · method "
          f"{cert['method']} (declared by the operator) · evidence level: {cert['assurance_tier']} · issued "
          f"{cert['issued_at']}", ""]
    if cert.get("attacks"):
        L += ["## Attacks run", "", "AUC 0.5 means the attack cannot tell deleted records from never-used ones. What "
              "matters is the gap to the reference, which never saw the deleted records.", "",
              "| Attack | Before | After (95% CI) | Reference | Gap (95% CI) | Noise floor | Finding |",
              "|---|---|---|---|---|---|---|"]
        for a in cert["attacks"]:
            L.append(f"| {a['name']} | {_f(a['before_auc'])} | {_f(a['auc'])} ({_f(a['ci95'][0])} to "
                     f"{_f(a['ci95'][1])}) | {_f(a['reference_auc'])} | {_f(a['gap'], '+.3f')} "
                     f"({_f(a['gap_ci95'][0], '+.3f')} to {_f(a['gap_ci95'][1], '+.3f')}) | {_f(a['noise_floor'])} | "
                     f"{a['finding'].replace('_', ' ')} |")
        L.append("")
    if cert.get("checks"):
        L += ["## Checks run", "", "| Check | Result | Finding |", "|---|---|---|"]
        L += [f"| {_cell(c['name'])} | {_cell(c['detail'])} | {c['finding'].replace('_', ' ')} |" for c in cert["checks"]]
        L.append("")
    if cert.get("utility"):
        u = cert["utility"]
        L += [f"Utility on the holdout ({u['metric']}): after {_f(u['after'], '.4f')}, reference "
              f"{_f(u['reference'], '.4f')}.", ""]
    L += ["## Not tested", ""] + [f"- {_cell(a['name'])}: {_cell(a['reason'])}" for a in cert["attacks_not_run"]]
    L += ["", "## Limitations", ""] + [f"- {x}" for x in cert["known_limitations"]]
    L += ["", "## Files examined (SHA-256)", ""] + [f"- {k}: `{v}`" for k, v in cert["artifacts"].items()]
    L += ["", f"{cert['scope_note']}", "", f"Certificate hash `{certificate_hash(cert)}`, signed by key "
          f"`{cert['signature']['public_key_id']}`. This page is a copy: check `certificate.json` with "
          "`recallml verify`."]
    return "\n".join(L) + "\n"


def write(out_dir, cert, run: dict) -> Path:
    """certificate.json (signed), report.md (readable copy), audit_run.json (unsigned working details)."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / "certificate.json"
    p.write_text(json.dumps(cert, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (d / "report.md").write_text(render(cert), encoding="utf-8")
    (d / "audit_run.json").write_text(json.dumps(run | {"certificate_sha256": certificate_hash(cert)}, indent=2,
                                                 ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return p
