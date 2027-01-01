"""`recallml` command line. Exit codes: 0 done / gate passed, 1 gate failed or certificate invalid,
2 usage or input error, 3 gate: the audit could not tell."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .audit import certificate as C


def _say(s):
    print(s, file=sys.stderr, flush=True)


def _finish(a, run_audit):
    """Check key and output before the (possibly long) audit, then sign and write."""
    from .audit.model import AuditError
    out = Path(a.out)
    if (out / "certificate.json").exists():
        raise AuditError(f"{out} already holds a certificate; choose another --out")
    key = C.load_private(a.key)
    prev = C.load(a.prev) if a.prev else None
    if prev:
        C.verify(prev, a.public_key)
    body, run = run_audit()
    cert = C.sign({"request_id": a.request_id or out.resolve().name} | body, key, prev)
    path = C.write(out, cert, run)
    print(f"{C.HEADLINE[cert['verdict']]}")
    for r in cert["reasons"]:
        print(f"  - {r}")
    print(f"Evidence level: {cert['assurance_tier']}. Not tested: "
          f"{', '.join(x['name'] for x in cert['attacks_not_run'])}.")
    print(f"Wrote {path} and {out / 'report.md'}")
    return 0


def cmd_keygen(a):
    try:
        kp, pp, kid = C.generate_key(a.dir)
    except FileExistsError:
        raise C.CertificateError(f"a signing key already exists in {a.dir or C.key_dir()}; it was not replaced") from None
    print(f"Signing key  {kp}  (keep private)\nPublic key   {pp}  (give this to whoever checks your certificates)\n"
          f"Key id       {kid}")
    return 0


def cmd_audit(a):
    from .audit.model import audit_model
    return _finish(a, lambda: audit_model(
        a.model_before, a.model_after, a.reference, a.data, a.holdout, a.forget_ids, id_col=a.id_column,
        label_col=a.label_column, attacks=a.attacks.split(",") if a.attacks else None, shadows=a.shadows,
        noise_paths=a.noise_floor, noise_seeds=a.noise_seeds, adapter=a.adapter, task=a.task, method=a.method,
        margin=a.margin, seed=a.seed, progress=_say))


def cmd_audit_llm(a):
    from .audit.llm import audit_llm
    return _finish(a, lambda: audit_llm(
        a.model_after, a.forget, a.holdout, model_before=a.model_before, reference=a.reference,
        noise_paths=a.noise_floor, base_model=a.base_model, method=a.method, margin=a.margin, precision=a.precision,
        progress=_say))


def cmd_audit_store(a):
    from .audit.store import audit_store
    vis = None if a.visible_ids is None else Path(a.visible_ids).read_text(encoding="utf-8").split()
    return _finish(a, lambda: audit_store(a.store, a.forget, a.control, sources=a.sources, visible_ids=vis,
                                          store_holds=a.store_holds, progress=_say))


def cmd_audit_answers(a):
    from .audit.answers import audit_answers
    return _finish(a, lambda: audit_answers(a.forget, a.after, before=a.before, reference=a.reference, margin=a.margin,
                                            match=a.match, method=a.method, progress=_say))


def cmd_repair_store(a):
    from .audit.llm import read_jsonl
    from .audit.store import audit_store
    from .repair import rebuild

    def go():
        gone = {r["id"] for r in read_jsonl(a.forget)}
        n, todo = rebuild(a.engine, a.store, a.new_store, gone, **({"id_column": a.id_column} if a.engine == "lancedb" else {}))
        _say(f"copied {n} live records to {a.new_store}; the original store is unchanged and still holds the deleted ones")
        for x in todo:
            _say(f"to do: {x}")
        body, run = audit_store(a.new_store, a.forget, a.control, store_holds=a.store_holds, progress=_say)
        body["method"] = "record_deletion"
        body["known_limitations"] = [f"this audits the rebuilt copy ({n} records); the original store must be replaced and "
                                     "destroyed separately"] + body["known_limitations"]
        return body, run
    return _finish(a, go)


def cmd_audit_joint(a):
    from .audit.joint import audit_joint
    named = {}
    for flag, specs in (("store", a.store), ("holds", a.store_holds), ("visible_ids", a.visible_ids)):
        for spec in specs:
            name, eq, value = spec.partition("=")
            if not eq or not name or not value or (flag != "store" and name not in named):
                raise ValueError(f"expected NAME=VALUE for a store given with --store, got {spec!r}")
            if flag == "store" and name in named:
                raise ValueError(f"store name {name!r} is used twice")
            named.setdefault(name, {})[flag] = value
    for name, n in named.items():
        if n.get("holds", "both") not in ("both", "vectors", "text"):
            raise ValueError("--store-holds takes NAME=both, NAME=vectors or NAME=text")
    stores = {k: {"store": n["store"], "forget": a.store_forget, "control": a.store_control,
                  "store_holds": n.get("holds", "both"),
                  "visible_ids": Path(n["visible_ids"]).read_text(encoding="utf-8").split() if "visible_ids" in n else None}
              for k, n in named.items()}
    model = {"model_after": a.model_after, "forget": a.forget, "holdout": a.holdout, "model_before": a.model_before,
             "reference": a.reference, "base_model": a.base_model, "margin": a.margin, "precision": a.precision,
             "noise_paths": a.noise_floor}
    return _finish(a, lambda: audit_joint(model, stores, method=a.method, progress=_say))


def cmd_canaries(a):
    from .audit.llm import make_canaries
    ins, ctl = make_canaries(a.out, a.n, a.n_control, a.seed)
    print(f"{ins}: add the `text` of these {a.n} records to the fine-tuning data\n"
          f"{ctl}: keep these {a.n_control} records out of all training data")
    return 0


def cmd_verify(a):
    certs = [C.load(p) for p in a.certificate]
    for p, cert in zip(a.certificate, certs):
        kid = C.verify(cert, a.public_key)
        print(f"{p}: signature valid (key {kid}), unchanged since {cert['issued_at']}; "
              f"verdict: {C.HEADLINE[cert['verdict']]}")
    if a.chain:
        C.verify_chain(certs)
        print(f"chain of {len(certs)} certificate(s) is unbroken")
    for spec in a.artifact:
        name, _, path = spec.partition("=")
        want = certs[-1]["artifacts"].get(f"{name}_sha256")
        if not path or want is None:
            names = ", ".join(k.removesuffix("_sha256") for k in certs[-1]["artifacts"])
            raise ValueError(f"--artifact takes name=path with one of these names: {names}")
        if C.sha256_path(path) != want:
            raise C.CertificateError(f"{path} is not the {name} this certificate was issued for")
        print(f"{path} is the audited {name}")
    return 0


def cmd_gate(a):
    cert = C.load(a.certificate)
    C.verify(cert, a.public_key)
    fails = []
    if cert["verdict"] == "leakage_detected":
        fails += cert["reasons"]
    residual = [x for x in cert["attacks"] if x["role"] == "residual_membership"]
    for flag, limit, chosen in (("--max-lira-gap", a.max_lira_gap, [x for x in residual if "lira" in x["name"]]),
                                ("--max-gap", a.max_gap, residual)):
        if limit is None:
            continue
        if not chosen:
            fails.append(f"{flag} was set, but the certificate has no result for it")
        for x in chosen:
            worst = max(map(abs, x["gap_ci95"])) if a.upper_bound else abs(x["gap"])
            if worst > limit:
                fails.append(f"{x['name']}: AUC gap {worst:.3f}{' (interval bound)' if a.upper_bound else ''} is above "
                             f"your limit {limit}")
    if fails:
        print("GATE FAILED")
        code = 1
    elif cert["verdict"] == "inconclusive" and not a.allow_inconclusive:
        print("GATE NOT PASSED: the audit could not tell (use --allow-inconclusive to accept this)")
        fails, code = cert["reasons"], 3
    else:
        print(f"GATE PASSED ({C.HEADLINE[cert['verdict']]})")
        code = 0
    for f in fails:
        print(f"  - {f}")
    return code


def parser():
    ap = argparse.ArgumentParser(prog="recallml", description="Audit whether a deletion reached a model or a vector "
                                 "store, and issue a signed certificate of what was tested.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, text):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(fn=fn)
        return p

    def common(p):
        p.add_argument("--out", required=True, help="new directory for certificate.json, report.md, audit_run.json")
        p.add_argument("--request-id", help="default: the name of --out")
        p.add_argument("--key", help="signing key (default: ~/.recallml/signing.key, or $RECALLML_HOME)")
        p.add_argument("--prev", help="previous certificate.json; links the two in a hash chain")
        p.add_argument("--public-key", help="public key for checking --prev")

    p = add("keygen", cmd_keygen, "Create an Ed25519 signing key.")
    p.add_argument("--dir")

    p = add("audit", cmd_audit, "Audit a scikit-learn or PyTorch model before and after a deletion.")
    for f, h in (("--model-before", "model trained with the deleted records"), ("--model-after", "updated model"),
                 ("--reference", "model retrained from scratch without them"),
                 ("--data", "original training table (CSV or Parquet), deleted records included"),
                 ("--holdout", "same columns, records never trained on"), ("--forget-ids", "CSV of deleted ids")):
        p.add_argument(f, required=True, help=h)
    p.add_argument("--noise-floor", action="append", default=[], metavar="MODEL",
                   help="reference retrained with another seed; repeatable (default: train them here if possible)")
    p.add_argument("--noise-seeds", type=int, default=3, help="noise-floor models to train here (default 3)")
    p.add_argument("--id-column", default="id")
    p.add_argument("--label-column", default="label")
    p.add_argument("--attacks", help="comma list of loss,online-lira,difference (default: all that can run)")
    p.add_argument("--shadows", type=int, default=64, help="shadow models for online LiRA (default 64)")
    p.add_argument("--adapter", help="Python file with load_model, predict and optionally train (PyTorch and others)")
    p.add_argument("--task", choices=["classification", "regression"], help="default: detected / classification")
    p.add_argument("--method", choices=C.METHODS, default="other", help="how the deletion was done (declared, not checked)")
    p.add_argument("--margin", type=float, default=0.05, help="AUC gap that counts as equivalent (default 0.05)")
    p.add_argument("--seed", type=int, default=0)
    common(p)

    def llm_args(p):
        p.add_argument("--model-after", required=True, help="model or adapter directory to audit")
        p.add_argument("--model-before", help="version trained with the records; without it silence is not evidence")
        p.add_argument("--reference", help="version trained without them; optional for canaries")
        p.add_argument("--noise-floor", action="append", default=[], metavar="MODEL")
        p.add_argument("--base-model", help="local base model for LoRA adapters")
        p.add_argument("--forget", required=True, help="JSON lines of deleted records, or canaries/insert.jsonl")
        p.add_argument("--holdout", required=True, help="JSON lines of never-trained records, or canaries/control.jsonl")
        p.add_argument("--method", choices=C.METHODS, default="other")
        p.add_argument("--precision", choices=["float32", "stored"], default="float32",
                       help="'stored' halves the memory of a 16-bit model but makes extraction less repeatable")
        p.add_argument("--margin", type=float, default=0.10, help="AUC gap that counts as equivalent (default 0.10)")

    p = add("audit-llm", cmd_audit_llm, "Probe a fine-tuned language model or LoRA adapter for memorised records.")
    llm_args(p)
    common(p)

    p = add("audit-joint", cmd_audit_joint, "Audit a language model and the vector stores that hold the same records, with "
            "one verdict and one certificate.")
    llm_args(p)
    p.add_argument("--store", action="append", required=True, metavar="NAME=PATH", help="store files; repeatable")
    p.add_argument("--store-forget", required=True, help="JSON lines {id, vector, text} exported before the deletion, with "
                   "the same ids as --forget")
    p.add_argument("--store-control", required=True, help="JSON lines of records that are still live in the stores")
    p.add_argument("--store-holds", action="append", default=[], metavar="NAME=both|vectors|text")
    p.add_argument("--visible-ids", action="append", default=[], metavar="NAME=FILE",
                   help="deleted ids that the store's API still returns (the file may be empty)")
    common(p)

    p = add("canaries", cmd_canaries, "Generate canary secrets to plant in fine-tuning data.")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--n-control", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)

    p = add("audit-store", cmd_audit_store, "Check that deleted records are physically gone from a vector store.")
    p.add_argument("--store", required=True, help="store file or directory (stop or flush the store first)")
    p.add_argument("--forget", required=True, help="JSON lines {id, vector, text} exported before the deletion")
    p.add_argument("--control", required=True, help="JSON lines of records that are still live")
    p.add_argument("--sources", action="append", default=[], help="directory of source chunks; repeatable")
    p.add_argument("--store-holds", choices=["both", "vectors", "text"], default="both",
                   help="what the store keeps for each record (default both)")
    p.add_argument("--visible-ids", help="file of deleted ids that the store's API still returns (may be empty)")
    common(p)

    p = add("audit-answers", cmd_audit_answers, "Check whether the answers of a running system still reveal deleted records.")
    p.add_argument("--forget", required=True, help="JSON lines {id, secret} of the deleted records")
    p.add_argument("--after", required=True, help="JSON lines {id, response}: the system's answers now; several lines "
                                                  "with one id are several wordings")
    p.add_argument("--before", help="its answers to the same questions before the deletion")
    p.add_argument("--reference", help="the answers of a system that never held the records")
    p.add_argument("--margin", type=float, default=0.05, help="largest share of revealed records that counts as clean")
    p.add_argument("--match", type=float, default=0.8, help="share of the secret's words an answer must contain in order")
    p.add_argument("--method", choices=C.METHODS, default="other")
    common(p)

    p = add("repair-store", cmd_repair_store, "Rebuild a vector store without deleted records, then audit the new copy.")
    p.add_argument("engine", choices=["chroma", "lancedb"])
    p.add_argument("--store", required=True, help="the store's directory (stop everything that writes to it first)")
    p.add_argument("--new-store", required=True, help="new directory for the rebuilt store")
    p.add_argument("--forget", required=True, help="JSON lines {id, vector, text} of the deleted records")
    p.add_argument("--control", required=True, help="JSON lines of records that are still live")
    p.add_argument("--id-column", default="id", help="LanceDB column with the record id (default id)")
    p.add_argument("--store-holds", choices=["both", "vectors", "text"], default="both",
                   help="what the audit can read; LanceDB compresses text, so use vectors")
    common(p)

    p = add("verify", cmd_verify, "Check signatures, and optionally the chain and the audited files.")
    p.add_argument("certificate", nargs="+")
    p.add_argument("--public-key", help="issuer's public key (default: look it up in ~/.recallml by key id)")
    p.add_argument("--chain", action="store_true", help="certificates are a whole chain, oldest first")
    p.add_argument("--artifact", action="append", default=[], metavar="NAME=PATH", help="check a file against the last one")

    p = add("gate", cmd_gate, "Fail a release when a certificate shows leakage above your limit.")
    p.add_argument("certificate")
    p.add_argument("--public-key")
    p.add_argument("--max-lira-gap", type=float, help="largest allowed online-LiRA AUC gap to the reference")
    p.add_argument("--max-gap", type=float, help="the same limit for every residual-membership attack")
    p.add_argument("--upper-bound", action="store_true", help="compare the confidence bound, not the point estimate")
    p.add_argument("--allow-inconclusive", action="store_true")
    return ap


def main(argv=None):
    from .audit.model import AuditError
    a = parser().parse_args(argv)
    try:
        return a.fn(a)
    except C.CertificateError as e:
        print(f"INVALID: {e}" if a.cmd in ("verify", "gate") else f"error: {e}", file=sys.stderr)
        return 1 if a.cmd in ("verify", "gate") else 2
    except (AuditError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
