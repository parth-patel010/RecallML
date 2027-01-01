"""One audit for a deletion that has to reach several places: a language model and the vector stores of a RAG system
that hold the same records.

Each part is audited as usual. The verdict rule (decision.combine):
  leakage_detected       at least one part still shows the data
  no_detectable_leakage  every part was tested, could have noticed the data, and did not show it
  inconclusive           otherwise
False alarms: the whole audit spends 5%. It is split evenly over the statistical tests of the model. Finding a deleted
record's own bytes in a store, or a random canary in the model's output, is direct evidence and spends nothing."""
from __future__ import annotations

import time

from . import certificate as C
from . import decision as D
from .llm import audit_llm, read_jsonl
from .model import AuditError
from .store import audit_store

ALPHA = 0.05


def n_model_tests(reference, model_before):
    """Likelihood gap and missed records; with a reference also extraction (canaries need no test: they cannot be
    guessed), and with a before model the before/after difference."""
    return 2 + bool(reference) + bool(reference and model_before)


def audit_joint(model, stores, *, method="other", progress=lambda s: None):
    """`model`: keyword arguments of audit_llm. `stores`: {name: keyword arguments of audit_store}. The deleted records
    must be the same everywhere, matched by id."""
    t0 = time.perf_counter()
    if not stores:
        raise AuditError("a joint audit needs a model and at least one store")
    ids = {"model": {str(r["id"]) for r in read_jsonl(model["forget"])}}
    ids |= {f"store {n}": {str(r["id"]) for r in read_jsonl(k["forget"])} for n, k in stores.items()}
    for name, have in ids.items():
        if have != ids["model"]:
            raise AuditError(f"{name} was given other deleted records than the model ({len(have ^ ids['model'])} ids "
                             "differ); a joint verdict needs the same deletion in every part")
    alpha = ALPHA / n_model_tests(model.get("reference"), model.get("model_before"))
    parts = []
    body, run = audit_llm(**model, method=method, alpha=alpha, progress=progress)
    parts.append(("model", body, run))
    for name, kw in stores.items():
        body, run = audit_store(**kw, progress=progress)
        parts.append((f"store {name}", body, run))

    verdict, reasons = D.combine([(n, b["verdict"], b["reasons"]) for n, b, _ in parts])
    tag = lambda n, items: [x | {"name": f"{n}: {x['name']}"} for x in items]
    clean = [n for n, b, _ in parts if b["verdict"] == D.CLEAN]
    limits = [f"{n}: {x}" for n, b, _ in parts for x in b["known_limitations"]
              if "retrieval indexes" not in x and "not covered by this check" not in x]      # covered here
    limits.insert(0, "only the listed parts were examined; backups, logs, caches, prompts and other models were not")
    out = {
        "audit_type": "joint", "method": method, "assurance_tier": "behavioural", "verdict": verdict, "reasons": reasons,
        "artifacts": {f"{n.replace(' ', '_')}_{k}": v for n, b, _ in parts for k, v in b["artifacts"].items()},
        "attacks": [x for n, b, _ in parts for x in tag(n, b["attacks"])],
        "checks": [{"name": f"{n}: verdict", "detail": D_TEXT[b["verdict"]], "finding": b["verdict"]} for n, b, _ in parts]
        + [x for n, b, _ in parts for x in tag(n, b["checks"])],
        "attacks_not_run": [x for n, b, _ in parts for x in tag(n, b["attacks_not_run"])],
        "utility": None, "known_limitations": limits,
        "parameters": {"n_deleted": len(ids["model"]), "false_alarm_budget": ALPHA, "alpha_per_model_test": alpha,
                       "parts": {n: b["verdict"] for n, b, _ in parts},
                       "clean_parts_if_audited_alone": clean if verdict == D.LEAK else [],
                       "part_parameters": {n: b["parameters"] for n, b, _ in parts}},
        "software": {k: v for _, b, _ in parts for k, v in b["software"].items()},
    }
    return out, {"timing": {"total_seconds": time.perf_counter() - t0}, "parts": {n: r for n, _, r in parts}}


D_TEXT = {D.LEAK: "still shows deleted records", D.CLEAN: "no deleted records noticed by tests that could notice them",
          D.UNSURE: "these tests cannot tell"}
