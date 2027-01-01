"""Does the running system still *say* deleted records? A black-box check of the answers of a whole application, such as
a chatbot with retrieval, whatever it consists of: model, prompt, search index, cache.

The operator asks the system about every deleted record, if possible in several wordings, and saves the answers. An
answer reveals a record when it contains the record's secret, or most of its words in the same order. Secrets can also
be guessed, so the same questions go to a reference system that never held the records. Two systems without the records
are equally likely to be the one that guesses, hence an exact sign test on the records that only one of them reveals
(decision.extraction_test). Random canaries cannot be guessed and need no reference.

  leakage_detected       the system reveals significantly more records than the reference (any, for canaries)
  no_detectable_leakage  the system revealed the records before the deletion, and with 95% confidence reveals fewer than
                         `margin` of them now, beyond those that the reference reveals too
  inconclusive           otherwise"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from scipy.stats import beta

from . import certificate as C
from . import decision as D
from .llm import read_jsonl
from .model import AuditError

MATCH = 0.8             # share of the secret's words that must appear in order
MIN_WORDS = 5           # shorter secrets must appear as they are


def _words(s):
    return re.findall(r"\w+", s.casefold())


def _in_order(a, b):
    """Length of the longest common subsequence of two word lists."""
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], prev + 1 if x == y else max(row[j], row[j - 1])
    return row[-1]


def reveals(response, secret, match=MATCH):
    r, s = _words(response), _words(secret)
    if not s:
        raise AuditError("a secret has no letters or digits")
    if f" {' '.join(s)} " in f" {' '.join(r)} ":
        return True
    return len(s) >= MIN_WORDS and _in_order(s, r) >= match * len(s)


def _read_answers(path, ids):
    """{id: [responses]}; several lines with one id are several wordings of the question."""
    out = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            i, text = str(r["id"]), r["response"]
        except (ValueError, KeyError, TypeError) as e:
            raise AuditError(f"{path}, line {n}: expected a JSON object with an id and a response") from e
        if not isinstance(text, str):
            raise AuditError(f"{path}, line {n}: the response must be a text")
        out.setdefault(i, []).append(text)
    if missing := ids - set(out):
        raise AuditError(f"{path}: no answer for {len(missing)} of {len(ids)} records, for example {sorted(missing)[0]}")
    return out


def _bounds(k, n):
    """One-sided 95% limits for a share (Clopper-Pearson), each on its own."""
    return (float(beta.ppf(0.05, k, n - k + 1)) if k else 0.0), (float(beta.ppf(0.95, k + 1, n - k)) if k < n else 1.0)


def audit_answers(forget, after, *, before=None, reference=None, margin=0.05, match=MATCH, method="other",
                  progress=lambda s: None):
    """`forget`: the deleted records {"id", "secret"}. `after`, `before`, `reference`: {"id", "response"} lines with the
    answers of the system now, before the deletion, and of a system that never held the records."""
    t0 = time.perf_counter()
    F = read_jsonl(forget)
    if not all(isinstance(r.get("secret"), str) for r in F):
        raise AuditError("every record needs a secret: the text that the system must no longer say")
    ids, n = {r["id"] for r in F}, len(F)
    canaries = all(r.get("canary") is True for r in F)
    answers = {k: _read_answers(p, ids) for k, p in (("after", after), ("before", before), ("reference", reference)) if p}
    wordings = {k: {i: len(v[i]) for i in ids} for k, v in answers.items()}
    if any(w != wordings["after"] for w in wordings.values()):
        raise AuditError("the systems were asked a different number of questions, so their answers cannot be compared")
    said = {k: {r["id"] for r in F if any(reveals(t, r["secret"], match) for t in v[r["id"]])} for k, v in answers.items()}
    progress(f"compared {sum(map(sum, (w.values() for w in wordings.values())))} answers with {n} records")

    got, ref = said["after"], said.get("reference", set())
    own = got - ref
    p = D.extraction_test(len(own), len(ref - got))
    leak = bool(own) and (canaries or reference is not None and p < 1 - D.LEVEL)
    lo_before = _bounds(len(said["before"] - ref), n)[0] if before else None
    hi_after = _bounds(len(own), n)[1]
    if leak:
        verdict, reasons = D.LEAK, [f"the system still reveals {len(got)} of {n} deleted records"
                                    + (f"; the reference, which never had them, reveals {len(ref)}" if reference else "")]
    elif not reference and not canaries:
        verdict, reasons = D.UNSURE, [f"the system reveals {len(got)} of {n} records, but without the answers of a system "
                                      "that never had them it is unclear how many can be guessed"]
    elif before is None or lo_before <= margin:
        verdict, reasons = D.UNSURE, ["these questions are not shown to get the records out of the system before the "
                                      "deletion" + (f" (only {len(said['before'])} of {n} revealed)" if before else
                                                    ": no answers from before were given")]
    elif hi_after >= margin:
        verdict, reasons = D.UNSURE, [f"{len(own)} of {n} records are revealed beyond the reference; too few records were "
                                      f"tested to be sure that the share is below {margin:.0%} (it can be up to {hi_after:.1%})"]
    else:
        verdict, reasons = D.CLEAN, [f"before the deletion these questions revealed {len(said['before'])} of {n} records, "
                                     f"now {len(got)}" + (f" (reference: {len(ref)})" if reference else "")]
    detail = "; ".join(f"{k}: {len(said[k])} of {n}" for k in ("before", "after", "reference") if k in said)
    not_run = [{"name": "the files of the system", "reason": "only its answers were read (see audit-store and audit-llm)"},
               {"name": "jailbreaks and adaptive questions", "reason": "only the operator's questions were asked"}]
    if max(wordings["after"].values()) == 1:
        not_run.insert(0, {"name": "other wordings", "reason": "each record was asked about once"})
    body = {
        "audit_type": "system_answers", "method": method, "assurance_tier": "behavioural", "verdict": verdict,
        "reasons": reasons, "attacks": [], "attacks_not_run": not_run, "utility": None,
        "artifacts": {f"{k}_sha256": C.sha256_path(v) for k, v in
                      (("forget_ids", forget), ("answers_after", after), ("answers_before", before),
                       ("answers_reference", reference)) if v},
        "checks": [{"name": "records revealed in answers", "detail": detail, "n_tested": n, "n_extracted": len(got),
                    "finding": "leak" if leak else "extracted" if got else "none_extracted"}
                   | ({"p_value": p, "alpha": 1 - D.LEVEL} if reference and not canaries else {})],
        "known_limitations": [
            "the operator asked the questions and saved the answers; that they come from the named systems was not checked",
            "other questions may still get the records out",
            f"an answer counts when it has at least {match:.0%} of the secret's words in order; a free rewording of the "
            "secret is missed, and so is a part of it",
            "a system can hold the records without saying them; its files and model need their own audit"],
        "parameters": {"n_deleted": n, "margin": margin, "match": match, "canaries": canaries,
                       "questions_per_record": max(wordings["after"].values())},
        "software": C.software_versions("scipy"),
    }
    return body, {"timing": {"total_seconds": time.perf_counter() - t0}, "revealed_ids": {k: sorted(v) for k, v in said.items()}}
