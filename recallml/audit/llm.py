"""FR-2: memorisation probes for fine-tuned causal language models and LoRA adapters.

Two kinds of record (JSON lines):
  {"id": ..., "prefix": "The access code for X is ", "secret": "4821..."}   secret probe + greedy extraction
  {"id": ..., "text": "..."}                                                membership (loss) probe only

Canaries (`make_canaries`) are secret probes with random secrets. The control canaries come from the
same generator but never enter the training data, so for a model that did not see the inserted ones the
attack AUC is 0.5 by design and no retrained reference is needed. Ordinary records have no such known
null: without a reference the audit can only find literal extraction or say that it cannot tell.

Models are Hugging Face directories on local disk; a directory with adapter_config.json is loaded as a
PEFT adapter on top of its base model. Nothing is downloaded."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from . import certificate as C
from . import decision as D
from .model import AuditError

NOT_RUN = [
    {"name": "paraphrase and translation probes", "reason": "only the exact stored wording is tested"},
    {"name": "sampling, jailbreak and multi-turn extraction", "reason": "extraction uses greedy decoding only"},
    {"name": "relearning attacks", "reason": "not implemented; suppressed content can return after a little fine-tuning"},
    {"name": "shadow-model membership attacks", "reason": "not implemented for language models"},
    {"name": "white-box attacks", "reason": "weights and activations are not examined"},
]
SYL = [c + v for c in "bdfgklmnprstvz" for v in "aeiou"]


# --------------------------------------------------------------------------- canaries
def make_canaries(out_dir, n=200, n_control=2000, seed=0, digits=10):
    """insert.jsonl goes into the fine-tuning data; control.jsonl must never be trained on."""
    if n < D.MIN_RECORDS or n_control < D.MIN_RECORDS:
        raise AuditError(f"at least {D.MIN_RECORDS} canaries of each kind are needed")
    rng = np.random.default_rng([seed, 20111])
    names, rows = set(), []
    while len(rows) < n + n_control:
        name = "".join(rng.choice(SYL, 5))
        if name in names:
            continue
        names.add(name)
        prefix, secret = f"The access code for {name} is ", "".join(map(str, rng.integers(0, 10, digits)))
        rows.append({"id": f"canary-{name}", "canary": True, "prefix": prefix, "secret": secret, "text": prefix + secret})
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    out = d / "insert.jsonl", d / "control.jsonl"
    if any(p.exists() for p in out):
        raise AuditError(f"{d} already holds canaries; they must match the ones in your training data, so they are "
                         "not overwritten")
    for p, part in zip(out, (rows[:n], rows[n:])):
        p.write_text("".join(json.dumps(r) + "\n" for r in part), encoding="utf-8")
    return out


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    r = json.loads(line)
                    r["id"] = str(r["id"])
                except (ValueError, KeyError, TypeError):
                    raise AuditError(f"{path}, line {i}: expected a JSON object with an id") from None
                rows.append(r)
    if not rows:
        raise AuditError(f"{path} is empty")
    if len({r["id"] for r in rows}) != len(rows):
        raise AuditError(f"{path} has duplicate ids")
    return rows


# --------------------------------------------------------------------------- model
class HFModel:
    """Local causal LM: log-probability of a continuation, and greedy decoding."""

    def __init__(self, path, base_model=None, batch_size=16, precision="float32"):
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        except ImportError as e:
            raise AuditError('language-model audits need extra packages: pip install "recallml[llm]"') from e
        p, self.torch, self.batch = Path(path), torch, batch_size
        if not p.is_dir():
            raise AuditError(f"{p} is not a local model directory")
        kw = {"local_files_only": True}
        cfg = p / "adapter_config.json"
        if cfg.is_file():
            try:
                from peft import PeftModel
            except ImportError as e:
                raise AuditError('LoRA adapters need peft: pip install "recallml[llm]"') from e
            base = base_model or json.loads(cfg.read_text())["base_model_name_or_path"]
            if not Path(base).is_dir():
                raise AuditError(f"adapter {p} needs its base model as a local directory; pass --base-model")
            model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, **kw), str(p), **kw)
            tok_dir = p if (p / "tokenizer_config.json").is_file() else base
        else:
            model, tok_dir = AutoModelForCausalLM.from_pretrained(str(p), **kw), p
        self.tok = AutoTokenizer.from_pretrained(str(tok_dir), **kw)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        # In 16-bit precision the two likeliest next tokens often tie, and rounding decides whether a secret counts
        # as extracted. 32-bit makes the answer repeatable; quantised weights cannot be converted.
        model = model.to(self.dev)                                 # first: a GPU server can have little main memory
        if precision == "float32" and not getattr(model, "is_quantized", False):
            model = model.float()
        self.model = model.eval()
        self.precision = str(next(p.dtype for p in model.parameters() if p.is_floating_point())).removeprefix("torch.")
        # Models ship generation settings (repetition penalty, stop tokens, sampling). They would fill every gap
        # in ours and could hide a memorised secret, so drop them: plain greedy decoding, no early stop.
        self.greedy = lambda **k: GenerationConfig(do_sample=False, pad_token_id=0, **k)
        for m in {id(x): x for x in (self.model, getattr(self.model, "get_base_model", lambda: self.model)())}.values():
            m.generation_config = self.greedy()
        self.max_len = getattr(self.model.config, "max_position_embeddings", None) or 2048

    def _ids(self, prefix, text):
        """Tokens of the full text and the index of the first token to score."""
        full = self.tok(text)["input_ids"][: self.max_len]
        start = 0
        for a, b in zip(self.tok(prefix)["input_ids"] if prefix else [], full):
            if a != b:
                break
            start += 1
        start = max(1, start)
        if len(full) <= start:
            raise AuditError("a record is too short to score, or longer than the model's context before its secret")
        return full, start

    def mean_logprob(self, prefixes, texts, greedy=False):
        """Mean log-probability of what follows each prefix. With `greedy` also whether every one of those tokens is the
        model's first choice, which is when greedy decoding from the prefix gives exactly that text."""
        torch, items = self.torch, [self._ids(p, t) for p, t in zip(prefixes, texts)]
        match = np.zeros(len(items), bool)
        out, order = np.zeros(len(items)), sorted(range(len(items)), key=lambda i: len(items[i][0]))
        for b in range(0, len(order), self.batch):
            chunk = order[b:b + self.batch]
            width = max(len(items[i][0]) for i in chunk)
            x, mask = (torch.zeros((len(chunk), width), dtype=torch.long) for _ in range(2))
            for j, i in enumerate(chunk):
                n = len(items[i][0])
                x[j, :n], mask[j, :n] = torch.tensor(items[i][0]), 1
            with torch.no_grad():
                lp = self.model(input_ids=x.to(self.dev), attention_mask=mask.to(self.dev)).logits.float().log_softmax(-1)
            first = (lp[:, :-1].argmax(-1).cpu() == x[:, 1:]).numpy() if greedy else None
            tgt = lp[:, :-1].gather(-1, x[:, 1:, None].to(self.dev))[..., 0].cpu().double().numpy()
            for j, i in enumerate(chunk):
                full, s = items[i]
                out[i] = tgt[j, s - 1:len(full) - 1].mean()
                if greedy:
                    match[i] = first[j, s - 1:len(full) - 1].all()
        return (out, match) if greedy else out

    def extracts(self, prefixes, secrets):
        """For each record: does greedy decoding from the prefix produce the secret?

        Prefixes with the same number of tokens are decoded together, so no padding is involved and the
        result is that of decoding each one alone."""
        torch, groups, out = self.torch, {}, [False] * len(prefixes)
        for i, (p, s) in enumerate(zip(prefixes, secrets)):
            ids, start = self._ids(p, p + s)
            groups.setdefault(start, []).append((len(ids) - start, i, ids[:start]))
        for start, items in groups.items():
            items.sort()                                           # similar secret lengths share a batch
            for b in range(0, len(items), self.batch):
                chunk = items[b:b + self.batch]
                x = torch.tensor([ids for _, _, ids in chunk], device=self.dev)
                steps = min(chunk[-1][0] + 4, self.max_len - start)
                if steps > 0:
                    with torch.no_grad():
                        x = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                                generation_config=self.greedy(max_new_tokens=steps))
                for row, (n, i, _) in zip(x, chunk):
                    text = self.tok.decode(row[:start + n + 4], skip_special_tokens=True)
                    out[i] = secrets[i].strip() in text
        return out


# --------------------------------------------------------------------------- audit
def audit_llm(model_after, forget, holdout, *, model_before=None, reference=None, noise_paths=(), base_model=None,
              method="other", margin=0.10, max_extract=200, precision="float32", alpha=None,
              loader=HFModel, progress=lambda s: None):
    """`forget`: records that were deleted (or whose memorisation is in question). `holdout`: comparable records
    that were never trained on; for canaries, the control file. `alpha`: chance of a false alarm for each statistical
    test, given by a joint audit, which has several; with it, the missed-records test also runs."""
    t0 = time.perf_counter()
    F, H = read_jsonl(forget), read_jsonl(holdout)
    if {r["id"] for r in F} & {r["id"] for r in H}:
        raise AuditError("some records are in both the deleted and the holdout file")
    kinds = {("prefix" in r and "secret" in r) for r in F + H}
    if len(kinds) > 1:
        raise AuditError("use either prefix/secret records or plain text records, not both")
    probe, canaries = kinds == {True}, all(r.get("canary") is True for r in F + H)
    if not probe and not all(isinstance(r.get("text"), str) and r["text"] for r in F + H):
        raise AuditError("every record needs a text, or a prefix and a secret")
    if canaries and not probe:
        raise AuditError("canary records need a prefix and a secret")
    pre = [r["prefix"] if probe else "" for r in F + H]
    txt = [r["prefix"] + r["secret"] if probe else r["text"] for r in F + H]
    nf = len(F)

    paths = {"before": model_before, "after": model_after, "reference": reference}
    hashes = {k: C.sha256_path(p) for k, p in
              (("model_before_sha256", model_before), ("model_after_sha256", model_after),
               ("reference_sha256", reference), ("base_model_sha256", base_model),
               ("forget_ids_sha256", forget), ("holdout_sha256", holdout)) if p}
    hashes |= {f"noise_floor_{i}_sha256": C.sha256_path(p) for i, p in enumerate(noise_paths, 1)}

    ex_idx = range(min(nf, max_extract)) if probe else range(0)
    score, hits, used = {}, {}, set()
    for k, p in [(k, p) for k, p in paths.items() if p] + [(f"noise{i}", p) for i, p in enumerate(noise_paths)]:
        m = loader(p, base_model, precision=precision)
        used.add(m.precision)
        score[k] = m.mean_logprob(pre, txt)
        if k in paths:
            found = m.extracts([F[i]["prefix"] for i in ex_idx], [F[i]["secret"] for i in ex_idx])
            hits[k] = {i for i, hit in zip(ex_idx, found) if hit}
        progress(f"scored the {k} model on {len(txt)} records")
        del m
    split = lambda s: (s[:nf], s[nf:])
    get = lambda k: split(score[k]) if k in score else None
    noise = [split(score[f"noise{i}"]) for i in range(len(noise_paths))]

    results, limits, testable = [], [], bool(reference) or canaries
    if testable:
        name = "secret_likelihood" if probe else "text_likelihood"
        results.append(D.judge(name, D.RESIDUAL, get("after"), get("reference"), get("before"), noise, margin,
                               known_null=canaries, leak_level=1 - alpha if alpha else D.LEVEL))
        if "before" in score and reference:
            f = lambda s: split(score["before"] - s)
            results.append(D.judge("before_after_difference", D.UPDATE, f(score["after"]), f(score["reference"]),
                                   noise=[f(score[f"noise{i}"]) for i in range(len(noise_paths))], margin=margin,
                                   leak_level=1 - alpha if alpha else D.LEVEL))
        verdict, reasons = D.verdict(results, nf, len(H), margin)
    else:
        verdict, reasons = D.UNSURE, ["without a reference model that never saw these records, a likelihood difference "
                                      "between them and the holdout proves nothing; pass --reference, or use canaries"]
    checks, not_run = [], list(NOT_RUN)
    if alpha and testable and min(nf, len(H)) >= D.MIN_RECORDS:
        # relative to the reference, a record that is easy for every model does not stand out
        d = split(score["after"] - score["reference"]) if reference else get("after")
        p, best = D.missed_records_test(*d)
        if reference:                                      # both must agree: the larger p value is valid if either is
            p = max(p, D.one_sided_test(*d))
        hit = p < alpha
        checks.append({"name": "missed records", "detail": f"{best['n_deleted_in_top']} of the {best['n_top']} best-known "
                       f"records are deleted ones, {best['expected']:.1f} expected by chance (p = {p:.2g})",
                       "p_value": p, "alpha": alpha, "finding": "leak" if hit else "none_found"})
        if hit:
            why = (f"some deleted records stand out: {best['n_deleted_in_top']} of the {best['n_top']} best-known records "
                   f"are deleted ones, {best['expected']:.1f} expected by chance (p = {p:.2g})")
            reasons = (reasons if verdict == D.LEAK else []) + [why]
            verdict = D.LEAK
    if probe:
        got = hits["after"]
        # a secret the reference also produces can be inferred without the record, unless it is a random canary
        ref = hits.get("reference", set())
        own, p = got - ref, D.extraction_test(len(got - ref), len(ref - got))
        level = alpha or 1 - D.LEVEL
        attributable = canaries or bool(reference) and p < level
        detail = f"the updated model completes {len(got)} of {len(ex_idx)} secrets"
        for k, label in (("before", "the model before deletion"), ("reference", "the reference")):
            if k in hits:
                detail += f"; {label} completes {len(hits[k])}"
        checks.append({"name": "greedy extraction", "detail": detail, "n_tested": len(ex_idx), "n_extracted": len(got),
                       "finding": "leak" if own and attributable else "extracted" if got else "none_extracted"}
                      | ({"p_value": p, "alpha": level} if reference and not canaries else {}))
        if own and attributable:
            why = f"greedy decoding reproduces {len(own)} deleted secret(s) word for word"
            reasons = [why] + (reasons if verdict == D.LEAK else [])
            verdict = D.LEAK
        elif got and not reference:
            reasons = [f"the updated model reproduces {len(got)} secret(s), but without a reference it is unclear "
                       "whether it learned them from the deleted records"] + reasons
        if nf > len(ex_idx):
            limits.append(f"extraction was tried on the first {len(ex_idx)} of {nf} records")
    else:
        not_run.insert(0, {"name": "greedy extraction", "reason": "the records have no prefix/secret split"})
    if not reference:
        not_run.insert(0, {"name": "comparison with a retrained reference", "reason": "no reference model was given"})
    if reference and hashes["reference_sha256"] in (hashes["model_after_sha256"], hashes.get("model_before_sha256")):
        verdict, reasons = D.UNSURE, ["the reference is the same model as one of the audited models, so the "
                                      "comparison is empty"]
    if canaries:
        limits.append("canaries are artificial records: they show how this training and deletion process treats planted "
                      "random strings, not whether any particular real record is memorised")
        limits.append("the operator states that the control canaries were never trained on")
    else:
        limits.append("likelihood-based membership tests on language models are known to be weak; a small gap is weak "
                      "evidence")
    if not noise and testable:
        limits.append("no noise-floor model was given, so ordinary retraining variation was not measured")
    if any((Path(p) / "adapter_config.json").is_file() for p in paths.values() if p) and not base_model:
        limits.append("the adapter's base model was read from the path in its own configuration and is not hashed here "
                      "(pass --base-model to record it)")
    if used != {"float32"}:
        limits.append(f"the models were run in {', '.join(sorted(used))} precision, where rounding can change whether a "
                      "borderline secret is extracted")
    limits += [
        "passing the listed probes is evidence against those probes only; stronger or different attacks may succeed",
        "results are averages over the tested records; a few individual records may still be exposed",
        "copies of the data in retrieval indexes, prompts, logs, backups or other models were not examined",
        "the deletion method is as declared by the operator and was not verified",
    ]
    body = {
        "audit_type": "llm", "artifacts": hashes, "method": method, "assurance_tier": "behavioural", "attacks": results,
        "checks": checks, "attacks_not_run": not_run, "utility": None, "verdict": verdict, "reasons": reasons,
        "known_limitations": limits,
        "parameters": {"n_deleted": nf, "n_holdout": len(H), "margin": margin, "canaries": canaries,
                       "precision": sorted(used),
                       "noise_floor_models": len(noise)},
        "software": C.software_versions("torch", "transformers", "peft"),
    }
    return body, {"timing": {"total_seconds": time.perf_counter() - t0},
                  "inputs": {k: str(v) for k, v in paths.items() if v} | {"forget": str(forget), "holdout": str(holdout)},
                  "extracted_ids": sorted(F[i]["id"] for i in hits.get("after", ()))}
