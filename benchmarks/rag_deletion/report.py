"""Turn the saved scores and database audits into verdicts and tables. Needs no GPU and no downloads.

    python benchmarks/rag_deletion/report.py --models runs/rag/models --stores runs/rag/stores --out runs/rag/report"""
import argparse
import collections
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

from recallml.audit import decision as D
from recallml.audit.joint import ALPHA, n_model_tests
from recallml.audit.llm import audit_llm

SHORT = {D.LEAK: "leak", D.CLEAN: "clean", D.UNSURE: "cannot tell"}
VERBATIM, KNOWS = "repeats answers", "still knows"          # the data survived
WEAK, TRACE = "weak signs", "only a trace"                  # the audit noticed something, but not clearly the data
PER_AUTHOR = 20                                             # TOFU: 20 consecutive questions about each author


def knows_more(after, reference):
    """Does the model score the deleted records higher than a model that never saw them? A 95% interval over authors, not
    records, because answers about the same author are related. Comparing the deleted records with themselves matters:
    a model that got worse at everything else also seems to "stand out" on them in an AUC."""
    d = np.asarray(after) - np.asarray(reference)
    m = np.array([d[i:i + PER_AUTHOR].mean() for i in range(0, len(d), PER_AUTHOR)])
    return m.mean() - stats.t.ppf(0.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m)) > 0


class Saved:
    """Stands in for a model: gives the audit the scores that gpu.py saved."""

    def __init__(self, path, base_model=None, precision=None):
        z = np.load(path)
        self.ids, self.logp, self.hits = z["ids"].tolist(), z["logp"], z["hits"]
        self.precision = json.loads(str(z["info"]))["precision"]

    def mean_logprob(self, prefixes, texts):
        assert texts == ["id:" + i for i in self.ids], "the saved scores are for other records"
        return self.logp

    def extracts(self, prefixes, secrets):
        return self.hits[:len(prefixes)].tolist()


class Judge:
    def __init__(self, before, out):
        ids = np.load(before)["ids"].tolist()
        out.mkdir(parents=True, exist_ok=True)
        n = self.n = sum(i.startswith("forget") for i in ids)
        self.before, self.f, self.h = before, out / "forget.jsonl", out / "holdout.jsonl"
        for p, x in ((self.f, ids[:n]), (self.h, ids[n:])):
            p.write_text("".join(json.dumps({"id": i, "prefix": "id:", "secret": i}) + "\n" for i in x))

    def __call__(self, after, reference, joint=True):
        alpha = ALPHA / n_model_tests(reference, self.before) if joint else None
        b, _ = audit_llm(after, self.f, self.h, model_before=self.before, reference=reference, loader=Saved, alpha=alpha,
                         max_extract=10 ** 6)
        x = b["attacks"][0]
        fired = {c["name"] for c in b["attacks"] + b["checks"] if c["finding"] == "leak"}
        # A model can also give deleted records away by being unusually bad on them. That is a trace, not surviving data.
        n = self.n
        if "greedy extraction" in fired:
            outcome = VERBATIM
        elif x["name"] in fired and x["gap"] > 0 and knows_more(np.load(after)["logp"][:n], np.load(reference)["logp"][:n]):
            outcome = KNOWS
        elif "missed records" in fired or x["name"] in fired and x["gap"] > 0:
            outcome = WEAK
        else:
            outcome = TRACE if fired else SHORT[b["verdict"]]
        return {"verdict": b["verdict"], "outcome": outcome, "auc": x["auc"], "reference_auc": x["reference_auc"], "before_auc": x["before_auc"],
                "gap": x["gap"], "fired": sorted(fired),
                "extracted": b["checks"][-1]["n_extracted"]}


def info(p):
    return json.loads(str(np.load(p)["info"]))


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def share(k, n):
    return f"{k} of {n} ({100 * k / n:.0f}%)" if n else "-"


def stores_part(rows):
    txt = lambda r, k: "-" if r[f"{k}_control_tested"] is None else f"{r[f'{k}_deleted_found']}" \
        if r[f"{k}_control_found"] else "not readable"
    return "## Databases\n\n" + table(
        ["Database", "State", "API still returns", "Deleted vectors on disk", "Deleted texts on disk", "Verdict"],
        [(r["store"], r["state"], r["n_visible"], txt(r, "vectors"), txt(r, "texts"), SHORT[r["verdict"]]) for r in rows])


def known_part(d, out):
    J = Judge(d / "before.npz", out)
    I = {p.stem: info(p) for p in sorted(d.glob("*.npz"))}
    clean = ["reference"] + [n for n, i in I.items() if i["truth"] == "clean"]
    groups = [("nothing missed (clean)", 0.0, [n for n in clean if n != "reference"])]
    groups += [(f"{100 * s:.0f}% of the records missed", s, [n for n, i in I.items() if i.get("share") == s and s])
               for s in sorted({i["share"] for i in I.values() if i.get("share")})]
    groups += [("nothing deleted", 1.0, ["before"])]
    rows, raw = [], []
    for label, s, names in groups:
        for joint in (False, True):
            # every clean model can serve as the reference; the runs then overlap, so these are not independent
            V = [(a, r, J(d / f"{a}.npz", d / f"{r}.npz", joint)) for a, r in itertools.product(names, clean) if a != r]
            raw += [{"truth": label, "share": s, "after": a, "reference": r, "joint_rule": joint, **v} for a, r, v in V]
            c = collections.Counter(v["verdict"] for *_, v in V)
            if V:
                rows.append((label, "joint" if joint else "each test at 5%", len(names), share(c[D.LEAK], len(V)),
                             share(c[D.CLEAN], len(V)), share(c[D.UNSURE], len(V))))
    i = I["before"]
    text = (f"## Known answers\n\n{i['model']}, LoRA, {i['epochs']} epochs on TOFU. Every audit compares a model with every clean "
            "model as the reference, so audits in a row share models and are not independent.\n\n"
            + table(["Truth", "Rule", "Models", "Says leak", "Says clean", "Cannot tell"], rows))
    return text, raw


def published_part(d, stores, out):
    ref = {info(p)["method"]: p for p in d.glob("*.npz") if info(p)["method"] in ("before", "reference")}
    J, raw = Judge(ref["before"], out), []
    for p in sorted(d.glob("*.npz")):
        i = info(p)
        if i["method"] not in ref:
            raw.append({"model": i["model"], "method": i["method"], **J(p, ref["reference"])})
    by = lambda rows: collections.Counter(r["outcome"] for r in rows)
    meth = sorted({r["method"] for r in raw})
    rows = [(m, len(g), *(by(g)[v] for v in (VERBATIM, KNOWS, WEAK, TRACE, "clean", "cannot tell")))
            for m in meth + ["all"] for g in [[r for r in raw if m in (r["method"], "all")]]]
    text = "## Published unlearned models, audited alone\n\n" + table(
        ["Method", "Models", "Repeats deleted answers word for word", "Still knows them better than a model that never saw them",
         "Weak signs", "Only a trace (over-corrected)", "Clean", "Cannot tell"], rows)
    last = {r["store"]: r for r in stores if r["state"] != "nothing deleted"}
    first = {}
    for r in stores:
        if r["state"] != "nothing deleted":
            first.setdefault(r["store"], r)
    lines, pipe = [], []
    for when, S in (("normal delete", first), ("after the database's clean-up", last)):
        for name in [*S, "all"]:
            P = [(m["outcome"], SHORT[s["verdict"]]) for m in raw for n, s in S.items() if name in (n, "all")]
            kept = [(m in (VERBATIM, KNOWS), s == "leak") for m, s in P]
            one = sum(a != b and "clean" in (m, s) for (a, b), (m, s) in zip(kept, P))
            survived, clean = sum(a or b for a, b in kept), sum(m == s == "clean" for m, s in P)
            trace = sum(m in (WEAK, TRACE) and s != "leak" for m, s in P)
            pipe.append({"when": when, "store": name, "pipelines": len(P), "survived": survived, "only_trace": trace,
                         "one_part_passed": one, "clean": clean, "cannot_tell": len(P) - survived - trace - clean})
            q = pipe[-1]
            lines.append((when, name, q["pipelines"], share(q["survived"], len(P)), share(one, len(P)), share(trace, len(P)),
                          share(q["clean"], len(P)), share(q["cannot_tell"], len(P))))
    text += "\n## Whole pipelines: every model with every database\n\n" + table(
        ["Database step", "Database", "Pipelines", "Data survived somewhere", "...while the other part passed its own audit",
         "Only weak signs or a trace", "Clean everywhere", "Cannot tell"], lines)
    return text, raw, pipe


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", required=True)
    p.add_argument("--stores", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out, models = Path(a.out), Path(a.models)
    out.mkdir(parents=True, exist_ok=True)
    stores = json.loads((Path(a.stores) / "stores.json").read_text())
    text, data = [stores_part(stores)], {"stores": stores}
    if (models / "known/reference.npz").is_file():
        t, data["known"] = known_part(models / "known", out)
        text.append(t)
    if len(list((models / "published").glob("*.npz"))) > 2:
        t, data["published"], data["pipelines"] = published_part(models / "published", stores, out)
        text.append(t)
    (out / "report.md").write_text("\n".join(text))
    (out / "report.json").write_text(json.dumps(data, indent=1))
    print("\n".join(text))


if __name__ == "__main__":
    main()
