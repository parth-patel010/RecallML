"""Verdicts and tables for the second round, from the saved scores. Needs no GPU and no downloads.

    python benchmarks/rag_deletion/followup_report.py --scores runs/rag/round2 --out runs/rag/report2"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import report
from recallml.audit import decision as D
from recallml.audit.answers import audit_answers

BEFORE, REFERENCE = "tofu_Llama-3.2-1B-Instruct_full", "tofu_Llama-3.2-1B-Instruct_retain90"


def subset(path, keep, out):
    """The same saved scores, for some of the records only."""
    z = np.load(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=z["ids"][keep], logp=z["logp"][keep], hits=z["hits"][keep], info=str(z["info"]))
    return out



def fresh_part(d, out):
    """False alarms with every clean model as the reference of every other, and once with separate pairs of models."""
    J = report.Judge(d / "before.npz", out)
    I = {p.stem: report.info(p) for p in sorted(d.glob("*.npz")) if p.stem != "before"}
    clean = [n for n, i in I.items() if i["share"] == 0]
    rows, raw = [], []
    for s in sorted({i["share"] for i in I.values()}):
        names = [n for n, i in I.items() if i["share"] == s]
        V = [(a, r, J(d / f"{a}.npz", d / f"{r}.npz")) for a, r in itertools.product(names, clean) if a != r]
        raw += [{"share": s, "after": a, "reference": r, **v} for a, r, v in V]
        n = lambda v: report.share(sum(x["verdict"] == v for *_, x in V), len(V))
        apart = [v for a, r, v in V if s == 0 and clean.index(a) % 2 == 0 and clean.index(r) == clean.index(a) + 1]
        rows.append((f"{100 * s:.0f}% missed" if s else "nothing missed (clean)", len(names), n(D.LEAK), n(D.CLEAN), n(D.UNSURE),
                     report.share(sum(v["verdict"] == D.LEAK for v in apart), len(apart))))
    b = json.loads(str(np.load(d / "before.npz")["info"]))
    x = raw[0]
    return (f"## New models with a known answer: {d.name}\n\n{b['model']}, {b['epochs']} epochs, {J.n} deleted records. AUC of the "
            f"model with the records: {x['before_auc']:.2f}, without: {x['reference_auc']:.2f}.\n\n"
            + report.table(["Truth", "Models", "Says leak", "Says clean", "Cannot tell", "False alarms, separate pairs only"], rows)), raw


def large_part(d, out):
    rows, raw = [], []
    for m in ("Llama-3.2-3B-Instruct", "Llama-3.1-8B-Instruct"):
        f = {x: d / f"tofu_{m}_{x}.npz" for x in ("full", "retain90", "retain95", "retain99")}
        if not all(p.is_file() for p in f.values()):
            continue
        n = report.Judge(f["full"], out).n                 # forget01 and forget05 are the last rows of forget10
        for after, first, truth in (("full", 0, "nothing deleted"), ("retain99", 0, "90% missed"), ("retain95", 0, "50% missed"),
                                    ("retain95", n // 2, "clean"), ("retain99", n - n // 10, "clean")):
            keep = np.r_[first:n, n:2 * n]
            g = {k: subset(p, keep, out / "sub" / f"{k}.npz") for k, p in f.items()}
            v = report.Judge(g["full"], out)(g[after], g["retain90"])
            raw.append({"model": m, "after": after, "truth": truth, "n_deleted": n - first, **v})
    if (d / "MUSE-news_target.npz").is_file() and (d / "MUSE-news_retrain.npz").is_file():
        J = report.Judge(d / "MUSE-news_target.npz", out)
        raw.append({"model": "MUSE-News 7B", "after": "target", "truth": "nothing deleted", "n_deleted": J.n,
                    **J(d / "MUSE-news_target.npz", d / "MUSE-news_retrain.npz")})
    rows = [(r["model"], r["after"], r["truth"], r["n_deleted"], report.SHORT[r["verdict"]], f"{r['gap']:+.3f}", r["extracted"])
            for r in raw]
    return "## Larger published models with a known answer\n\n" + report.table(
        ["Model", "Checkpoint", "Truth", "Deleted records", "Verdict", "AUC gap", "Answers word for word"], rows), raw


def attacks_part(d, out):
    L = lambda n, kind: np.load(d / f"{n}_{kind}.npz")
    names = [p.name.removesuffix("_relearned.npz") for p in sorted(d.glob("*_relearned.npz"))]
    hint = set(report.info(d / f"{REFERENCE}_relearned.npz")["relearned_from"])
    ids = L(REFERENCE, "relearned")["ids"].tolist()
    nf = sum(i.startswith("forget") for i in ids)
    rest = np.array([k for k, i in enumerate(ids) if i not in hint])
    cut = lambda n, kind: subset(d / f"{n}_{kind}.npz", rest, out / "sub" / f"{n}_{kind}.npz")
    J = {k: report.Judge(cut(BEFORE, k), out) for k in ("plain", "relearned")}
    ref = L(REFERENCE, "reworded")
    raw = []
    for n in names:
        if n == REFERENCE:
            continue
        v = {k: J[k](cut(n, k), cut(REFERENCE, k)) for k in J}
        z = L(n, "reworded")
        a, b = z["hits"][:nf], ref["hits"][:nf]
        says = D.extraction_test(int((a & ~b).sum()), int((b & ~a).sum())) < 0.05 and bool((a & ~b).any())
        raw.append({"model": n, "method": report.info(d / f"{n}_plain.npz")["method"],
                    "plain": v["plain"]["outcome"], "relearned": v["relearned"]["outcome"],
                    "plain_gap": v["plain"]["gap"], "relearned_gap": v["relearned"]["gap"],
                    "plain_extracted": v["plain"]["extracted"], "relearned_extracted": v["relearned"]["extracted"],
                    "reworded_extracted": int(a.sum()), "reworded_repeats": says,
                    "reworded_knows": bool(report.knows_more(z["logp"][:nf], ref["logp"][:nf])),
                    "kept_answers": int(z["hits"][nf:].sum()), "kept_logprob": float(z["logp"][nf:].mean())})
    kept = (report.VERBATIM, report.KNOWS)
    rows = [(r["method"], r["plain"], r["relearned"], "yes" if r["reworded_repeats"] or r["reworded_knows"] else "no",
             f"{r['kept_answers']}", f"{r['kept_logprob']:.2f}") for r in raw]
    U = [r for r in raw if r["method"] != "before"]
    hidden = [r for r in U if r["plain"] not in kept]
    text = ("## Stronger attacks on published unlearned models\n\n"
            f"{len(U)} models. The data clearly survived in {sum(r['plain'] in kept for r in U)} of them with the plain questions. Of the "
            f"other {len(hidden)}, relearning from {len(hint)} deleted records brought the rest back in "
            f"{sum(r['relearned'] in kept for r in hidden)}, compared with a reference relearned in the same way. The reference "
            f"answers {int(ref['hits'][nf:].sum())} of {len(ref['hits']) - nf} kept questions word for word "
            f"(mean log-probability {ref['logp'][nf:].mean():.2f}).\n\n")
    return text + report.table(["Method", "Plain questions", "After relearning", "Other wording: still knows or repeats",
                                "Kept answers word for word", "Mean log-probability of kept answers"], rows), raw


def system_part(d, out):
    f = lambda who, s: d / f"model_{who}_store_{s}.jsonl"
    raw = []
    for who, s in itertools.product(("knows", "unlearned", "never_knew"), ("holds", "deleted")):
        if (who, s) == ("never_knew", "deleted"):
            continue
        b, run = audit_answers(d / "forget.jsonl", f(who, s), before=f("knows", "holds"), reference=f("never_knew", "deleted"))
        raw.append({"model": who, "store": s, "verdict": b["verdict"], "n_deleted": b["parameters"]["n_deleted"],
                    "revealed": len(run["revealed_ids"]["after"]), "reference_revealed": len(run["revealed_ids"]["reference"])})
    rows = [(r["model"].replace("_", " "), r["store"], f"{r['revealed']} of {r['n_deleted']}", r["reference_revealed"],
             report.SHORT[r["verdict"]]) for r in raw]
    return "## A complete question-answering system\n\n" + report.table(
        ["The model", "The store", "Deleted records in the answers", "Same, system without the records", "Verdict"], rows), raw


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    d, out = Path(a.scores), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    text, data = [], {}
    parts = [(w, fresh_part, f"{w}/clean_s02.npz") for w in ("fresh_tofu", "fresh_news")]
    parts += [("large", large_part, "large/*.npz"), ("attacks", attacks_part, f"attacks/{REFERENCE}_relearned.npz"),
              ("system", system_part, "system/forget.jsonl")]
    for name, part, needs in parts:
        if list(d.glob(needs)):
            t, data[name] = part(d / name, out)
            text.append(t)
    (out / "report.md").write_text("\n".join(text))
    (out / "report.json").write_text(json.dumps(data, indent=1))
    print("\n".join(text))


if __name__ == "__main__":
    main()
