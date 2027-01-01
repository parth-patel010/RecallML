"""Numbers and tables of the RAG deletion section, from benchmarks/rag_deletion/results/report.json.
-> paper/generated/rag_numbers.tex, rag_stores.tex, rag_known.tex, rag_published.tex"""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORD = {0.0: "Clean", 0.01: "One", 0.05: "Five", 0.2: "Twenty", 1.0: "All"}
LABEL = {0.0: "Nothing missed", 0.01: r"1\% missed", 0.05: r"5\% missed", 0.2: r"20\% missed", 1.0: "Nothing deleted"}
LEAK, CLEAN = "leakage_detected", "no_detectable_leakage"
NAMES = {"chroma": "Chroma", "lancedb": "LanceDB", "pgvector": "pgvector", "qdrant": "Qdrant", "faiss": "FAISS (flat)"}
OUTCOMES = {"repeats answers": "Verbatim", "still knows": "Knows", "weak signs": "Weak", "only a trace": "Trace", "clean": "Clean"}


def compute(d):
    m, known = {}, []
    for s in sorted(WORD):
        rows = [r for r in d["known"] if r["share"] == s]
        v = {j: [r["verdict"] for r in rows if r["joint_rule"] == j] for j in (False, True)}
        n, w = len(v[True]), WORD[s]
        m |= {f"Known{w}N": n, f"Known{w}Models": len({r["after"] for r in rows}), f"Known{w}Usual": v[False].count(LEAK),
              f"Known{w}UsualClean": v[False].count(CLEAN), f"Known{w}Joint": v[True].count(LEAK),
              f"Known{w}JointPct": f"{100 * v[True].count(LEAK) / n:.0f}"}
        known.append((LABEL[s], m[f"Known{w}Models"], n, v[False].count(LEAK), v[False].count(CLEAN), v[True].count(LEAK),
                      v[True].count(CLEAN)))
    P, c = d["published"], collections.Counter(r["outcome"] for r in d["published"])
    m["PubN"] = len(P)
    for k, w in OUTCOMES.items():
        m |= {f"Pub{w}": c[k], f"Pub{w}Pct": f"{100 * c[k] / len(P):.0f}"}
    sure = c["repeats answers"] + c["still knows"]
    m |= {"PubSurvived": sure, "PubSurvivedPct": f"{100 * sure / len(P):.0f}", "PubMaxVerbatim": max(r["extracted"] for r in P),
          "PubMethods": len({r["method"] for r in P})}
    after = {}
    for r in d["stores"]:
        if r["state"] != "nothing deleted":
            after.setdefault(r["store"], r)
    m |= {"StoreN": len(after), "StoreDeleted": d["stores"][0]["n_deleted"],
          "StoreKept": sum(r["vectors_deleted_found"] == r["n_deleted"] for r in after.values())}
    return m, known


def tex(s):
    return str(s).replace("_", r"\_").replace("<", r"$<$").replace(">", r"$>$")


def table(spec, head, rows):
    return "\n".join([rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(head) + r" \\", r"\midrule",
                      *(" & ".join(map(str, r)) + r" \\" for r in rows), r"\bottomrule", r"\end{tabular}"]) + "\n"


def main():
    d = json.loads((ROOT / "benchmarks/rag_deletion/results/report.json").read_text())
    out = ROOT / "paper/generated"
    m, known = compute(d)
    (out / "rag_numbers.tex").write_text("".join(rf"\newcommand{{\RRag{k}}}{{{v}}}" + "\n" for k, v in m.items()))
    (out / "rag_known.tex").write_text(table("lrrrrrr", [
        "Truth", "Models", "Audits", "Single: leak", "Single: clean", "Joint: leak", "Joint: clean"], known))
    rows, last = [], None
    for r in d["stores"]:
        if r["state"] != "nothing deleted":
            text = "--" if r["texts_control_tested"] is None else r["texts_deleted_found"] if r["texts_control_found"] else "unreadable"
            rows.append((NAMES[r["store"]] if r["store"] != last else "", r"\texttt{" + tex(r["state"]) + "}", r["n_visible"],
                         r["vectors_deleted_found"], text))
            last = r["store"]
    (out / "rag_stores.tex").write_text(table("llrrr", ["Store", "After", "API returns", "Vectors in files", "Texts in files"], rows))
    by = collections.defaultdict(collections.Counter)
    for r in d["published"]:
        by[r["method"]][r["outcome"]] += 1
        by["All"][r["outcome"]] += 1
    rows = [(k, sum(by[k].values()), *(by[k][o] for o in OUTCOMES)) for k in sorted(set(by) - {"All"}) + ["All"]]
    (out / "rag_published.tex").write_text(table("lrrrrrr", [
        "Method", "Models", "Verbatim", "Still knows", "Weak signs", "Trace only", "Passed"], rows))


if __name__ == "__main__":
    main()
