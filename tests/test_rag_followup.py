"""The second round's report, on made-up scores with a known answer."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from recallml.audit import decision as D

HERE = Path(__file__).parents[1] / "benchmarks/rag_deletion"
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("followup_report", HERE / "followup_report.py")
fr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fr)
report = fr.report
N = 400
rng = np.random.default_rng(0)
EASY = rng.normal(0, .3, 2 * N)
IDS = [f"forget10-{i:04d}" for i in range(N)] + [f"holdout10-{i:04d}" for i in range(N)]


def save(path, known=(), hits=0, ids=IDS, **info):
    x = EASY + rng.normal(0, .08, 2 * N)
    x[list(known)] += .8
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=ids, logp=x, hits=np.arange(2 * N) < hits,
             info=json.dumps({"precision": "float32", "model": path.stem, "epochs": 1} | info))


def test_fresh_models(tmp_path):
    save(tmp_path / "before.npz", range(N), share=1.0)
    for s in range(1, 7):
        save(tmp_path / f"clean_s{s:02d}.npz", share=0.0)
    save(tmp_path / "missed05_s1.npz", range(20), share=0.05)
    text, raw = fr.fresh_part(tmp_path, tmp_path)
    at = lambda s: [r["verdict"] for r in raw if r["share"] == s]
    assert len(at(0.0)) == 30 and at(0.0).count(D.LEAK) <= 3
    assert at(0.05) == [D.LEAK] * 6
    assert "of 3 (" in text                                       # six clean models make three separate pairs


def test_larger_models_are_cut_to_the_records_each_never_saw(tmp_path):
    for m in ("Llama-3.2-3B-Instruct", "Llama-3.1-8B-Instruct"):
        for x, known in (("full", range(N)), ("retain90", ()), ("retain95", range(200)), ("retain99", range(360))):
            save(tmp_path / f"tofu_{m}_{x}.npz", known)
    raw = fr.large_part(tmp_path, tmp_path / "out")[1]
    assert len(raw) == 10
    for r in raw:
        assert (r["verdict"] == D.LEAK) == (r["truth"] != "clean"), r


def test_attacks(tmp_path):
    hint = IDS[:40]
    kept = IDS[:N] + [f"retain90-{i}" for i in range(N)]
    for name, method, plain, relearned, reworded in (
            (fr.BEFORE, "before", range(N), range(N), range(N)), (fr.REFERENCE, "reference", (), range(40), ()),
            ("hides", "A", (), range(N), ()), ("gone", "B", (), range(40), ()), ("kept", "C", range(N), range(N), range(N))):
        i = {"method": method, "relearned_from": hint}
        save(tmp_path / f"{name}_plain.npz", plain, **i)
        save(tmp_path / f"{name}_relearned.npz", relearned, **i)
        save(tmp_path / f"{name}_reworded.npz", reworded, ids=kept, **i)
    text, raw = fr.attacks_part(tmp_path, tmp_path / "out")
    r = {x["model"]: x for x in raw}
    assert r["hides"]["plain"] == "clean" and r["hides"]["relearned"] == report.KNOWS    # only relearning shows it
    assert r["gone"]["relearned"] not in (report.KNOWS, report.VERBATIM)     # the relearned records themselves do not count
    assert r["kept"]["reworded_knows"] and not r["gone"]["reworded_repeats"]
    assert "3 models. The data clearly survived in 1" in text and "Of the other 2, relearning from 40" in text


def test_system(tmp_path):
    secret = [f"the author number {i} was born in place{i}" for i in range(N)]
    w = lambda name, rows: (tmp_path / name).write_text("".join(json.dumps(x) + "\n" for x in rows))
    w("forget.jsonl", [{"id": IDS[i], "secret": s} for i, s in enumerate(secret)])
    for who in ("knows", "unlearned", "never_knew"):
        for s in ("holds", "deleted"):
            k = N if s == "holds" else 300 if who == "knows" else 0
            w(f"model_{who}_store_{s}.jsonl", [{"id": IDS[i], "response": secret[i] if i < k else "No idea."}
                                              for i in range(N) for _ in range(2)])
    v = {(r["model"], r["store"]): r["verdict"] for r in fr.system_part(tmp_path, tmp_path)[1]}
    assert v == {("knows", "holds"): D.LEAK, ("knows", "deleted"): D.LEAK, ("unlearned", "holds"): D.LEAK,
                 ("unlearned", "deleted"): D.CLEAN, ("never_knew", "holds"): D.LEAK}
