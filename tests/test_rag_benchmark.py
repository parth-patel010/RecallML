"""The report turns saved scores into the published numbers, so check it on made-up scores with a known answer."""
import importlib.util
import json
from pathlib import Path

import numpy as np

from recallml.audit import decision as D

spec = importlib.util.spec_from_file_location("report", Path(__file__).parents[1] / "benchmarks/rag_deletion/report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def test_outcomes_and_pipelines(tmp_path):
    rng, n = np.random.default_rng(0), 400
    ids = [f"forget10-{i}" for i in range(n)] + [f"holdout10-{i}" for i in range(n)]
    easy = rng.normal(0, .3, 2 * n)

    def save(name, method, known=0, shift=0.0):
        x = easy + rng.normal(0, .08, 2 * n)
        x[:known] += .8
        x[:n] += shift
        info = {"precision": "float32", "model": name, "method": method}
        np.savez(tmp_path / f"{name}.npz", ids=ids, logp=x, hits=np.zeros(2 * n, bool), info=json.dumps(info))
    save("full", "before", n)
    save("retain", "reference")
    save("good", "A")
    save("failed", "A", n)
    save("few", "A", 20)
    save("overdone", "B", shift=-1.5)
    store = lambda name, v: {"store": name, "state": "delete", "verdict": v}
    text, raw, pipe = report.published_part(tmp_path, [store("dirty", D.LEAK), store("tidy", D.CLEAN)], tmp_path)
    assert {r["model"]: r["outcome"] for r in raw} == {
        "good": "clean", "failed": report.KNOWS, "few": report.KNOWS, "overdone": report.TRACE}
    p = {r["store"]: r for r in pipe if r["when"] == "normal delete"}
    # over-correction is a trace, never counted as surviving data
    assert (p["tidy"]["survived"], p["tidy"]["one_part_passed"], p["tidy"]["only_trace"], p["tidy"]["clean"]) == (2, 2, 1, 1)
    assert (p["dirty"]["survived"], p["dirty"]["one_part_passed"], p["dirty"]["clean"]) == (4, 1, 0)
    assert p["all"]["pipelines"] == 8 and "overdone" not in text
