import json

import numpy as np
import pytest

from recallml.audit import certificate as C
from recallml.audit import decision as D
from recallml.audit.model import AuditError
from recallml.audit.store import audit_store
from recallml.cli import main
from recallml.repair import rebuild

N, GONE = 300, 6


@pytest.fixture
def world(tmp_path):
    rng = np.random.default_rng(0)
    V = rng.normal(size=(N, 32)).astype("f4")
    T = [f"Note {i} " + " ".join("".join(rng.choice(list("abcdefgh"), 6)) for _ in range(20)) for i in range(N)]
    ids = [f"doc-{i}" for i in range(N)]

    def dump(name, ix):
        p = tmp_path / name
        p.write_text("".join(json.dumps({"id": ids[i], "vector": V[i].tolist(), "text": T[i]}) + "\n" for i in ix))
        return p
    return tmp_path, ids, V, T, dump("f.jsonl", range(GONE)), dump("c.jsonl", range(GONE, N))


def chroma(path):
    chromadb = pytest.importorskip("chromadb")
    from chromadb.config import Settings
    return chromadb.PersistentClient(str(path), settings=Settings(anonymized_telemetry=False))


@pytest.mark.parametrize("already_deleted", [True, False])
def test_chroma_rebuild_is_clean_and_keeps_everything_else(world, already_deleted):
    d, ids, V, T, f, c = world
    col = chroma(d / "old").create_collection("notes", metadata={"owner": "a"}, configuration={"hnsw": {"space": "cosine"}})
    col.add(ids=ids, embeddings=V, documents=T, metadatas=[{"n": i} if i % 2 else None for i in range(N)])
    chroma(d / "old").create_collection("empty")
    if already_deleted:
        col.delete(ids=ids[:GONE])
        assert audit_store(d / "old", f, c)[0]["verdict"] == D.LEAK         # a normal delete leaves the data behind
    C.generate_key(d / "k")
    code = main(["repair-store", "chroma", "--store", str(d / "old"), "--new-store", str(d / "new"), "--forget", str(f),
                 "--control", str(c), "--out", str(d / "audit"), "--key", str(d / "k/signing.key")])
    cert = json.loads((d / "audit/certificate.json").read_text())
    assert code == 0 and D.CLEAN in json.dumps(cert) and "original store must be" in json.dumps(cert)
    new = chroma(d / "new").get_collection("notes")
    got = new.get(include=["embeddings", "documents", "metadatas"])
    at = [int(i.split("-")[1]) for i in got["ids"]]
    assert sorted(at) == list(range(GONE, N)) and [T[i] for i in at] == got["documents"]
    assert np.allclose(got["embeddings"], V[at], atol=1e-6)
    assert [m and m["n"] for m in got["metadatas"]] == [i if i % 2 else None for i in at]
    assert new.metadata == {"owner": "a"} and new.configuration["hnsw"]["space"] == "cosine"
    assert chroma(d / "new").get_collection("empty").count() == 0
    assert chroma(d / "old").get_collection("notes").count() == N - GONE * already_deleted      # the original is untouched


def test_lancedb_rebuild(world):
    lancedb = pytest.importorskip("lancedb")
    import pyarrow as pa
    d, ids, V, T, f, c = world
    t = lancedb.connect(str(d / "old")).create_table("notes", pa.table({
        "key": ids, "text": T, "vector": pa.FixedSizeListArray.from_arrays(pa.array(V.ravel()), 32)}))
    t.delete(f"key = '{ids[0]}'")
    with pytest.raises(AuditError, match="no column id"):
        rebuild("lancedb", d / "old", d / "bad", ids[:GONE])
    n, todo = rebuild("lancedb", d / "old", d / "new", ids[:GONE], id_column="key")
    assert (n, todo) == (N - GONE, [])
    assert lancedb.connect(str(d / "new")).open_table("notes").to_arrow()["key"].to_pylist() == ids[GONE:]
    assert audit_store(d / "old", f, c, store_holds="vectors")[0]["verdict"] == D.LEAK
    assert audit_store(d / "new", f, c, store_holds="vectors")[0]["verdict"] == D.CLEAN


def test_never_overwrites(world):
    d, *_ = world
    (d / "s").mkdir()
    for dst in (d / "s", d / "s/inside"):
        with pytest.raises(AuditError, match="new directory"):
            rebuild("chroma", d / "s", dst, [])
    with pytest.raises(AuditError, match="not a Chroma"):
        rebuild("chroma", d / "s", d / "n", [])
