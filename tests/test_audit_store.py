import json
import sqlite3

import numpy as np
import pytest

from recallml.audit import decision as D
from recallml.audit import store as ST
from recallml.audit.model import AuditError

N, DIM = 400, 48


@pytest.fixture
def world(tmp_path):
    rng = np.random.default_rng(0)
    V = rng.normal(size=(N, DIM)).astype("f4")
    T = [f"Note {i} " + " ".join("".join(rng.choice(list("abcdefgh"), 6)) for _ in range(20)) for i in range(N)]

    def dump(name, ix, **drop):
        p = tmp_path / name
        p.write_text("".join(json.dumps({"id": f"doc-{i}", "vector": V[i].tolist(), "text": T[i]} | drop) + "\n" for i in ix))
        return p
    return tmp_path, V, T, dump, dump("f.jsonl", range(10)), dump("c.jsonl", range(100, 130))


def test_tombstoned_vector_is_found_and_compaction_clears_it(world):
    """FR-3: the record is hidden from search but its bytes are still in the file."""
    d, V, _, _, f, c = world
    s = d / "store"
    s.mkdir()
    (s / "vectors.bin").write_bytes(b"HDR" + V.tobytes())                       # odd offset: unaligned floats
    (s / "tombstones.json").write_text(json.dumps([f"doc-{i}" for i in range(10)]))
    b, run = ST.audit_store(s, f, c, store_holds="vectors", visible_ids=[])
    assert b["verdict"] == D.LEAK and b["checks"][0]["n_deleted_found"] == 10
    first = run["findings"]["vectors in the store"][0]
    assert first["id"] == "doc-0" and first["found_at"][0] == {"file": "vectors.bin", "byte_offset": 3}
    (s / "vectors.bin").write_bytes(V[10:].tobytes())
    b, _ = ST.audit_store(s, f, c, store_holds="vectors")
    assert b["verdict"] == D.CLEAN and b["assurance_tier"] == "data-level"


def test_unreadable_format_is_inconclusive_not_clean(world):
    import zlib
    d, V, _, _, f, c = world
    (d / "s.bin").write_bytes(zlib.compress(V.tobytes()))
    b, _ = ST.audit_store(d / "s.bin", f, c, store_holds="vectors")
    assert b["verdict"] == D.UNSURE and "cannot read this format" in b["reasons"][0]


def test_sqlite_delete_leaves_residue_until_vacuum(world):
    d, V, T, _, f, c = world
    p = d / "v.db"
    con = sqlite3.connect(p)
    con.execute("pragma secure_delete=off")
    con.execute("create table t (id, v blob, x text)")
    con.executemany("insert into t values (?,?,?)", [(f"doc-{i}", V[i].tobytes(), T[i]) for i in range(N)])
    con.commit()
    con.execute("delete from t where rowid <= 10")
    con.commit()
    assert con.execute("select count(*) from t where id='doc-1'").fetchone() == (0,)
    assert ST.audit_store(p, f, c)[0]["verdict"] == D.LEAK
    con.execute("vacuum")
    con.close()
    assert ST.audit_store(p, f, c)[0]["verdict"] == D.CLEAN


def test_normalised_and_float64_copies_and_json_text(world):
    d, V, T, _, f, c = world
    U = V / np.linalg.norm(V, axis=1, keepdims=True)
    for a in (U.astype("f4"), V.astype("f8")):
        (d / "s.bin").write_bytes(a.tobytes())
        assert ST.audit_store(d / "s.bin", f, c, store_holds="vectors")[0]["checks"][0]["n_deleted_found"] == 10
    src = d / "src"
    src.mkdir()
    (src / "chunks.json").write_text(json.dumps(T))
    (d / "s.bin").write_bytes(V[10:].tobytes())
    b, _ = ST.audit_store(d / "s.bin", f, c, sources=[src], store_holds="vectors")
    assert b["verdict"] == D.LEAK and "source files" in b["reasons"][0]


def test_records_across_read_boundaries(world, monkeypatch):
    d, V, T, _, f, c = world
    monkeypatch.setattr(ST, "CHUNK", 257)
    blob = V.tobytes() + "\n".join(T).encode()
    (d / "s.bin").write_bytes(blob)
    b, run = ST.audit_store(d / "s.bin", f, c)
    assert [x["n_deleted_found"] for x in b["checks"]] == [10, 10]
    at = run["findings"]["texts in the store"][3]["found_at"][0]["byte_offset"]
    assert blob[at:].startswith(T[3].encode()[:20])


def test_content_shared_with_live_records_is_not_residue(world):
    d, V, T, dump, _, _ = world
    f = dump("f2.jsonl", range(10), text=T[100])                                # same boilerplate as a live record
    c = dump("c2.jsonl", range(100, 130))
    (d / "s.bin").write_bytes(V[10:].tobytes() + "\n".join(T[100:]).encode())
    b, _ = ST.audit_store(d / "s.bin", f, c)
    assert b["verdict"] == D.CLEAN and "10 deleted text(s)" in b["known_limitations"][0]


def test_still_searchable_ids_are_a_leak_and_bad_input_is_refused(world):
    d, V, _, dump, f, c = world
    (d / "s.bin").write_bytes(V[10:].tobytes())
    assert ST.audit_store(d / "s.bin", f, c, store_holds="vectors", visible_ids=["doc-3"])[0]["verdict"] == D.LEAK
    with pytest.raises(AuditError, match="both"):
        ST.audit_store(d / "s.bin", f, f)
    with pytest.raises(AuditError, match="needs a vector or a text"):
        ST.audit_store(d / "s.bin", dump("f3.jsonl", range(3), vector=None, text="short"), c)


def test_real_store_hnswlib(world):
    hnswlib = pytest.importorskip("hnswlib")
    d, V, _, _, f, c = world
    ix = hnswlib.Index(space="cosine", dim=DIM)
    ix.init_index(N)
    ix.add_items(V, np.arange(N))
    for i in range(10):
        ix.mark_deleted(i)
    assert not set(ix.knn_query(V[:10], k=5)[0].ravel()) & set(range(10))        # search hides them
    ix.save_index(str(d / "ix.bin"))
    assert ST.audit_store(d / "ix.bin", f, c, store_holds="vectors")[0]["checks"][0]["n_deleted_found"] == 10


def test_real_store_chroma(world):
    chromadb = pytest.importorskip("chromadb")
    d, V, T, _, f, c = world
    s = d / "chroma"
    col = chromadb.PersistentClient(str(s), settings=chromadb.config.Settings(anonymized_telemetry=False)) \
        .create_collection("notes")
    ids = [f"doc-{i}" for i in range(N)]
    col.add(ids=ids, embeddings=V, documents=T)
    col.delete(ids=ids[:10])
    assert col.get(ids=ids[:10])["ids"] == []
    assert ST.audit_store(s, f, c, visible_ids=[])[0]["verdict"] == D.LEAK


def test_tiny_files_and_wording_shared_with_live_records(world):
    d, V, T, dump, f, c = world
    s = d / "pg"
    s.mkdir()
    (s / "PG_VERSION").write_text("17\n")                                       # shorter than one number
    (s / "empty").write_bytes(b"")
    # a deleted record that starts like a live one: only its own words may count as residue
    start = T[100][:60]
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    rows[0]["text"] = start + " and then words that no live record has, which are only in this one"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (s / "t").write_bytes("\n".join(T[10:]).encode())
    b, _ = ST.audit_store(s, f, c, store_holds="text")
    assert b["verdict"] == D.CLEAN and b["checks"][0]["n_deleted_tested"] == 10
    (s / "left").write_bytes(rows[0]["text"].encode())
    assert ST.audit_store(s, f, c, store_holds="text")[0]["checks"][0]["n_deleted_found"] == 1
