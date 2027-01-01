"""Rebuild a vector store without deleted records, so that no copy of them stays in its files.

A normal delete usually only hides a record. Here every live record is read through the database's own interface and
written to a *new* store; the new store therefore never contained the deleted ones. The copy is compared with the
original before it is reported as complete. The original is not changed: switching over and destroying it, with its
backups and snapshots, is up to the operator."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .audit.model import AuditError

BATCH = 1000


def _need(module, extra):
    try:
        return __import__(module)
    except ImportError as e:
        raise AuditError(f"rebuilding this kind of store needs the {extra} package") from e


def _same(a, b):
    # with cosine distance Chroma stores a normalised vector and its length, so a round trip changes the last digit
    a, b = np.asarray(a, "f4"), np.asarray(b, "f4")
    return a.shape == b.shape and np.allclose(a, b, rtol=1e-5, atol=1e-6)


def rebuild_chroma(src, dst, gone):
    chromadb = _need("chromadb", "chromadb")
    from chromadb.config import Settings
    if not (src / "chroma.sqlite3").is_file():
        raise AuditError(f"{src} is not a Chroma directory")
    opts = lambda: Settings(anonymized_telemetry=False)
    a, b = chromadb.PersistentClient(str(src), settings=opts()), chromadb.PersistentClient(str(dst), settings=opts())
    n, notes, what = 0, [], ["embeddings", "documents", "metadatas", "uris"]
    for c in a.list_collections():
        # the distance function and index settings belong to the collection; losing them would change search results
        conf = {k: v for k, v in (c.configuration or {}).items() if k in ("hnsw", "spann") and v}
        new = b.create_collection(c.name, metadata=c.metadata, configuration=conf or None, embedding_function=None)
        if (c.configuration or {}).get("embedding_function"):
            notes.append(f"collection {c.name}: set the embedding function again when you open it")
        ids = [i for i in c.get(include=[])["ids"] if i not in gone]
        for k in range(0, len(ids), BATCH):
            part = ids[k:k + BATCH]
            r = c.get(ids=part, include=what)
            kw = {f: r[f] for f in ("documents", "metadatas", "uris") if r.get(f) is not None and any(x is not None for x in r[f])}
            new.add(ids=r["ids"], embeddings=r["embeddings"], **kw)
            w, pos = new.get(ids=part, include=what), {i: j for j, i in enumerate(r["ids"])}
            order = [pos[i] for i in w["ids"]]
            if len(order) != len(part) or not _same(w["embeddings"], r["embeddings"][order]) or any(
                    w[f] != [r[f][j] for j in order] for f in kw):
                raise AuditError(f"collection {c.name}: the copy differs from the original")
        if new.count() != len(ids):
            raise AuditError(f"collection {c.name}: copied {new.count()} of {len(ids)} records")
        n += len(ids)
    return n, notes


def rebuild_lancedb(src, dst, gone, id_column="id"):
    lancedb = _need("lancedb", "lancedb")
    import pyarrow as pa
    import pyarrow.compute as pc
    tables = sorted(p.stem for p in src.glob("*.lance"))
    if not tables:
        raise AuditError(f"{src} holds no LanceDB tables")
    a, b, n, notes = lancedb.connect(str(src)), lancedb.connect(str(dst)), 0, []
    for name in tables:
        t = a.open_table(name)
        x = t.to_arrow()
        if id_column not in x.column_names:
            raise AuditError(f"table {name} has no column {id_column}; pass --id-column")
        x = x.filter(pc.invert(pc.is_in(pc.cast(x[id_column], pa.string()), pa.array(sorted(gone), pa.string()))))
        x = x.replace_schema_metadata(t.schema.metadata)
        if not b.create_table(name, x).to_arrow().equals(x):
            raise AuditError(f"table {name}: the copy differs from the original")
        if ix := [i.name for i in t.list_indices()]:
            notes.append(f"table {name}: create its indexes again ({', '.join(ix)})")
        n += x.num_rows
    return n, notes


ENGINES = {"chroma": rebuild_chroma, "lancedb": rebuild_lancedb}


def rebuild(engine, src, dst, gone, **kw):
    """Copy the live records of `src` to the new directory `dst`, leaving out the ids in `gone`.
    -> (records copied, things the operator still has to do)"""
    src, dst = Path(src), Path(dst)
    if engine not in ENGINES:
        raise AuditError(f"cannot rebuild {engine}; known: {', '.join(ENGINES)}")
    if not src.is_dir():
        raise AuditError(f"{src} is not a directory")
    if dst.exists() or src.resolve() in dst.resolve().parents:
        raise AuditError(f"{dst} must be a new directory outside the store")
    return ENGINES[engine](src, dst, {str(i) for i in gone}, **kw)
