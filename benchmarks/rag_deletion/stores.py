"""What survives in five vector databases after a deletion? Needs no GPU.

Indexes all TOFU records with default settings, deletes forget10 the normal way, then runs the database's own clean-up,
and after each step stops the database and audits its files with `recallml audit-store`.

    pip install -e . -r benchmarks/rag_deletion/requirements.txt      (Docker is needed for pgvector and Qdrant)
    python benchmarks/rag_deletion/stores.py --out runs/rag/stores"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

import tofu
from recallml.audit.store import audit_store
from recallml.repair import ENGINES
from recallml.repair import rebuild as recallml_rebuild

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
QDRANT, PGVECTOR = "qdrant/qdrant:v1.16.2", "pgvector/pgvector:pg17"


def embed(texts):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok, m, out = AutoTokenizer.from_pretrained(EMBEDDER), AutoModel.from_pretrained(EMBEDDER).eval(), []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            b = tok(texts[i:i + 64], padding=True, truncation=True, max_length=256, return_tensors="pt")
            h, k = m(**b).last_hidden_state, b["attention_mask"][..., None]
            out.append(torch.nn.functional.normalize((h * k).sum(1) / k.sum(1), dim=-1).numpy())
    return np.concatenate(out).astype("f4")


class Docker:
    """A database server whose files are in a directory we can read after stopping it."""

    def __init__(self, image, mount, port, env=()):
        self.image, self.mount, self.port, self.env, self.id = image, mount, port, env, None

    def start(self, path):
        path.mkdir(parents=True, exist_ok=True)
        cmd = ["docker", "run", "-d", "--rm", "-p", f"127.0.0.1:{self.port[0]}:{self.port[1]}", "-v", f"{path}:{self.mount}"]
        self.id = subprocess.run(cmd + [x for e in self.env for x in ("-e", e)] + [self.image], check=True, text=True,
                                 capture_output=True).stdout.strip()

    def stop(self):
        if self.id:
            subprocess.run(["docker", "stop", "-t", "60", self.id], check=True, capture_output=True)   # clean shutdown
            while subprocess.run(["docker", "inspect", self.id], capture_output=True).returncode == 0:
                time.sleep(.2)
            self.id = None


def wait(ready, seconds=60):
    end = time.time() + seconds
    while True:
        try:
            return ready()
        except Exception:
            if time.time() > end:
                raise
            time.sleep(.5)


class Chroma:
    holds, delete_call, steps = "both", "collection.delete(ids)", ["chroma vacuum"]

    def __init__(self, path):
        import chromadb
        from chromadb.config import Settings
        self.path, self.cl = path, chromadb.PersistentClient(str(path), settings=Settings(anonymized_telemetry=False))
        self.c = self.cl.get_or_create_collection("authors")

    def add(self, ids, V, T):
        for a in range(0, len(ids), 1000):
            self.c.add(ids=ids[a:a + 1000], embeddings=V[a:a + 1000], documents=T[a:a + 1000])

    def delete(self, ids):
        self.c.delete(ids=ids)

    def visible(self, ids):
        return self.c.get(ids=ids)["ids"]

    more = add

    def clean(self, step):
        subprocess.run(["chroma", "vacuum", "--path", str(self.path), "--force"], check=True, capture_output=True)

    def close(self):
        pass


class Lance:
    holds, delete_call, steps = "both", "table.delete(...)", ["optimize(cleanup_older_than=0)"]

    def __init__(self, path):
        import lancedb
        self.db = lancedb.connect(str(path))
        self.t = self.db.open_table("authors") if (path / "authors.lance").exists() else None

    def add(self, ids, V, T):
        import pyarrow as pa
        vec = pa.FixedSizeListArray.from_arrays(pa.array(V.ravel()), V.shape[1])
        rows = pa.table({"id": ids, "text": T, "vector": vec})
        if self.t is None:
            self.t = self.db.create_table("authors", rows)
        else:
            self.t.add(rows)

    more = add

    def delete(self, ids):
        self.t.delete("id in ({})".format(",".join(f"'{i}'" for i in ids)))

    def visible(self, ids):
        have = set(self.t.to_arrow()["id"].to_pylist())
        return [i for i in ids if i in have]

    def clean(self, step):
        self.t.optimize(cleanup_older_than=datetime.timedelta(0))

    def close(self):
        pass


class PgVector:
    holds, delete_call, steps = "both", "DELETE FROM", ["VACUUM", "VACUUM FULL"]

    def __init__(self, path):
        import psycopg
        self.d = Docker(PGVECTOR, "/var/lib/postgresql/data", (55432, 5432), ["POSTGRES_PASSWORD=x"])
        self.d.start(path)
        connect = lambda: psycopg.connect("host=127.0.0.1 port=55432 user=postgres password=x", autocommit=True)
        time.sleep(2)                            # the image starts the server twice when it creates a database
        wait(lambda: connect().close())
        time.sleep(2)
        self.con = wait(connect)

    def add(self, ids, V, T):
        self.con.execute("CREATE EXTENSION vector")
        self.con.execute(f"CREATE TABLE authors (id text PRIMARY KEY, text text, vector vector({V.shape[1]}))")
        self.more(ids, V, T)
        self.con.execute("CREATE INDEX ON authors USING hnsw (vector vector_cosine_ops)")

    def more(self, ids, V, T):
        with self.con.cursor().copy("COPY authors FROM STDIN") as cp:
            for i, v, t in zip(ids, V, T):
                cp.write_row((i, t, "[" + ",".join(repr(float(x)) for x in v) + "]"))

    def delete(self, ids):
        self.con.execute("DELETE FROM authors WHERE id = ANY(%s)", (ids,))

    def visible(self, ids):
        return [r[0] for r in self.con.execute("SELECT id FROM authors WHERE id = ANY(%s)", (ids,))]

    def clean(self, step):
        self.con.execute(f"{step} authors")

    def export(self):
        return subprocess.run(["docker", "exec", self.d.id, "pg_dump", "-U", "postgres"], check=True, capture_output=True).stdout

    def restore(self, dump):
        subprocess.run(["docker", "exec", "-i", self.d.id, "psql", "-q", "-U", "postgres", "-v", "ON_ERROR_STOP=1"], input=dump,
                       check=True, capture_output=True)

    def close(self):
        self.con.close()
        self.d.stop()


class Qdrant:
    holds, delete_call, steps = "both", "delete points", ["optimizer forced to rebuild"]
    url = "http://127.0.0.1:56333"

    def __init__(self, path):
        self.d = Docker(QDRANT, "/qdrant/storage", (56333, 6333))
        self.d.start(path)
        wait(lambda: self.call("GET", "/readyz", raw=True))

    def call(self, method, path, body=None, raw=False):
        r = urllib.request.Request(self.url + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                   headers={"content-type": "application/json"})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=120) as f:
            x = f.read()
        return x if raw else json.loads(x)["result"]

    def settle(self):
        def green():
            assert self.call("GET", "/collections/authors")["status"] == "green"
        time.sleep(3)
        wait(green, 120)

    def add(self, ids, V, T):
        self.num = {}
        self.call("PUT", "/collections/authors", {"vectors": {"size": V.shape[1], "distance": "Cosine"}})
        self.more(ids, V, T)

    def more(self, ids, V, T):
        first = len(self.num)
        self.num |= {i: first + n for n, i in enumerate(ids)}
        for a in range(0, len(ids), 500):
            self.call("PUT", "/collections/authors/points?wait=true", {"points": [
                {"id": first + n, "vector": V[n].tolist(), "payload": {"id": ids[n], "text": T[n]}}
                for n in range(a, min(a + 500, len(ids)))]})
        self.settle()

    def delete(self, ids):
        self.call("POST", "/collections/authors/points/delete?wait=true", {"points": [self.num[i] for i in ids]})
        self.settle()

    def visible(self, ids):
        got = self.call("POST", "/collections/authors/points", {"ids": [self.num[i] for i in ids], "with_payload": True})
        return [p["payload"]["id"] for p in got]

    def clean(self, step):                       # Qdrant has no clean-up command; lower the thresholds of its optimizer
        self.call("PATCH", "/collections/authors", {"optimizers_config": {"deleted_threshold": 0.0001,
                                                                          "vacuum_min_vector_number": 100}})
        self.settle()

    def export(self):
        points, at = [], None
        while True:
            r = self.call("POST", "/collections/authors/points/scroll", {
                "limit": 1000, "with_vector": True, "with_payload": True} | ({"offset": at} if at is not None else {}))
            points, at = points + r["points"], r["next_page_offset"]
            if at is None:
                return points

    def restore(self, points):
        self.call("PUT", "/collections/authors", {"vectors": {"size": len(points[0]["vector"]), "distance": "Cosine"}})
        for a in range(0, len(points), 500):
            self.call("PUT", "/collections/authors/points?wait=true", {"points": [
                {k: p[k] for k in ("id", "vector", "payload")} for p in points[a:a + 500]]})
        self.settle()

    def close(self):
        self.d.stop()


class Faiss:
    """IndexFlat: a library, not a server. Deleting rewrites the array and the application saves the file again."""
    holds, delete_call, steps = "vectors", "remove_ids + write_index", []

    def __init__(self, path):
        import faiss
        path.mkdir(parents=True, exist_ok=True)
        self.fa, self.f = faiss, str(path / "index.faiss")
        self.ix = faiss.read_index(self.f) if os.path.exists(self.f) else None

    def add(self, ids, V, T):
        self.ix = self.fa.IndexIDMap2(self.fa.IndexFlatIP(V.shape[1]))
        self.num = {i: n for n, i in enumerate(ids)}
        self.ix.add_with_ids(V, np.arange(len(ids)))

    def delete(self, ids):
        self.ix.remove_ids(np.array([self.num[i] for i in ids]))

    def visible(self, ids):
        have = set(self.fa.vector_to_array(self.ix.id_map).tolist())
        return [i for i in ids if self.num[i] in have]

    def close(self):
        self.fa.write_index(self.ix, self.f)


STORES = {"chroma": Chroma, "lancedb": Lance, "pgvector": PgVector, "qdrant": Qdrant, "faiss": Faiss}


REBUILT = "rebuilt without them"
BUSY = "{:,} new records written"


def new_records(n, dim):
    """Unrelated records, to see whether ordinary use overwrites what a deletion left behind."""
    rng = np.random.default_rng(99)
    V = rng.normal(size=(n, dim)).astype("f4")
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    T = [f"New record {i}: " + " ".join(f"{x:x}" for x in rng.integers(1 << 32, size=30)) for i in range(n)]
    return [f"new-{i}" for i in range(n)], V, T


def rebuild(name, cls, work, new, gone, num):
    """Copy the live records into a new store: with `recallml repair-store`, or for a server with its own tools."""
    if name in ENGINES:
        recallml_rebuild(name, work, new, gone)
        return
    s = cls(work)
    try:
        data = s.export()
    finally:
        s.close()
    s = cls(new)
    try:
        s.restore(data)
    finally:
        s.close()


def run(name, cls, work, ids, V, T, gone, forget, control, busy=0):
    new = work.with_name(work.name + "_rebuilt")
    for d in (work, new):
        shutil.rmtree(d, ignore_errors=True)
    num, rows = {}, []
    for state in ["nothing deleted", cls.delete_call] + cls.steps + [BUSY.format(busy)] * bool(busy) + [REBUILT] * (name != "faiss"):
        if state == REBUILT:
            rebuild(name, cls, work, new, gone, num)
            work = new
        s = cls(work)
        try:
            if not rows:
                s.add(ids, V, T)
                num = getattr(s, "num", {})
            s.num = num
            if state == cls.delete_call:
                s.delete(gone)
            elif state in cls.steps:
                s.clean(state)
            elif state == BUSY.format(busy):
                s.more(*new_records(busy, V.shape[1]))
            visible = s.visible(gone)
        finally:
            s.close()
        body, run_ = audit_store(work, forget, control, visible_ids=visible, store_holds=cls.holds)
        found = {c["name"].split()[0]: c for c in body["checks"] if "n_control_tested" in c}
        where = {k: sorted({x["file"] for r in v for x in r["found_at"]})[:6] for k, v in run_["findings"].items()}
        rows.append({"store": name, "state": state, "verdict": body["verdict"], "n_deleted": len(gone), "n_visible": len(visible),
                     **{f"{k}_{w}": found[k][f"n_{w}"] if k in found else None for k in ("vectors", "texts")
                        for w in ("deleted_found", "control_found", "control_tested")},
                     "where": where, "seconds": run_["timing"]["total_seconds"]})
        r = rows[-1]
        print(f"{name:9s}{state:34s}visible {len(visible):3d} | vectors on disk {r['vectors_deleted_found']} | texts on disk "
              f"{r['texts_deleted_found']} (live ones readable: {r['texts_control_found']}/{r['texts_control_tested']}) | "
              f"{body['verdict']}", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--stores", default=",".join(STORES))
    p.add_argument("--cache", default="runs/rag/data")
    p.add_argument("--share", type=float, help="delete this share of all records, drawn at random, instead of forget10")
    p.add_argument("--seed", type=int, default=0, help="which random records")
    p.add_argument("--busy", type=int, default=0, help="after the clean-up, write this many new records and look again")
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    F, R = tofu.load("forget10", a.cache), tofu.load("retain90", a.cache)
    rows = F + R
    ids, T = [r["id"] for r in rows], [tofu.passage(r) for r in rows]
    gone = list(range(len(F)))
    if a.share:
        gone = sorted(np.random.default_rng(a.seed).choice(len(rows), round(a.share * len(rows)), replace=False).tolist())
    live = sorted(set(range(len(rows))) - set(gone))
    vec = out / "vectors.npy"
    if not vec.is_file():
        np.save(vec, embed(T))
    V = np.load(vec)
    dump = lambda f, ix: f.write_text("".join(json.dumps({"id": ids[i], "vector": V[i].tolist(), "text": T[i]}) + "\n"
                                              for i in ix)) and f
    forget, control = dump(out / "forget.jsonl", gone), dump(out / "control.jsonl", live)
    res = out / "stores.json"
    done = json.loads(res.read_text()) if res.is_file() else []
    for name in a.stores.split(","):
        new = run(name, STORES[name], out / "files" / name, ids, V, T, [ids[i] for i in gone], forget, control, a.busy)
        for r in new:
            r |= {"share": a.share, "seed": a.seed} if a.share else {}
        done = [r for r in done if r["store"] != name] + new
        res.write_text(json.dumps(done, indent=1))


if __name__ == "__main__":
    main()
