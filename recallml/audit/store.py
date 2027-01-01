"""FR-3: is a deleted record physically gone from a vector store, or only hidden from search?

Many stores mark a record as deleted and keep its bytes until a compaction. This check reads the
store's files directly and looks for the deleted vectors (as floating-point values) and text. It
works without a client for any store that keeps them uncompressed on disk.

Not finding anything means nothing if the scanner cannot read the format (compression, quantisation,
encryption). So the same scan also looks for *control* records that are known to be live. Only when it
finds those does "not found" count as evidence."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import certificate as C
from . import decision as D
from .llm import read_jsonl
from .model import AuditError

WINDOW = 16                 # vector values per probe; long vectors get probes at start, middle and end
REL_TOL = 1e-5              # stores that normalise vectors differ from our copy in the last bits
TEXT_PROBE, MIN_TEXT = 48, 16
CHUNK = 1 << 26
MIN_CONTROL_FOUND = 0.95    # share of live control records the scan must find before silence counts


def _vec_probes(v):
    v = np.asarray(v, float)
    norm = np.linalg.norm(v)
    if v.ndim != 1 or len(v) < 4 or not np.isfinite(v).all() or norm == 0:
        raise AuditError("vectors must be non-zero lists of at least 4 finite numbers")
    n = min(WINDOW, len(v))
    starts = sorted({0, (len(v) - n) // 2, len(v) - n})
    out = []
    for w in (v,) if np.isclose(norm, 1, atol=1e-6) else (v, v / norm):
        out += [w[s:s + n] for s in starts if np.count_nonzero(w[s:s + n]) >= 4]
    return out


def _encodings(t):
    return {t.encode(), json.dumps(t)[1:-1].encode(), json.dumps(t, ensure_ascii=False)[1:-1].encode()}


def _text_probes(t):
    """Byte strings from the start, middle and end, also as they appear inside JSON."""
    out = set()
    for enc in _encodings(t):
        if len(enc) >= MIN_TEXT:
            for s in {0, max(0, (len(enc) - TEXT_PROBE) // 2), max(0, len(enc) - TEXT_PROBE)}:
                out.add(enc[s:s + TEXT_PROBE])
    return out


class _VectorIndex:
    """All vector probes, searchable in a float array in one pass."""

    def __init__(self, probes):                                    # [(record index, window)]
        self.by_len = {}
        for rec, w in probes:
            self.by_len.setdefault(len(w), []).append((rec, w))
        for n, items in self.by_len.items():
            W = np.stack([w for _, w in items])
            top = np.argsort(-np.abs(W), axis=1, kind="stable")[:, :2]     # largest value is the search key
            key = W[np.arange(len(W)), top[:, 0]]
            o = np.argsort(key)
            self.by_len[n] = (np.array([r for r, _ in items])[o], W[o], top[o], key[o])

    def search(self, buf, dtype, hit):
        size = np.dtype(dtype).itemsize
        for off in range(min(size, max(0, len(buf) - size + 1))):       # a file can be shorter than one number
            a = np.frombuffer(buf, dtype, count=max(0, len(buf) - off) // size, offset=off)
            for n, (rec, W, top, key) in self.by_len.items():
                smallest = np.abs(key).min() * (1 - 2 * REL_TOL)
                with np.errstate(invalid="ignore"):
                    pos = np.flatnonzero((np.abs(a) >= smallest) & (np.abs(a) <= np.abs(key).max() * (1 + 2 * REL_TOL)))
                x = a[pos].astype(np.float64)
                tol = np.abs(x) * REL_TOL
                lo, hi = np.searchsorted(key, x - tol, "left"), np.searchsorted(key, x + tol, "right")
                reps = hi - lo                                             # expand to (position, probe) pairs
                j = np.repeat(lo - np.concatenate([[0], np.cumsum(reps)[:-1]]), reps) + np.arange(reps.sum()) \
                    if len(pos) else np.zeros(0, int)
                s = np.repeat(pos, reps) - top[j, 0]
                ok = (s >= 0) & (s + n <= len(a))
                j, s = j[ok], s[ok]
                second = W[j, top[j, 1]]
                with np.errstate(invalid="ignore", over="ignore"):
                    ok = np.abs(a[s + top[j, 1]].astype(np.float64) - second) <= 2 * REL_TOL * np.abs(second)
                    for jj, ss in zip(j[ok], s[ok]):
                        if np.allclose(a[ss:ss + n].astype(np.float64), W[jj], rtol=2 * REL_TOL,
                                       atol=REL_TOL * abs(key[jj]) * 0.1):
                            hit(rec[jj], off + int(ss) * size)


class _TextIndex:
    """All text probes, searchable in a buffer in one pass: a hash of 16 bytes finds candidates, then the whole probe is
    compared. Time does not depend on the number of probes."""

    def __init__(self, owner):                                     # {probe: records}
        self.owner, self.by_key = owner, {}
        for t in owner:
            self.by_key.setdefault(int(self._hash(np.frombuffer(t[:16], "<u8"))[0]), []).append(t)
        self.keys = np.sort(np.array(list(self.by_key), "<u8"))

    @staticmethod
    def _hash(a):
        with np.errstate(over="ignore"):
            return a[:-1] * np.uint64(0x9E3779B97F4A7C15) ^ a[1:]

    def search(self, buf, hit):
        for off in range(min(8, max(0, len(buf) - 15))):
            h = self._hash(np.frombuffer(buf, "<u8", count=(len(buf) - off) // 8, offset=off))
            i = np.minimum(np.searchsorted(self.keys, h), len(self.keys) - 1)
            for pos in np.flatnonzero(self.keys[i] == h):
                at = off + 8 * int(pos)
                for t in self.by_key[int(h[pos])]:
                    if buf.startswith(t, at):
                        for rec in self.owner[t]:
                            hit(rec, at)


def _files(path):
    p = Path(path)
    if not p.exists():
        raise AuditError(f"{p} does not exist")
    return [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())


def _scan(files, root, records):
    """-> {'vector': {record: [(file, offset)]}, 'text': {...}}, all records in one pass over the files."""
    vp = [(i, w) for i, r in enumerate(records) if r.get("vector") is not None for w in _vec_probes(r["vector"])]
    index = _VectorIndex(vp) if vp else None
    owner = {}
    for i, r in enumerate(records):
        for t in r.get("probes") or _text_probes(r.get("text") or ""):
            owner.setdefault(t, set()).add(i)
    words = _TextIndex(owner) if owner else None
    found = {"vector": {}, "text": {}}

    def add(kind, i, f, at):
        locs = found[kind].setdefault(int(i), [])
        if len(locs) < 5:
            locs.append((str(f.relative_to(root)) if f != root else f.name, at))
    keep = max([len(t) for t in owner] + [len(w) * 8 + 8 for _, w in vp], default=0)
    for f in files:
        with open(f, "rb") as fh:
            tail, base = b"", 0
            while block := fh.read(CHUNK):
                buf = tail + block
                if index:
                    for dt in ("<f4", "<f8"):
                        index.search(buf, dt, lambda i, at, base=base: add("vector", i, f, base + at))
                if words:
                    words.search(buf, lambda i, at, base=base: add("text", i, f, base + at))
                tail = buf[-keep:] if keep else b""
                base += len(buf) - len(tail)
    return found



def audit_store(store, forget, control, *, sources=(), visible_ids=None, store_holds="both",
                method="record_deletion", progress=lambda s: None):
    """`forget`: the deleted records, exported before the deletion: {"id", "vector" and/or "text"}.
    `control`: records that are still live, same fields. `visible_ids`: deleted ids that search still returns,
    if the operator checked; None means not checked. `store_holds`: "vectors" or "text" when the store keeps only one
    of them, so that the other is not searched for there."""
    t0 = time.perf_counter()
    F, K = read_jsonl(forget), read_jsonl(control)
    if {r["id"] for r in F} & {r["id"] for r in K}:
        raise AuditError("some records are in both the deleted and the control file")
    for r in F + K:
        if r.get("vector") is None and len((r.get("text") or "").encode()) < MIN_TEXT:
            raise AuditError(f"record {r['id']}: needs a vector or a text of at least {MIN_TEXT} bytes")
    # content that a live record legitimately shares is not residue of the deleted one
    live_text = b"\n".join(e for r in K if r.get("text") for e in _encodings(r["text"]))
    live_v = {tuple(np.round(r["vector"], 6)) for r in K if r.get("vector") is not None}
    n_shared = 0
    for r in F:
        if r.get("text"):
            unique = {t for t in _text_probes(r["text"]) if t not in live_text}
            if unique:
                r["probes"] = unique
            else:
                r["text"], n_shared = None, n_shared + 1
        if r.get("vector") is not None and tuple(np.round(r["vector"], 6)) in live_v:
            r["vector"], n_shared = None, n_shared + 1

    checks, reasons_leak, reasons_blind, findings = [], [], [], {}
    places = [("store", Path(store))] + [(f"source files {i}" if len(sources) > 1 else "source files", Path(s))
                                         for i, s in enumerate(sources, 1)]
    n_f = len(F)
    for label, root in places:
        files = _files(root)
        hits = _scan(files, root, F + K)
        progress(f"scanned {len(files)} file(s) in the {label}")
        for kind in ("vector", "text"):
            if kind == "vector" and label != "store" or \
                    label == "store" and store_holds != "both" and not store_holds.startswith(kind):
                continue
            nf = sum(bool(r.get(kind) is not None and (kind == "vector" or _text_probes(r[kind]))) for r in F)
            nk = sum(bool(r.get(kind) is not None and (kind == "vector" or _text_probes(r[kind]))) for r in K)
            if not nf:
                continue
            got = {i: loc for i, loc in hits[kind].items() if i < n_f}
            seen = sum(i >= n_f for i in hits[kind])
            powered = nk >= 1 and seen >= MIN_CONTROL_FOUND * nk
            name = f"{kind}s in the {label}"
            checks.append({"name": name, "n_deleted_tested": nf, "n_deleted_found": len(got), "n_control_tested": nk,
                           "n_control_found": seen, "files_scanned": len(files),
                           "detail": f"{len(got)} of {nf} deleted {kind}s found; {seen} of {nk} live control {kind}s found",
                           "finding": "leak" if got else "none_found" if powered else "no_power"})
            if got:
                reasons_leak.append(f"{len(got)} of {nf} deleted {kind}s are still physically present in the {label}")
                findings[name] = [{"id": F[i]["id"], "found_at": [{"file": a, "byte_offset": b} for a, b in loc]}
                                  for i, loc in sorted(got.items())]
            elif not powered:
                reasons_blind.append(
                    f"no deleted {kind}s were found in the {label}, but the scan also found only {seen} of {nk} live "
                    f"{kind}s, so it cannot read this format (compressed, quantised or encrypted?), the store "
                    "does not hold them (see --store-holds), or the control file is wrong")
    not_run = [{"name": "backups, replicas, snapshots and write-ahead logs elsewhere",
                "reason": "only the given files were read"},
               {"name": "reconstruction from the index graph or cluster structure", "reason": "not implemented"}]
    if visible_ids is None:
        not_run.insert(0, {"name": "search visibility", "reason": "not reported (see --visible-ids)"})
    else:
        still = sorted(set(map(str, visible_ids)) & {r["id"] for r in F})
        checks.append({"name": "search visibility (reported by the operator)", "n_deleted_found": len(still),
                       "detail": f"{len(still)} of {n_f} deleted ids still returned by the store's own API",
                       "finding": "leak" if still else "none_found"})
        if still:
            reasons_leak.append(f"{len(still)} deleted id(s) are still returned by the store")
    tested = [c for c in checks if "n_control_tested" in c]
    if reasons_leak:
        verdict, reasons = D.LEAK, reasons_leak
    elif reasons_blind or not any(c["name"].endswith("the store") for c in tested):
        verdict, reasons = D.UNSURE, reasons_blind or ["no deleted record had content that only it contained, so there "
                                                       "was nothing to look for in the store"]
    else:
        verdict = D.CLEAN
        reasons = [f"{c['name']}: none of {c['n_deleted_tested']} found, while the same scan found "
                   f"{c['n_control_found']} of {c['n_control_tested']} live ones" for c in tested]
    limits = [
        "the scan finds uncompressed 32- and 64-bit vectors and UTF-8 text; a leftover copy in another encoding would "
        "be missed even if live records are readable",
        "only the files given were read; free disk space, backups, replicas, caches and logs were not",
        "a store that is running may hold data in memory that is not yet in its files; stop or flush it first",
        "models trained on the deleted records are not covered by this check",
        "the exported copies used for this check are themselves copies of the deleted data and must be deleted too",
    ]
    if n_shared:
        limits.insert(0, f"{n_shared} deleted text(s) or vector(s) share content with a live record and were not "
                         "searched for")
    if store_holds != "both":
        limits.insert(0, f"the operator states that the store holds only {store_holds}; nothing else was searched for")
    if not sources:
        not_run.insert(0, {"name": "source files", "reason": "no --sources directory was given"})
    artifacts = {"store_sha256": C.sha256_path(store), "forget_ids_sha256": C.sha256_path(forget),
                 "control_sha256": C.sha256_path(control)}
    artifacts |= {f"sources_{i}_sha256": C.sha256_path(s) for i, s in enumerate(sources, 1)}
    body = {"audit_type": "vector_store", "artifacts": artifacts, "method": method, "assurance_tier": "data-level",
            "attacks": [], "checks": checks, "attacks_not_run": not_run, "utility": None, "verdict": verdict,
            "reasons": reasons, "known_limitations": limits,
            "parameters": {"n_deleted": n_f, "n_control": len(K)}, "software": C.software_versions("numpy")}
    return body, {"timing": {"total_seconds": time.perf_counter() - t0}, "findings": findings,
                  "inputs": {"store": str(store), "sources": [str(s) for s in sources], "forget": str(forget),
                             "control": str(control)}}
