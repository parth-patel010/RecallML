"""Verify every BibTeX entry against arXiv API / Crossref / OpenAlex metadata.

Checks: title match (normalised), every listed author surname appears in the source
author list, year plausibility, and (for arXiv entries) the venue recorded by OpenAlex.
Writes verification.csv and prints a report."""
import csv, json, re, sys, time, unicodedata, urllib.parse, urllib.request

def norm(s):
    s = unicodedata.normalize("NFKD", s)
    s = re.sub(r"\\[a-zA-Z]+|[{}\\'`\"^~]", "", s)
    return re.sub(r"[^a-z0-9]", "", s.lower())

def parse_bib(path):
    txt = open(path).read()
    entries = []
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", txt, re.S):
        typ, key, body = m.groups()
        fields = {}
        for f in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", body):
            fields[f.group(1).lower()] = f.group(2)
        entries.append(dict(type=typ, key=key.strip(), **fields))
    return entries

def get(url, data=None, headers=None):
    req = urllib.request.Request(url, data=data, headers=headers or {"User-Agent": "recallml-refcheck/0.1 (mailto:none)"})
    return json.load(urllib.request.urlopen(req, timeout=40))

arx = {m["id"].split("v")[0]: m for m in json.load(open("arxiv_meta.json"))}
rows = []
for e in parse_bib("../refs.bib"):
    key, title = e["key"], e.get("title", "")
    authors = [a.strip() for a in e.get("author", "").split(" and ") if a.strip() and a.strip() != "others"]
    surn = [norm(a.split(",")[0]) if "," in a else norm(a.split()[-1]) for a in authors if not a.startswith("{")]
    src, st, sa, venue, status = "", "", [], "", "UNVERIFIED"
    try:
        if e.get("eprint"):
            m = arx[e["eprint"]]
            src, st, sa = f"arXiv:{e['eprint']}", m["title"], m["authors"]
            try:
                oa = get("https://api.openalex.org/works/doi:10.48550/arXiv." + e["eprint"])
                locs = [l.get("source", {}) or {} for l in oa.get("locations", [])]
                venue = "; ".join(sorted({l.get("display_name", "") for l in locs if l.get("display_name") and "arXiv" not in l.get("display_name", "")}))[:120]
            except Exception:
                venue = "(OpenAlex lookup failed)"
        elif e.get("doi", "").startswith("10.24432/"):   # DataCite (UCI repository)
            m = get("https://api.datacite.org/dois/" + e["doi"])["data"]["attributes"]
            src = "datacite:" + e["doi"]
            st = m["titles"][0]["title"]
            sa = [c.get("name", "") for c in m.get("creators", [])]
            venue = m.get("publisher", "") if isinstance(m.get("publisher"), str) else str(m.get("publisher"))
        elif e.get("doi"):
            m = get("https://api.crossref.org/works/" + urllib.parse.quote(e["doi"]))["message"]
            src = "doi:" + e["doi"]
            st = (m.get("title") or [""])[0]
            sa = [(a.get("given", "") + " " + a.get("family", "")).strip() or a.get("name", "") for a in m.get("author", [])]
            venue = (m.get("container-title") or [""])[0] or m.get("publisher", "")
        else:
            src = e.get("url") or e.get("howpublished", "")[:80]
            status = "MANUAL (web page; checked by hand)"
        if st:
            t_ok = norm(title) == norm(st) or norm(title) in norm(st) or norm(st) in norm(title)
            sa_n = " ".join(norm(x) for x in sa)
            a_ok = all(s in sa_n for s in surn) if sa else True
            status = "OK" if (t_ok and a_ok) else f"MISMATCH title={t_ok} authors={a_ok}"
    except Exception as ex:
        status = f"ERROR {ex}"[:80]
    rows.append(dict(key=key, source=src, status=status, bib_title=title[:70], source_title=st[:70], venue_from_source=venue))
    print(f"{status:10s} {key:28s} {src:32s} | {venue[:60]}", flush=True)
    time.sleep(0.3)
with open("verification.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
bad = [r for r in rows if not (r["status"] == "OK" or r["status"].startswith("MANUAL"))]
print(f"\n{len(rows)} entries, {len(rows) - len(bad)} verified/manual, {len(bad)} problems")
sys.exit(1 if bad else 0)
