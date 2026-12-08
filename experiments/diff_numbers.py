"""List every paper macro whose value changed between two analysis runs.

Usage: python experiments/diff_numbers.py OLD/numbers.json NEW/numbers.json [--all]
By default only macros actually used in the paper text are listed (generated tables are
diffed separately by comparing paper/generated/*.tex)."""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
old, new = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
tex = ""
for dp, _, fs in os.walk(os.path.join(ROOT, "paper")):
    if "generated" in dp:
        continue
    tex += "".join(open(os.path.join(dp, f)).read() for f in fs if f.endswith(".tex"))
used = set(re.findall(r"(\\R[A-Z][A-Za-z]+)", tex))
keys = sorted(set(old) | set(new))
if "--all" not in sys.argv:
    keys = [k for k in keys if k in used]
n = 0
for k in keys:
    a, b = old.get(k, "(absent)"), new.get(k, "(absent)")
    if a != b:
        n += 1
        print(f"{k}: {a} -> {b}")
print(f"# {n} of {len(keys)} {'macros' if '--all' in sys.argv else 'paper-used macros'} changed")
