"""Build review-packet.pdf from the markdown files (needs pandoc and tectonic; e.g. pip install pypandoc_binary).
Usage: python3 review-packet/build_pdf.py [path-to-pandoc]"""
import re, subprocess, os, sys, tempfile, shutil
P=os.path.dirname(os.path.abspath(__file__))
W=tempfile.mkdtemp()
os.chdir(W)
parts=[]
for f in ["README","statement","proof","assumptions","code-pointers","known-gaps","questions-for-reviewer"]:
    t=open(f"{P}/{f}.md").read()
    parts.append(t)
md="\n\n\\newpage\n\n".join(parts)
for a,b in [("ℓ","l"),("∎","(QED)"),("𝒳","X"),("𝒴","Y")]:
    md=md.replace(a,b)
out=[]
for line in md.split("\n"):
    if line.startswith("|") and not re.match(r"^\|[-| ]+\|$", line):
        line=line.replace("`","")
        line=re.sub(r"_", r"\\_\\allowbreak{}", line)
        line=line.replace("::", "::\\allowbreak{}").replace(".py", ".py\\allowbreak{}").replace("/", "/\\allowbreak{}")
    out.append(line)
open("packet.md","w").write("\n".join(out))
hdr=r"""\usepackage{etoolbox}
\AtBeginEnvironment{longtable}{\footnotesize}
\usepackage{fvextra}
\DefineVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,commandchars=\\\{\}}
"""
open("hdr.tex","w").write(hdr)
pandoc=sys.argv[1] if len(sys.argv)>1 else 'pandoc'
subprocess.check_call([pandoc,"packet.md","-s","-o","packet.tex","-H","hdr.tex","-V","geometry:margin=1.8cm",
  "-V","mainfont=DejaVu Serif","-V","monofont=DejaVu Sans Mono","-V","fontsize=10pt",
  "-V","title=RecallML: external review packet for Proposition 1","-V","date=9 Dec 2026, updated 16 Dec 2026 (IST)"])
tect = shutil.which("tectonic") or os.path.join(P, "..", "tools", "tectonic")
subprocess.check_call([tect, "-X", "compile", "packet.tex"], stdout=subprocess.DEVNULL)
shutil.copy("packet.pdf", os.path.join(P, "review-packet.pdf"))
print("wrote", os.path.join(P, "review-packet.pdf"))
