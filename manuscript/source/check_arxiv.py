"""Check that the arXiv version holds the same words, numbers, citations and references as the journal version."""
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
SOURCE = HERE.parents[1] / "QRC_ARXIV/source"
sys.stdout.reconfigure(encoding="utf-8")


def tokens(tex):
    """Every word, number and citation key in reading order, without layout commands."""
    tex = re.sub(r"(?m)^%.*$", "", tex)
    tex = re.sub(r"\\begin\{tabular\}\{.*?\}\}(?=\n)|\\setlength\{[^}]*\}\{[^}]*\}|\\label\{[^}]*\}|\\(?:begin|end)\{(?:tabular|table|figure|enumerate|equation|abstract)\}(?:\[[^\]]*\])?", " ", tex)
    tex = re.sub(r"\\(?:small|footnotesize|centering|toprule|midrule|botrule|bottomrule|clearpage|FloatBarrier|newline|noindent|backmatter|footnotetext|tablenote|paragraph|bmhead|section|subsection|caption|textbf|textit)\b\*?", " ", tex)
    tex = re.sub(r"\\ref\{\w+:([^}]+)\}", r"\1", tex)
    return re.findall(r"\\cite[tp]\{[^}]*\}|\\?[A-Za-z]+|\d+(?:[.,]\d+)*|[-+=<>/^]+", tex)


def items(bbl):
    return {re.search(r"\]\{(\w+)\}", b)[1]: " ".join(b.split()) for b in re.split(r"(?=\\bibitem)", bbl.replace("\\end{thebibliography}", ""))[1:]}


def middle(tex, start, end):
    return tex[tex.index(start):tex.index(end, tex.index(start))]


arxiv = (SOURCE / "qrc_probe_controller.tex").read_text(encoding="ascii")
paper, supplement = [(HERE / f"latex/{n}.tex").read_text(encoding="ascii") for n in ("Manuscript", "Supplement")]
bad = 0
pairs = {
    "title": (re.search(r"\\title\[[^\]]*\]\{(.+)\}", paper)[1], re.search(r"\\title\{\\bfseries (.+)\}", arxiv)[1]),
    "abstract": (re.search(r"\\abstract\{(.+)\}\n", paper)[1], middle(arxiv, "\\begin{abstract}", "\\end{abstract}")),
    "keywords": (re.search(r"\\keywords\{(.+)\}\n", paper)[1], re.search(r"Keywords:\} (.+)\n", arxiv)[1]),
    "main text": (middle(paper, "\\section{Introduction}", "\\backmatter"), middle(arxiv, "\\section{Introduction}", "\\section*{Declarations}")),
    "declarations": (middle(paper, "\\bmhead{Supplementary information}", "\\bibliography").replace("\\section*{Declarations}", ""), middle(arxiv, "\\section*{Declarations}", "\\begin{thebibliography}").replace("\\section*{Declarations}", "")),
    "supplement": (middle(supplement, "\\section{", "\\bibliography"), arxiv[arxiv.index("\\section{Departures"):].replace("\\end{document}", "")),
}
for name, (a, b) in pairs.items():
    x, y = tokens(a), tokens(b)
    where = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
    same = x == y
    bad += not same
    print(f"{name}: {len(x)} words, numbers and citations in the journal version, {len(y)} in the arXiv version,", "same order and content" if same else f"DIFFERENT at {where}: {x[where - 4:where + 5]} | {y[where - 4:where + 5]}")
lists = {}
for n in ("Manuscript", "Supplement"):
    for key, text in items((HERE / f"latex/{n}.bbl").read_text(encoding="utf-8")).items():
        lists[key] = re.sub(r"arXiv preprint (?=\d{4}\.)", "arXiv:", text)
mine = items(middle(arxiv, "\\begin{thebibliography}", "\\end{thebibliography}"))
plain = lambda t: re.sub(r"\{\\natexlab\{\w\}\}", "", t).replace("\\linkbreak", "")
print("references:", len(mine), "| missing", sorted(set(lists) - set(mine)), "| extra", sorted(set(mine) - set(lists)), "| different", [k for k in mine if k in lists and plain(mine[k]) != plain(lists[k])])
letters = lambda d: {k: re.findall(r"natexlab\{(\w)\}", v) for k, v in d.items() if "natexlab" in v}
main_letters = letters({k: re.sub(r"arXiv preprint (?=\d{4}\.)", "arXiv:", v) for k, v in items((HERE / "latex/Manuscript.bbl").read_text(encoding="utf-8")).items()})
print("letters after the year:", letters(mine), "| same as the journal version:", all(letters(mine).get(k) == v for k, v in main_letters.items()))
cited = {k for m in re.findall(r"\\cite[tp]\{([^}]*)\}", arxiv) for k in m.split(",")}
print("cited but not listed", sorted(cited - set(mine)), "| listed but not cited", sorted(set(mine) - cited))
bad += set(lists) != set(mine) or any(plain(mine[k]) != plain(lists[k]) for k in mine) or cited != set(mine)
labels, refs = re.findall(r"\\label\{([^}]+)\}", arxiv), set(re.findall(r"\\ref\{([^}]+)\}", arxiv))
print("labels used twice", [k for k, n in Counter(labels).items() if n > 1], "| references without a label", sorted(refs - set(labels)))
print("tables and figures never mentioned:", sorted(l for l in labels if l[:3] in ("tab", "fig") and l not in refs))
sys.exit(1 if bad else 0)
