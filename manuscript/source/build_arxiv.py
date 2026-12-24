"""Build the arXiv version of the paper from the same text as the Word files and the journal LaTeX files.

Run:  python -B build_arxiv.py
Writes C:/Projects/QRC_ARXIV: source/ (what arXiv receives), qrc_arxiv_source.zip (the same files) and the PDF compiled from that ZIP alone.
One article-class document with the Supplement after the references. It needs no class, style, .bib or .bbl file of its own.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import build_tex as bt
from build import PAPER, fill_tables

HERE = Path(__file__).parent
TARGET = HERE.parents[1] / "QRC_ARXIV"
SOURCE, NAME = TARGET / "source", "qrc_probe_controller"
bt.ROOM = 469.0                                        # 6.5 inches of text on letter paper
bt.SIZES = [(10.0, r"\small", False), (9.0, r"\footnotesize", False), (10.0, r"\small", True)]

PREAMBLE = r"""%% Compile with pdflatex (three runs). The reference list is part of this file.
\documentclass[11pt,letterpaper]{article}

\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{textcomp}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{array}
\usepackage{booktabs}
\usepackage{placeins}
\usepackage{xcolor}
\usepackage[round,authoryear]{natbib}
\usepackage[hyphens]{url}
\usepackage{hyperref}

\setcitestyle{aysep={}}
\definecolor{link}{RGB}{0,60,130}
\hypersetup{colorlinks=true,allcolors=link,pdftitle={%(title)s},pdfauthor={%(name)s},pdfkeywords={%(keywords)s}}
\urlstyle{same}
\setlength{\bibsep}{3pt plus 1pt}
\setlength{\bibhang}{1.5em}
\renewcommand{\bibfont}{\small}
\setlength{\emergencystretch}{2em}
\raggedbottom
\widowpenalty=10000
\clubpenalty=10000

\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcommand{\linkbreak}{\hskip 0pt plus 4em\penalty100\hskip 0pt plus -4em}
\newcommand{\tablenote}[1]{\par\vspace{4pt}{\footnotesize\raggedright #1\par}}
\renewcommand{\figurename}{Fig.}
\makeatletter
\setlength{\@fptop}{0pt}
\setlength{\@fpbot}{0pt plus 1fil}
\def\UrlBigBreaks{\do@url@hyp}
\g@addto@macro\UrlOrds{\do\:}
\renewcommand{\@makecaption}[2]{\vskip\abovecaptionskip{\small\textbf{#1}\enspace #2\par}\vskip\belowcaptionskip}
\makeatother
\setlength{\abovecaptionskip}{6pt}
\setlength{\belowcaptionskip}{5pt}
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.7}
\renewcommand{\textfraction}{0.08}
\renewcommand{\floatpagefraction}{0.85}

"""


def adapt(tex):
    """Commands of the journal class in their standard form, and live links between the paper and its Supplement."""
    tex = tex.replace(r"\botrule", r"\bottomrule").replace(r"\footnotetext{", r"\tablenote{").replace("\\begin{enumerate}[1.]", "\\begin{enumerate}")
    tex = tex.replace("\n\n\\begin{equation}", "\n\\begin{equation}").replace("\\end{equation}\n\n\\noindent\n", "\\end{equation}\n")      # an equation belongs to its paragraph
    tex = re.sub(r"\\paragraph\{([^{}]+)\}", r"\\paragraph{\1.}", tex)
    tex = re.sub(r"\bTables~(S\d+) (to|and) (S\d+)\b", r"Tables~\\ref{tab:\1} \2~\\ref{tab:\3}", tex)
    tex = re.sub(r"\bTable~(S\d+)\b", r"Table~\\ref{tab:\1}", tex)
    tex = re.sub(r"\bSection~(S\d+)\b", r"Section~\\ref{sec:\1}", tex)
    return re.sub(r"\bSection (\d\.\d) of the main text", r"Section~\\ref{sec:\1} of the main text", tex)


def document():
    front = (HERE / PAPER[0]).read_text(encoding="utf-8")
    title = re.search(r'Paper Title"\}\n(.+?)\n:::', front, re.S)[1]
    abstract = front.split("Abstract\n:::")[1].split("**Keywords**")[0].strip()
    keywords = front.split("**Keywords**")[1].strip().replace(" · ", ", ")
    name = re.search(r'Author Name"\}\n(.+?)\n:::', front)[1]
    place, mail, orcid = re.findall(r'Author Details"\}\n(.+?)\n:::', front)
    mail, orcid = mail.removeprefix("Corresponding author: "), orcid.removeprefix("ORCID: ")
    main = "\n\n".join((HERE / f).read_text(encoding="utf-8").strip() for f in PAPER[1:-1])
    back = (HERE / PAPER[-1]).read_text(encoding="utf-8")
    assert "Author Note" not in main + back, "the paper still has passages for the author to complete"
    out = PREAMBLE % {"title": title, "name": name, "keywords": keywords}
    out += "\n".join([rf"\title{{\bfseries {bt.inline(title, True)}}}", rf"\author{{{name}\\[4pt]", rf"\normalsize {place}\\", rf"\normalsize \href{{mailto:{mail}}}{{{mail}}}\\",
                      rf"\normalsize ORCID: \href{{https://orcid.org/{orcid}}}{{{orcid}}}}}", r"\date{}", "", r"\begin{document}", r"\maketitle", "",
                      r"\begin{abstract}", r"\noindent", bt.inline(abstract, True), r"\end{abstract}", "", rf"\noindent\textbf{{Keywords:}} {bt.inline(keywords, True)}", "", ""])
    out += bt.body(main, True) + "\n\n\\FloatBarrier\n\\section*{Declarations}\n\n"
    for b in re.split(r"\n\s*\n", back.strip())[1:]:
        head, text = re.fullmatch(r"\*\*(.+?)\.\*\* (.+)", b, re.S).groups()
        out += f"\\paragraph{{{bt.inline(head, True)}}}\n{bt.inline(text.replace(chr(10), ' '), True)}\n\n"
    text = (HERE / "7_supplement.md").read_text(encoding="utf-8")
    head, intro = re.match(r"# (Supplementary information)\n\n(.+?)\n\n(?=# S1)", text, re.S).groups()
    rest = fill_tables(text[re.search(r"(?m)^# S1 ", text).start():])
    extra = "\n".join([r"\clearpage", r"\setcounter{section}{0}", r"\setcounter{table}{0}", r"\renewcommand{\thesection}{S\arabic{section}}", r"\renewcommand{\thetable}{S\arabic{table}}",
                       r"\renewcommand{\theHsection}{S\arabic{section}}", r"\renewcommand{\theHtable}{S\arabic{table}}", r"\phantomsection\addcontentsline{toc}{section}{Supplementary information}",
                       rf"\begin{{center}}{{\LARGE\bfseries {head}}}\end{{center}}", "", bt.inline(intro, False), "", ""])
    return adapt(out), adapt(extra + bt.body(rest, False)) + "\n\n\\end{document}\n"


def run(folder, *command):
    env = {**os.environ, "PATH": str(bt.TEX) + os.pathsep + os.environ["PATH"]}
    return subprocess.run([str(bt.TEX / command[0]), *command[1:]], cwd=folder, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")


def references(main, supplement, folder):
    """The reference list as BibTeX sorts and formats it, with the arXiv numbers in the form that arXiv recognizes."""
    bib = folder / "references.bib"
    text, n = re.subn(r"arXiv preprint (?=\d{4}\.\d{5})", "arXiv:", bib.read_text(encoding="utf-8"))
    assert n == text.count("{arXiv:") and n > 0
    bib.write_text(text, encoding="utf-8", newline="\n")
    shutil.copy2(HERE / "latex/sn-basic.bst", folder)
    (folder / "list.tex").write_text(main + "\\bibliographystyle{sn-basic}\n\\bibliography{references}\n\n" + supplement, encoding="ascii", newline="\n")
    run(folder, "pdflatex", "-interaction=nonstopmode", "list")
    done = run(folder, "bibtex", "list")
    assert done.returncode == 0 and "warning" not in done.stdout.lower(), done.stdout
    items = (folder / "list.bbl").read_text(encoding="utf-8").replace(" \\bibcommenthead\n", "")
    items = items.replace(r"\urlprefix\url{", r"\urlprefix\linkbreak\url{")
    assert items.isascii() and "bibcommenthead" not in items
    return items.strip() + "\n\n"


def guide(text, pages):
    """The fields of the arXiv form in plain characters, with the steps of the upload."""
    front = (HERE / PAPER[0]).read_text(encoding="utf-8")
    abstract = " ".join(front.split("Abstract\n:::")[1].split("**Keywords**")[0].split()).replace("±", r"$\pm$").replace("–", "-")
    title = re.search(r'Paper Title"\}\n(.+?)\n:::', front, re.S)[1]
    assert abstract.isascii() and title.isascii() and len(abstract) <= 1920
    values = {"title": title, "name": re.search(r'Author Name"\}\n(.+?)\n:::', front)[1], "place": re.search(r'Author Details"\}\n(.+?)\n:::', front)[1], "abstract": abstract, "length": f"{len(abstract):,}",
              "pages": pages, "figures": text.count(r"\begin{figure}"), "tables": text.count(r"\begin{table}")}
    (TARGET / "HOW_TO_UPLOAD.md").write_text((HERE / "arxiv_guide.md").read_text(encoding="utf-8") % values, encoding="utf-8", newline="\n")


def main():
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        bt.OUT = folder
        bt.bibliography()
        paper, supplement = document()
        text = paper + references(paper, supplement, folder) + supplement
        shutil.rmtree(SOURCE, ignore_errors=True)
        SOURCE.mkdir(parents=True)
        (SOURCE / f"{NAME}.tex").write_text(text, encoding="ascii", newline="\n")
        for f in sorted(folder.glob("Fig*.pdf")):
            shutil.copy2(f, SOURCE)
    package = TARGET / "qrc_arxiv_source.zip"
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(SOURCE.iterdir()):
            z.write(f, f.name)
    with tempfile.TemporaryDirectory() as temporary:       # compile what arXiv will receive, and nothing else
        folder = Path(temporary)
        zipfile.ZipFile(package).extractall(folder)
        for _ in range(3):
            run(folder, "pdflatex", "-interaction=nonstopmode", NAME)
        log = (folder / f"{NAME}.log").read_text(encoding="utf-8", errors="replace")
        shutil.copy2(folder / f"{NAME}.pdf", TARGET / f"{NAME}.pdf")
        (HERE / "latex/build").mkdir(exist_ok=True)
        shutil.copy2(folder / f"{NAME}.log", HERE / "latex/build")
    errors, warnings = re.findall(r"(?m)^! .+", log), re.findall(r"(?m)^(?:LaTeX|Package \w+|pdfTeX) [Ww]arning.*(?:\n(?!\n).*)?", log)
    over = [float(x) for x in re.findall(r"Overfull \\[hv]box \(([\d.]+)pt", log)]
    files = [f for f in re.findall(r"\(([^()\s]+\.(?:cls|sty))", log.replace("\n", ""))]
    pages = re.search(r"Output written on .*?\((\d+) pages?", log.replace("\n", " "))
    print(f"{NAME}.pdf: {pages[1] if pages else 'no'} pages, {len(errors)} errors, {len(warnings)} warnings, {len(over)} boxes too large (most {max(over, default=0):.1f} pt)")
    for x in (*errors[:8], *warnings[:12]):
        print("  ", x)
    print("figures", text.count(r"\begin{figure}"), "| tables", text.count(r"\begin{table}"), "| references", text.count(r"\bibitem"), "| links to the Supplement", len(re.findall(r"\\ref\{\w+:S\d+\}", paper)))
    print("packages:", ", ".join(sorted({Path(f).name for f in files})))
    print("ZIP:", package.stat().st_size, "bytes:", ", ".join(zipfile.ZipFile(package).namelist()))
    guide(text, pages[1])
    return bool(pages) and not errors and not warnings and not over


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
