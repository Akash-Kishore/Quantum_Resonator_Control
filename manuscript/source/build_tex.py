"""Build the LaTeX version of the paper and its PDF from the same text as the Word files.

Run:  python -B build_tex.py            writes latex/*.tex and latex/references.bib, then compiles both PDFs with pdflatex
      python -B build_tex.py --no-pdf   writes the source files only
The class and reference style are Springer Nature's article template (version 3.1, December 2024) with the option sn-basic.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

from build import FIGURES, HERE, PAPER, fill_tables

OUT = HERE / "latex"
TEX = HERE.parents[1] / "tools/TinyTeX/bin/windows"
sys.stdout.reconfigure(encoding="utf-8")

PREAMBLE = r"""%% %(what)s
%% Written by build_tex.py from the same text as the Word file. Compile with: pdflatex, bibtex, pdflatex, pdflatex
\documentclass[pdflatex,sn-basic]{sn-jnl}

\usepackage{graphicx}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{textcomp}
\usepackage{xcolor}
\usepackage{array}
\usepackage{booktabs}
\usepackage{placeins}

\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
%(todo)s%(extra)s
\raggedbottom

\begin{document}
"""

BLACKBOARD, BOLD = r"\mathbb{1}", r"\mathbf{1}"      # the blackboard digit is missing from the LaTeX fonts of the class
LETTERS = {"ø": r"{\o}", "Ø": r"{\O}", "ß": r"{\ss}", "ı": r"{\i}"}
ROOM, SIZES = 372.0, [(8.5, "", False), (7.97, r"\footnotesize", False), (8.5, "", True)]      # text width in points; width of an em, size command and split intervals, in the order tried
MARKS = {"\u0300": "`", "\u0301": "'", "\u0302": "^", "\u0303": "~", "\u0308": '"', "\u0307": ".", "\u030c": "v", "\u0327": "c"}
SIGNS = {"–": "--", "’": "'", "‘": "`", "“": "``", "”": "''", "×": r"$\times$", "π": r"$\pi$", "µ": r"\textmu{}", "·": r"$\cdot$", "\u00a0": "~"}


def plain(text):
    """Special characters of running text. Mathematics is already set aside."""
    text = text.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_")
    text = re.sub(r"10\^−(\d+)\^", r"$10^{-\1}$", text)
    text = re.sub(r"\^(\w)\^", r"\\textsuperscript{\1}", text)
    text = re.sub(r'"([^"]*)"', r"``\1''", text)
    text = re.sub(r"×\s+(?=\$10)", lambda m: r"$\times$ ", text)
    text = re.sub(r"−(?=\d)", "$-$", text)
    text = re.sub(r"±(?=\d)", r"$\\pm$", text)
    text = text.replace(" − ", " $-$ ")
    for a, b in SIGNS.items():
        text = text.replace(a, b)
    return re.sub(r"(?<=\d) (?=(?:kHz|Hz|\\textmu|ms|mm|bits?|units)\b|\\textmu)", "~", accents(text))


def accents(text):
    out = ""
    for ch in text:
        if ord(ch) < 128:
            out += ch
        elif ch in "’–":
            out += SIGNS[ch]
        elif ch in LETTERS:
            out += LETTERS[ch]
        else:
            parts = unicodedata.normalize("NFD", ch)
            assert len(parts) == 2 and parts[1] in MARKS, (ch, hex(ord(ch)), text[:80])
            mark, base = MARKS[parts[1]], {"i": r"\i"}.get(parts[0], parts[0])
            out += "{\\" + mark + ("{" + base + "}" if mark.isalpha() or base.startswith("\\") else base) + "}"
    return out


def inline(text, main):
    """One paragraph, caption or cell of Markdown as LaTeX, with live cross-references and citations."""
    kept = []

    def keep(tex):
        kept.append(tex)
        return f"\x00{len(kept) - 1}\x01"
    text = re.sub(r"\$[^$]+\$", lambda m: keep(m[0]), text)
    text = re.sub(r"<(https?://[^>\s]+)>", lambda m: keep(rf"\url{{{m[1]}}}"), text)
    text = re.sub(r"\[((?:@[a-z]+\d{4}[a-z]?(?:; )?)+)\]", lambda m: keep(r"\citep{" + m[1].replace("@", "").replace("; ", ",") + "}"), text)
    text = re.sub(r"(?<![\w.])@([a-z]+\d{4}[a-z]?)", lambda m: keep(rf"\citet{{{m[1]}}}"), text)
    text = re.sub(r"\]\{custom-style=[^}]*\}", "]", text)
    refer = lambda word, kind, number, panel="": keep(rf"{word}~\ref{{{kind}:{number}}}{panel}")
    if main:
        text = re.sub(r"\bFig\. (\d)([a-g]?)\b", lambda m: refer("Fig.", "fig", m[1], m[2]), text)
        text = re.sub(r"\bEq\. (\d)\b", lambda m: refer("Eq.", "eq", m[1]), text)
        text = re.sub(r"\bTable (\d)\b", lambda m: refer("Table", "tab", m[1]), text)
        text = re.sub(r"\bSection (\d(?:\.\d)?)\b", lambda m: refer("Section", "sec", m[1]), text)
        text = re.sub(r"\b(Tables?|Section) (S\d+)\b", r"\1~\2", text)
    else:
        text = re.sub(r"\bTable (S\d+)\b", lambda m: refer("Table", "tab", m[1]), text)
        text = re.sub(r"\bTables (S\d+) (to|and) (S\d+)\b", lambda m: keep(rf"Tables~\ref{{tab:{m[1]}}} {m[2]}~\ref{{tab:{m[3]}}}"), text)
        text = re.sub(r"\bSection (S\d+)\b", lambda m: refer("Section", "sec", m[1]), text)
    text = plain(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\\textit{\1}", text)
    while "\x00" in text:
        text = re.sub(r"\x00(\d+)\x01", lambda m: kept[int(m[1])], text)
    text = re.sub(r"(?<=\w)\$, \$", "$, $", text)
    assert text.isascii(), [c for c in text if ord(c) > 127]
    return text


EM = {**dict.fromkeys("abdeghnopuy", 0.53), **dict.fromkeys("ckqvxz", 0.5), **dict.fromkeys("ijlf", 0.3), **dict.fromkeys("rst", 0.4), "m": 0.83, "w": 0.72, "%": 0.83, " ": 0.34, "–": 0.5,
      **dict.fromkeys(".,;:[]'", 0.28), **dict.fromkeys("()", 0.39), **dict.fromkeys("0123456789/", 0.5), **dict.fromkeys("−+±×", 0.78), "I": 0.36}


def wide(text, em, bold=False):
    """Approximate printed width of a cell in points, from the character widths of Computer Modern."""
    text = re.sub(r"\^\w\^", "", re.sub(r"[$*\\]", "", text))
    return sum(EM.get(c, 0.73) for c in text) * em * (1.17 if bold else 1)


def columns(rows, em, gap, split):
    """Column widths in points that fill the text width, or None if the content does not fit."""
    parts = lambda cell: re.split(r" (?=\[)", cell) if split else [cell]
    body = [max(wide(x, em) for r in rows[1:] for x in parts(r[j])) + 1.5 for j in range(len(rows[0]))]
    words = [max(wide(w, em, True) for w in h.split() or [""]) + 1.5 for h in rows[0]]
    least = [max(w, max(wide(x, em) for r in rows[1:] for x in (parts(r[j]) if "[" in r[j] else re.split(r"[ ]", r[j]))) + 1.5) for j, w in enumerate(words)]
    want = [max(b, w) for b, w in zip(body, words)]
    room = ROOM - gap * (len(want) - 1)
    if sum(least) > room:
        return None
    if sum(want) <= room:        # everything fits on one line: spare room goes to the headers first, then to all columns
        spare, hope = room - sum(want), [max(0, wide(h, em, True) + 1.5 - w) for h, w in zip(rows[0], want)]
        share = min(1, spare / sum(hope)) if sum(hope) else 0
        want = [w + h * share for w, h in zip(want, hope)]
        return [w + (room - sum(want)) / len(want) for w in want]
    slack = [w - l for w, l in zip(want, least)]
    return [l + x * (room - sum(least)) / sum(slack) for l, x in zip(least, slack)]


def table(caption, rows, note, main):
    number, title = re.match(r"\*\*Table (S?\d+)\*\* (.+)", caption, re.S).groups()
    gap, tries = 8.0, SIZES
    if len(rows) > 30:
        tries = tries[1:]
    wrapped = lambda w, em: sum(any(wide(c, em) + 1 > x for c, x in zip(r, w)) for r in rows[1:])
    fits = [(columns(rows, em, gap, split), size, split, em) for em, size, split in tries]
    fits = [f for f in fits if f[0]]
    widths, size, split, em = min(fits, key=lambda f: (f[2], wrapped(f[0], f[3]) > 0 and f[1] == SIZES[0][1] and any(wrapped(g[0], g[3]) == 0 for g in fits if not g[2])))
    cell = lambda text: re.sub(r"(?<=\d) (?=\[)", lambda m: r"\newline " if split else "~", inline(text, main)).replace(", $-$", ",~$-$") if "[" in text else inline(text, main)
    cell2 = lambda text: re.sub(r"(\[[^\]]*\d,) ", r"\1~", cell(text))
    lines = [r"\begin{table}[!htbp]", rf"\caption{{{inline(' '.join(title.split()), main)}}}\label{{tab:{number}}}", rf"\setlength{{\tabcolsep}}{{{gap / 2:.0f}pt}}{size}",
             r"\begin{tabular}{@{}" + "".join(f"L{{{w:.1f}pt}}" for w in widths) + "@{}}", r"\toprule", " & ".join(rf"\textbf{{{inline(c, main)}}}" for c in rows[0]) + r" \\", r"\midrule"]
    lines += [" & ".join(cell2(c) for c in row) + r" \\" for row in rows[1:]]
    lines += [r"\botrule", r"\end{tabular}"]
    if note:
        lines.append(rf"\footnotetext{{{inline(' '.join(note.split()), main)}}}")
    return "\n".join([*lines, r"\end{table}"])


def figure(number):
    captions = (FIGURES / "CAPTIONS.md").read_text(encoding="utf-8")
    name, caption = re.search(rf"## Figure {number}\n\nFile: `(\S+)\.pdf`\n\n\*\*Fig\. {number}\*\* (.+?)\n\n", captions, re.S).groups()
    shutil.copy2(FIGURES / f"{name}.pdf", OUT / f"Fig{number}.pdf")
    return "\n".join([r"\begin{figure}[!htbp]", r"\centering", rf"\includegraphics[width=\textwidth]{{Fig{number}.pdf}}", rf"\caption{{{inline(caption, True)}}}\label{{fig:{number}}}", r"\end{figure}"])


def body(text, main):
    """Blocks of the Markdown source, in order."""
    blocks, out, i = [b.strip("\n") for b in re.split(r"\n\s*\n", text.strip())], [], 0
    styled = lambda b, name: re.fullmatch(rf'::: \{{custom-style="{name}"\}}\n(.+)\n:::', b, re.S)
    while i < len(blocks):
        b = blocks[i]
        if m := re.fullmatch(r"# (S?\d+) (.+)", b):
            alone = i + 1 < len(blocks) and blocks[i + 1].startswith('::: {custom-style="Table Caption"}')      # a section that opens with a full-page table starts on a new page
            out.append(("" if main or m[1] == "S1" else "\\clearpage\n" if alone else "\\FloatBarrier\n") + rf"\section{{{inline(m[2], main)}}}\label{{sec:{m[1]}}}")
        elif m := re.fullmatch(r"## (\d\.\d) (.+)", b):
            out.append(rf"\subsection{{{inline(m[2], main)}}}\label{{sec:{m[1]}}}")
        elif m := re.fullmatch(r"\$\$(.+)\$\$ \{#(\d)\}", b, re.S):
            out.append(f"\\begin{{equation}}\n{m[1].replace(BLACKBOARD, BOLD)}\\label{{eq:{m[2]}}}\n\\end{{equation}}")
        elif m := re.fullmatch(r"\{\{figure (\d)\}\}", b):
            out.append(figure(m[1]))
        elif m := styled(b, "Table Caption"):
            rows = [[c.strip() for c in line.strip().strip("|").split("|")] if not line.startswith("| |") else ["", *(c.strip() for c in line.strip()[3:].strip("|").split("|"))] for line in blocks[i + 1].splitlines()]
            assert all(len(r) == len(rows[0]) for r in rows), (m[1], [len(r) for r in rows])
            note = styled(blocks[i + 2], "Table Note") if i + 2 < len(blocks) else None
            out.append(table(m[1], [rows[0], *rows[2:]], note[1] if note else None, main))
            i += 2 if note else 1
        elif m := styled(b, "Author Note"):
            out.append(rf"\authortodo{{{inline(m[1].replace(chr(10), ' '), main)}}}")
        elif re.match(r"1\. ", b):
            items = [inline(re.sub(r"^\d\. ", "", x).replace("\n", " "), main) for x in re.split(r"\n(?=\d\. )", b)]
            out.append("\\begin{enumerate}[1.]\n" + "\n".join(rf"\item {x}" for x in items) + "\n\\end{enumerate}")
        elif m := re.match(r"\*\*([^*]+)\.\*\* ", b):
            out.append(rf"\paragraph{{{inline(m[1], main)}}}" + "\n" + inline(b[m.end():].replace("\n", " "), main))
        else:
            assert not b.startswith((":::", "|", "#", "{{", "- ", "$$")), b[:120]
            follows = i and (blocks[i - 1].startswith("$$"))
            out.append(("\\noindent\n" if follows else "") + inline(b.replace("\n", " "), main))
        i += 1
    return "\n\n".join(out)


def bibliography():
    entries = []
    for r in json.loads((HERE / "references.json").read_text(encoding="utf-8")):
        kind = {"article-journal": "article", "paper-conference": "inproceedings", "article": "misc"}[r["type"]]
        title = re.sub(r"10⁻¹⁸", "$10^{-18}$", r["title"])
        fields = {"author": " and ".join(f"{accents(a['family'])}, {accents(a['given'])}" if "family" in a else "{" + accents(a["literal"]) + "}" for a in r["author"]), "title": "{" + re.sub(r"×", r"$\\times$", title) + "}",
                  "year": str(r["issued"]["date-parts"][0][0])}
        where = r["container-title"]
        if kind == "misc":
            fields["howpublished"] = where + " " + r["DOI"].split("arXiv.")[1]
        else:
            fields["journal" if kind == "article" else "booktitle"] = where
        for a, b in (("volume", "volume"), ("issue", "number"), ("page", "pages"), ("DOI", "doi")):
            if a in r:
                fields[b] = r[a].replace("-", "--") if a == "page" else r[a]
        if "URL" in r and "DOI" not in r:
            fields["url"] = r["URL"]
        clean = {k: (v if k in ("doi", "url") else accents(v.replace("–", "--").replace("’", "'").replace("&", r"\&"))) for k, v in fields.items()}
        entries.append(f"@{kind}{{{r['id']},\n" + ",\n".join(f"  {k} = {{{v}}}" for k, v in clean.items()) + "\n}")
    text = "\n\n".join(entries) + "\n"
    assert text.isascii(), sorted({c for c in text if ord(c) > 127})
    (OUT / "references.bib").write_text(text, encoding="utf-8", newline="\n")


TODO = r"""%% Passages that the author still has to complete. Remove the command and its uses before submission.
\newcommand{\authortodo}[1]{\par\noindent\colorbox{yellow}{\parbox{\dimexpr\linewidth-2\fboxsep}{#1}}\par\medskip}
"""


def author_block(front):
    """The author, affiliation, e-mail address and ORCID from the title page, in the commands of the class."""
    name = re.search(r'Author Name"\}\n(.+?)\n:::', front)[1]
    place, mail, orcid = re.findall(r'Author Details"\}\n(.+?)\n:::', front)
    first, last = name.rsplit(" ", 1)
    college, city, country = place.rsplit(", ", 2)
    mail, orcid = mail.removeprefix("Corresponding author: "), orcid.removeprefix("ORCID: ")
    return [rf"\author*[1]{{\fnm{{{first}}} \sur{{{last}}}}}\email{{{mail}}}", "",
            rf"\affil*[1]{{\orgname{{{college}}}, \orgaddress{{\city{{{city}}}, \country{{{country}}}}}}}", "",
            rf"\affil[]{{ORCID: \href{{https://orcid.org/{orcid}}}{{{orcid}}}}}", ""]


def manuscript():
    front = (HERE / PAPER[0]).read_text(encoding="utf-8")
    title = re.search(r'Paper Title"\}\n(.+?)\n:::', front, re.S)[1]
    abstract = front.split("Abstract\n:::")[1].split("**Keywords**")[0].strip()
    keywords = front.split("**Keywords**")[1].strip().replace(" · ", ", ")
    text = PREAMBLE % {"what": "Manuscript", "extra": "", "todo": TODO if any("Author Note" in (HERE / f).read_text(encoding="utf-8") for f in PAPER) else ""}
    text += "\n".join([rf"\title[Probe and controller effects in simulated qubit frequency tracking]{{{inline(title, True)}}}", "",
                       *author_block(front),
                       rf"\abstract{{{inline(abstract, True)}}}", "", rf"\keywords{{{inline(keywords, True)}}}", "", r"\maketitle", "", ""])
    text += body("\n\n".join((HERE / f).read_text(encoding="utf-8").strip() for f in PAPER[1:-1]), True) + "\n\n\\backmatter\n\n"
    back = (HERE / PAPER[-1]).read_text(encoding="utf-8")
    supplementary, rest = re.search(r"\*\*Supplementary information\.\*\* (.+?)\n\n(.+)", back, re.S).groups()
    text += "\\bmhead{Supplementary information}\n" + inline(supplementary, True) + "\n\n\\section*{Declarations}\n\n"
    for b in re.split(r"\n\s*\n", rest.strip()):
        m = re.fullmatch(r'(?:::: \{custom-style="Author Note"\}\n)?\*\*(.+?)\.\*\* (.+?)(?:\n:::)?', b, re.S)
        content = inline(m[2].replace("\n", " "), True)
        text += f"\\paragraph{{{inline(m[1], True)}}}\n" + (rf"\authortodo{{{content}}}" if b.startswith(":::") else content) + "\n\n"
    (OUT / "Manuscript.tex").write_text(text + "\\bibliography{references}\n\n\\end{document}\n", encoding="ascii", newline="\n")


def supplement():
    text = (HERE / "7_supplement.md").read_text(encoding="utf-8")
    head, intro = re.match(r"# (Supplementary information)\n\n(.+?)\n\n(?=# S1)", text, re.S).groups()
    rest = fill_tables(text[re.search(r"(?m)^# S1 ", text).start():])
    front = (HERE / PAPER[0]).read_text(encoding="utf-8")
    title = re.search(r'Paper Title"\}\n(.+?)\n:::', front, re.S)[1]
    extra = "\\renewcommand{\\thesection}{S\\arabic{section}}\n\\renewcommand{\\thetable}{S\\arabic{table}}\n"
    out = PREAMBLE % {"what": "Supplementary information", "extra": extra, "todo": ""}
    out += "\n".join([rf"\title[{head}]{{{head}}}", "", rf"\subtitle{{{inline(title, False)}}}", "", *author_block(front),
                      r"\maketitle", "", inline(intro, False), "", ""])
    (OUT / "Supplement.tex").write_text(out + body(rest, False) + "\n\n\\FloatBarrier\n\\bibliography{references}\n\n\\end{document}\n", encoding="ascii", newline="\n")


def compile_pdf(name):
    path = {**os.environ, "PATH": str(TEX) + os.pathsep + os.environ["PATH"]}
    run = lambda *command: subprocess.run(command, cwd=OUT, env=path, capture_output=True, text=True, encoding="utf-8", errors="replace")
    for command in (("pdflatex", "-interaction=nonstopmode", name), ("bibtex", name), ("pdflatex", "-interaction=nonstopmode", name), ("pdflatex", "-interaction=nonstopmode", name)):
        done = run(str(TEX / command[0]), *command[1:])
        if command[0] == "bibtex" and "error" in done.stdout.lower():
            print(done.stdout[-1500:])
    log = (OUT / f"{name}.log").read_text(encoding="utf-8", errors="replace").replace("\n", " ") + " "
    raw = (OUT / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    errors = re.findall(r"(?m)^! .+", raw)
    undefined = re.findall(r"(?:Reference|Citation) `[^']+' .{0,20}undefined", log)
    big = re.findall(r"Float too large[^\n]*", raw)
    over = [float(x) for x in re.findall(r"Overfull \\hbox \(([\d.]+)pt", raw)]
    pages = re.search(r"Output written on .*?\((\d+) pages?", log)
    print(f"{name}.pdf: {pages[1] if pages else 'no'} pages, {len(errors)} errors, {len(undefined)} undefined references, {sum(x > 1 for x in over)} lines too wide (most {max(over, default=0):.1f} pt), {len(big)} floats too large")
    for e in (*errors[:8], *undefined[:8]):
        print("  ", e)
    for suffix in (".aux", ".log", ".out", ".blg"):
        (HERE / "latex/build").mkdir(exist_ok=True)
        if (OUT / (name + suffix)).exists():
            shutil.move(OUT / (name + suffix), HERE / "latex/build" / (name + suffix))
    return bool(pages) and not errors and not undefined and not big


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    bibliography(), manuscript(), supplement()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.tex"))), "and references.bib")
    if "--no-pdf" not in sys.argv:
        sys.exit(0 if all([compile_pdf("Manuscript"), compile_pdf("Supplement")]) else 1)
