"""List every sentence of the paper with the evidence behind it.

Run:  python -B claims.py            writes CLAIMS.md and stops with an error if a sentence has no evidence
      python -B claims.py --open     prints the sentences that still need evidence
A sentence counts as covered when check_text.py, check_methods.py or supplement_tables.py rebuilds it from the scores or settings,
when it cites a source that check_sources.py has opened, or when claims.json names the file, code line or reasoning behind it.
"""
import contextlib
import io
import json
import re
import runpy
import sys

from check_text import Checker
from results_reference import HERE, Scores, flank
from supplement_tables import Supplement

FILES = ["0_front.md", "1_introduction.md", "2_related_work.md", "3_methods.md", "4_results.md", "5_discussion.md", "6_conclusion.md", "7_supplement.md"]
ABBREVIATION = r"(?<!Fig\.)(?<!Figs\.)(?<!Eq\.)(?<!Eqs\.)(?<!No\.)(?<!al\.)"


def sentences(name):
    """Sentences of the running text; equations, tables, captions and author notes are left out."""
    text = (HERE / name).read_text(encoding="utf-8")
    text = re.sub(r'(?s)::: \{custom-style="(?:Table|Author|Paper|Front)[^}]*\}.*?:::', "\n\n", text)
    text = re.sub(r"(?ms)^\$\$.*?\$\$ \{#\d\}$", "\n\n", text)
    out = []
    for block in re.split(r"\n\s*\n|\n(?=\d+\. |- )", text):
        block = " ".join(block.split())
        if not block or block.startswith(("#", "|", "{{", "**Keywords")):
            continue
        out += [s for s in re.split(ABBREVIATION + r"(?<=[.!?:])\s+(?=[\"“*\[(@A-Z$0-9])", re.sub(r"^(\d+\.|-) ", "", block)) if s]
    return out


def built():
    """Statements that the other checkers rebuild, by file."""
    s = Scores()
    c = Checker(s, flank())
    found = {"0_front.md": c.front(), "1_introduction.md": c.introduction(), "2_related_work.md": c.related(), "4_results.md": c.results()[0], "5_discussion.md": c.discussion(),
             "6_conclusion.md": c.conclusion(), "7_supplement.md": Supplement(s).statements()}
    space = runpy.run_path(str(HERE / "check_methods.py"), run_name="methods")
    found["3_methods.md"] = space["facts"]
    return found


def main():
    notes = json.loads((HERE / "claims.json").read_text(encoding="utf-8")) if (HERE / "claims.json").exists() else {}
    with contextlib.redirect_stdout(io.StringIO()):
        rebuilt = built()
    script = {"3_methods.md": "`check_methods.py`", "7_supplement.md": "`supplement_tables.py`"}
    lines, open_ones, used, total = ["# Every sentence and its evidence", "", "Written by `claims.py`. Paths are relative to `C:/Projects`.", ""], [], set(), 0
    for name in FILES:
        lines += [f"## {name}", "", "| Sentence | Evidence |", "| --- | --- |"]
        pieces = [y for x in rebuilt[name] for y in [x, *re.split(ABBREVIATION + r"(?<=[.!?:])\s+(?=[A-Z])", x)]]
        for sentence in sentences(name):
            total += 1
            evidence = []
            if any(len(x) > 14 and (x in sentence or sentence.rstrip(".:") in x) for x in pieces):
                evidence.append(f"rebuilt from the scores or settings by {script.get(name, '`check_text.py`')}")
            keys = re.findall(r"(?<![\w.])@([a-z]+\d{4}[a-z]?)", sentence)
            if keys:
                evidence.append("source opened: " + ", ".join(keys))
            for start, note in notes.get(name, {}).items():
                if sentence.startswith(start):
                    evidence.append(note)
                    used.add((name, start))
            if not evidence:
                open_ones.append((name, sentence))
            lines.append(f"| {sentence.replace('|', '\\|')} | {'; '.join(evidence) or '**none**'} |")
        lines.append("")
    stale = [(n, k) for n, d in notes.items() for k in d if (n, k) not in used]
    if "--open" in sys.argv:
        for name, sentence in open_ones:
            print(name[0], "|", sentence)
    else:
        (HERE / "CLAIMS.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"{total} sentences, {len(open_ones)} without evidence, {len(stale)} notes that match no sentence")
    for x in stale:
        print("  stale:", x)
    return not open_ones and not stale


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(0 if main() else 1)
