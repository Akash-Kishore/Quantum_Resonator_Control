"""Check that the Word files and the LaTeX PDFs hold the same words and numbers. Needs pdftotext and pandoc."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

from build_tex import TEX

HERE = Path(__file__).parent
CUT = r"(?m)^\s*(?:\d+ )?References\s*$"
sys.stdout.reconfigure(encoding="utf-8")


def tokens(text):
    text = unicodedata.normalize("NFKC", text).replace("\u2212", "-").replace("\u2010", "-").replace("\u00ad", "")
    text = re.sub(r"Fig\d\.pdf", " ", re.split(CUT, text)[0])
    text = re.sub(r"(?m)^\s*\d+\s*$", " ", text)               # page numbers
    text = re.sub(r"([^\W\d_])-\s*\n\s*([^\W\d_])", r"\1\2", text)      # words divided at a line end
    text = re.sub("[-\u2013]", " ", text)
    return Counter(re.findall(r"\d[\d,]*(?:\.\d+)?", text)), Counter(w.lower() for w in re.findall(r"[^\W\d_]{4,}", text))


def without_figures(name, folder):
    """The PDF compiled again with empty boxes for the figures, so that their axis labels do not count as text."""
    for path in (HERE / "latex").iterdir():
        if path.is_file():
            shutil.copy2(path, folder)
    source = Path(folder) / f"{name}.tex"
    source.write_text(source.read_text(encoding="ascii").replace("\\begin{document}", "\\setkeys{Gin}{draft}\n\\begin{document}", 1), encoding="ascii")
    env = {**os.environ, "PATH": str(TEX) + os.pathsep + os.environ["PATH"]}
    for _ in range(2):
        subprocess.run([str(TEX / "pdflatex"), "-interaction=nonstopmode", name], cwd=folder, env=env, capture_output=True)
    return Path(folder) / f"{name}.pdf"


for name in ("Manuscript", "Supplement"):
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "f.lua").write_text("function Image() return {} end")
        word = subprocess.run(["pandoc", str(HERE / f"{name}.docx"), "-t", "plain", "--wrap=none", "--lua-filter", str(Path(folder) / "f.lua")], capture_output=True).stdout.decode()
        pdf = subprocess.run(["pdftotext", "-raw", "-enc", "UTF-8", str(without_figures(name, folder)), "-"], capture_output=True).stdout.decode()
    (n1, w1), (n2, w2) = tokens(word), tokens(pdf)
    print(name, "| numbers:", sum(n1.values()), "in Word,", sum(n2.values()), "in the PDF | words:", sum(w1.values()), "and", sum(w2.values()))
    for label, a, b in (("numbers", n1, n2), ("words", w1, w2)):
        print(f"   {label} more often in Word:", dict((a - b).most_common(30)))
        print(f"   {label} more often in the PDF:", dict((b - a).most_common(30)))
