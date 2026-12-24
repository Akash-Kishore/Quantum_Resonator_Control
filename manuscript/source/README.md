# Source of the manuscript

The text of the paper is in the numbered `.md` files. The scripts turn it into the Word and LaTeX files and check it against the scores, the settings in the code and the cited sources.

| File | Purpose |
| --- | --- |
| `build.py`, `build_tex.py` | Write the Word files, and the LaTeX files with their PDFs |
| `build_arxiv.py`, `check_arxiv.py` | Write the arXiv version in `../arxiv`, and compare its words, numbers and references with the journal version |
| `check_text.py`, `check_methods.py`, `supplement_tables.py` | Compare every number in the text with the scores and the code |
| `claims.py`, `claims.json`, `CLAIMS.md` | Evidence for each sentence |
| `check_sources.py`, `SOURCES.md`, `references.json` | Cited sources and what each one supports |
| `same_text.py` | Checks that the Word and PDF versions agree |
| `make_package.py`, `package_src/` | Build the folder `data_and_code` |

The scripts are kept as a record. They read folders of the original computer and do not run from this repository alone. Not included, because they belong to others: the citation style `springer-basic.csl` ([CSL style repository](https://github.com/citation-style-language/styles)), the LaTeX class and reference style of Springer Nature, and the list of quoted passages used by `check_sources.py`. The author's notes on the upload, `arxiv_guide.md`, which `build_arxiv.py` fills in, are not included either.

The scripts are under the MIT License in the main folder. The text is not, see `../LICENCE_OF_THE_MANUSCRIPT.md`.
