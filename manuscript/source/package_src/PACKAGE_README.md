# Publisher package

| Folder | What it is | Where it goes |
| --- | --- | --- |
| `1_manuscript` | The paper and the Supplement as LaTeX (`latex`), Word and PDF files, and the seven figures as separate files | The journal's submission system |
| `2_data_and_code` | Data, trained models, code and analysis plans, with a program that checks them | A public archive that gives a DOI, such as Zenodo |

## Before you submit

1. **Fill in the yellow passages** in `latex/Manuscript.tex` (each one is an `\authortodo`) or in `Manuscript.docx`, whichever you submit, and the author names on the first page of the Supplement: authors, use of AI tools, acknowledgements, author contributions, funding, data availability, code availability and competing interests.
2. **Complete `2_data_and_code/CITATION.cff`** with all authors and ORCID numbers.
3. **Upload `2_data_and_code`** to the archive as one ZIP file. Most archives can reserve a DOI before the files are public.
4. **Put the DOI** in the data and code availability statements and in `CITATION.cff`.
5. **Submit** either the `latex` folder as one ZIP file together with the PDFs, or the two Word files. All formats hold the same text. After a change in a `.tex` file, compile it again: `pdflatex`, `bibtex`, `pdflatex`, `pdflatex`. The separate files in `1_manuscript/figures` are for the case that the journal asks for them.
6. **Choose the publishing route** after acceptance. `1_manuscript/LICENCE_OF_THE_MANUSCRIPT.md` says why the manuscript has no open licence before that.

## Text for the archive

- **Title:** Data and code for: Separating probe and controller effects in simulated qubit frequency tracking with reinforcement learning and classical control
- **Description:** Simulator, trained reinforcement-learning models, scores of all evaluations, analysis plans, and the scripts behind every table and figure of the paper. All results come from simulation. `python check.py` rebuilds the tables and figures and repeats a sample of the evaluations.
- **Keywords:** qubit frequency drift, feedback control, reinforcement learning, proximal policy optimization, Bayesian estimation, quantum control
- **Licences:** CC BY 4.0 for data and models, MIT for code. The seven finished figures belong to the article and are not licensed with the archive

If a file in `2_data_and_code` changes, its hash in `MANIFEST.csv` must be updated too, or the file check will report it. `CITATION.cff` is left out of that list so that you can complete it.
