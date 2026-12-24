# Publisher package

| Folder | What it is | Where it goes |
| --- | --- | --- |
| `1_manuscript` | The paper and the Supplement as LaTeX (`latex`), Word and PDF files, and the seven figures as separate files | The journal's submission system |
| `2_data_and_code` | Data, trained models, code and analysis plans, with a program that checks them | Zenodo, under the DOI 10.5281/zenodo.25589074 |

## Before you submit

1. **Read the final text**, above all Section 3.8 on the use of AI tools and the Declarations. They state that you reviewed the whole text and that there was no funding and no competing interest.
2. **Publish the Zenodo record** with `2_data_and_code` as one ZIP file. Its DOI, https://doi.org/10.5281/zenodo.25589074, is already in the paper and in `CITATION.cff`, and works only after publication.
3. **Submit** either the `latex` folder as one ZIP file together with the PDFs, or the two Word files. All formats hold the same text. After a change in a `.tex` file, compile it again: `pdflatex`, `bibtex`, `pdflatex`, `pdflatex`. The separate files in `1_manuscript/figures` are for the case that the journal asks for them.
4. **Choose the publishing route** after acceptance. `1_manuscript/LICENCE_OF_THE_MANUSCRIPT.md` says why the manuscript has no open licence before that.

## Text for the archive

- **Title:** Data and code for: Separating probe and controller effects in simulated qubit frequency tracking with reinforcement learning and classical control
- **Description:** Simulator, trained reinforcement-learning models, scores of all evaluations, analysis plans, and the scripts behind every table and figure of the paper. All results come from simulation. `python check.py` rebuilds the tables and figures and repeats a sample of the evaluations.
- **Keywords:** qubit frequency drift, feedback control, reinforcement learning, proximal policy optimization, Bayesian estimation, quantum control
- **Licences:** CC BY 4.0 for data and models, MIT for code. The seven finished figures belong to the article and are not licensed with the archive

If a file in `2_data_and_code` changes, its hash in `MANIFEST.csv` must be updated too, or the file check will report it. `CITATION.cff` is not in that list.
