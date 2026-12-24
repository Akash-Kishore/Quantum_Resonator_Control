# Quantum Resonator Control: qubit frequency tracking in simulation

A simulation study of how to keep a drive on resonance with a qubit whose frequency drifts. It compares agents trained with proximal policy optimization (PPO), a Bayesian tracker and a PID controller, and it changes the measurement as well as the controller.

**Paper:** *Separating probe and controller effects in simulated qubit frequency tracking with reinforcement learning and classical control*. Author: Akash Kishore ([ORCID 0009-0005-8128-5355](https://orcid.org/0009-0005-8128-5355)), Dayananda Sagar College of Engineering, Bengaluru, India. It is a draft for submission and has not been peer reviewed or published.

| Read | Format |
| --- | --- |
| Manuscript | [PDF](manuscript/Manuscript.pdf) · [Word](manuscript/Manuscript.docx) · [LaTeX](manuscript/latex/Manuscript.tex) |
| Supplement | [PDF](manuscript/Supplement.pdf) · [Word](manuscript/Supplement.docx) · [LaTeX](manuscript/latex/Supplement.tex) |
| arXiv version, not yet submitted | [PDF](manuscript/arxiv/qrc_probe_controller.pdf) · [LaTeX](manuscript/arxiv/source/qrc_probe_controller.tex) · [ZIP of the source](manuscript/arxiv/qrc_arxiv_source.zip) |
| Data and code | [data_and_code](data_and_code/README.md) · Zenodo, DOI [10.5281/zenodo.25589074](https://doi.org/10.5281/zenodo.25589074) |

## Main results

The score is the lock, the share of time steps with a tracking error within ±1 kHz. The values are means over ten newly trained PPO models per probe, with 95% intervals over the models.

| Comparison, in percentage points | 34 one-factor tests | 25 joint-grid conditions |
| --- | --- | --- |
| PPO with two-point dither minus PPO with a centered Rabi probe | +24.5 [22.5, 26.5] | +20.2 [17.7, 22.7] |
| PPO minus the Bayesian tracker, both with dither | −2.5 [−3.8, −1.3] | −7.8 [−9.9, −5.8] |
| PPO minus the PID controller, both with dither | −4.1 [−5.4, −2.8] | −5.4 [−7.5, −3.4] |
| PPO minus the Bayesian tracker, both with centered Rabi | +2.6 [0.9, 4.3] | −5.5 [−7.3, −3.8] |

All results come from simulation with ideal pulses. They do not predict the performance of a real device, and they are not evidence of a quantum advantage.

## Check the results

```
cd data_and_code
conda create -n qrc python=3.10.19
conda activate qrc
python -m pip install -r requirements.txt
python check.py
```

`check.py` compares all files with their hashes, rebuilds the tables and figures of the paper, and repeats a sample of the evaluations. It was tested on one Windows 11 laptop. The [README of the data](data_and_code/README.md) describes the folders, the run times and what to expect on another processor.

To compile the paper, put `sn-jnl.cls` and `sn-basic.bst` from the [Springer Nature LaTeX template](https://www.springernature.com/gp/authors/campaigns/latex-author-support) (version of December 2024) into `manuscript/latex`. Then run `pdflatex`, `bibtex`, `pdflatex` and `pdflatex`.

## Folders

| Folder | Contents |
| --- | --- |
| `manuscript/` | The paper and the Supplement, the seven figures, in `arxiv/` the same text as one document for arXiv, and in `source/` the text files and scripts that build and check them |
| `data_and_code/` | Simulator, trained models, scores of all evaluations, analysis plans, and the scripts behind every table and figure |
| `paper/` | Earlier writing package of December 2026, with figures of the original PPO models. The manuscript replaces it |
| `supplement/` | Earlier supplementary displays and their source tables |
| `evidence/` | Raw evidence and provenance records of the earlier analysis |

The original PPO models were trained on repeated and shared episodes. The manuscript therefore reports new models as its main results and gives the original ones beside them. In the earlier folders, contrasts C‑7 and C‑8 were [corrected on 23 December 2026](paper/results/T1_Z1_CORRECTION.md).

## Licences

- **Code and settings:** MIT, see [LICENSE](LICENSE)
- **Models, scores, tables, figure data and documents of the study:** CC BY 4.0, see [LICENSE-DATA.md](LICENSE-DATA.md)
- **Manuscript, Supplement and their seven figures:** all rights reserved until publication, see [LICENCE_OF_THE_MANUSCRIPT.md](manuscript/LICENCE_OF_THE_MANUSCRIPT.md)
