# Models and scores of the first plan

This folder also works on its own. The guide one level up covers the whole archive. The paper uses the 90 models whose names start with `rl__`; the other models belong to studies that the paper does not report.

Use this package to check the simulation results behind the paper on your own computer. It holds the 177 trained models, the simulator, the stored scores of all 14,642 final evaluations, and one program that compares everything.

## 1. Install

You need [conda](https://docs.conda.io), an internet connection and about 6 GB of disk space. The download is about 3 GB and takes around 10 minutes on a fast connection. A graphics card is not needed.

```
conda create -n qrc python=3.10.19
conda activate qrc
python -m pip install -r requirements.txt
```

The versions in `requirements.txt` are the ones behind the published results. Other versions can change the numbers.

These steps were tested from an empty environment on Windows 11 on 23 December 2026. The required PyTorch build also exists for Linux, but the package has not been tested there. It does not exist for macOS.

## 2. Run

```
python check.py
```

| Command | What it repeats | Time on the original laptop |
| --- | --- | --- |
| `python check.py` | File hashes, 12 result tables, and one evaluation of every model and baseline (192) | About 3 minutes |
| `python check.py --each 5` | The same, with five evaluations each (960) | About 10 minutes |
| `python check.py --full` | All 14,642 evaluations | About 6 hours (estimated, not run) |
| add `--train` | Also trains one model again and compares its weights | About 1 minute more |

`--jobs N` sets how many evaluations run at once. Each one uses one processor core and about 0.7 GB of memory.

## 3. Read the result

The program prints one line for each check and saves everything in `results`.

| Result | Meaning |
| --- | --- |
| identical | Every stored value is the same, including the step-by-step records of failed episodes |
| close | Some values differ, but the lock score differs by at most 0.5 percentage points |
| different | The lock score differs by more than 0.5 percentage points. This counts as a failed check |

- **On the original laptop, everything should be identical.**
- **On another processor, expect mostly "close".** Rounding in the last digits differs, and a few control steps then change. We imitated an older processor on the original laptop to see how much this matters: 9 of 192 evaluations were identical and the other 183 were close. The largest lock difference was 0.24 points and the average was about 0.001 points.
- **The thread count matters in the same way.** With 10 threads instead of one, the largest difference was 0.12 points.
- **Training is more sensitive.** On another processor `--train` may give different weights. That does not mean the published scores are wrong, because those come from the supplied models.

## 4. Settings that matter

`check.py` sets these for you. You need them only if you run the scripts yourself.

| Step | Setting |
| --- | --- |
| Scoring | One thread: `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` |
| Training | Ten threads, PyTorch's default on the original laptop: `OMP_NUM_THREADS=10` and `MKL_NUM_THREADS=10` |
| Computer | Intel Core i5-13450HX, Windows 11 |
| Graphics card | NVIDIA RTX 3050 Laptop, used only to train the `gru8` and `dither full` models |

To train a study model again, run this inside `qstudy` (2 million steps, about 10 to 30 minutes on the original laptop):

```
python train_ppo.py --config configs/frozen/rl__dither__plain.json --seed 104 --out ../results/training/dither_plain_104
```

The settings are in `configs/frozen`, except those for `s15__E2` and `s15__E3`, which are in `configs_tierb`.

## 5. What is in the package

| Item | Contents |
| --- | --- |
| `check.py` | The program described above |
| `qstudy/` | Simulator, training code, settings, preregistrations, and the models in `runs` and `runs_snap` |
| `evaluations.csv` | One row for each evaluation: model, condition, episodes, seed, and a hash of the full original result |
| `scores/` | The score of every episode in those evaluations |
| `tables/` | The published tables that these scores produce |
| `analysis/` | The script that makes the tables, and the older results it compares with |
| `MANIFEST.csv` | Size and SHA-256 of every other file |
| `LICENSE`, `LICENSE-DATA.md` | Terms for reuse |

The script `analysis/tools/paper_tables.py` is the one used for the paper, unchanged. Only the small files that tell it where to find the data were rewritten for this package.

## 6. What to know before you compare

- **Corrected DR scores.** The `DR` and `DRcurr` models were first scored with domain randomization left on, so the stated conditions were not applied. All 2,058 affected evaluations were scored again on 23 December 2026, and this package uses the corrected scores and settings. `T2_audit_comparison.csv` and `contrast_audit_comparison.csv` compare with an audit made before the correction, so the DR rows there say `False`.
- **Other `False` entries.** The paper replaced the audit's test for C-3 and C-4 with an interval over episodes. That changes those two rows and the adjusted p-values (`p_holm`) of others.
- **"aer" evaluations.** The 286 evaluations whose names contain `aer` ran on the analytic surrogate, not on Qiskit Aer. They are not evidence about Aer.
- **Training seeds.** Models 101 to 110 share some random streams, and each training environment replays its episode after a reset. The intervals across models are probably too narrow. The scores themselves are not affected.
- **`results_master.csv`** holds the 64 rows that belong to these evaluations. The full project table has more rows from later experiments.

## 7. What is not covered

- The new and interim models, the fixed-flank follow-up and the paper's figures are in the folders beside this one
- Later exploratory studies of other questions, the earlier project phases and the ESP32 hardware are not part of the paper

## 8. Licence

- **Code and settings:** MIT License, in `LICENSE`
- **Models, scores, tables and documents:** Creative Commons Attribution 4.0 (CC BY 4.0), in `LICENSE-DATA.md`, which lists the files and a suggested credit

Both let you reuse the material if you keep the credit. The packages in `requirements.txt` are not included here and have their own licences.
