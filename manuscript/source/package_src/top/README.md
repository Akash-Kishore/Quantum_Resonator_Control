# Data and code: separating probe and controller effects in simulated qubit frequency tracking

This archive holds the simulator, the trained models, the scores of every evaluation, the analysis plans, and the scripts behind every table and figure of the paper and its Supplement. All of it comes from simulation.

## 1. Install

You need [conda](https://docs.conda.io), an internet connection and about 6 GB of disk space. A graphics card is not needed.

```
conda create -n qrc python=3.10.19
conda activate qrc
python -m pip install -r requirements.txt
```

The versions in `requirements.txt` are the ones behind the published results. They were tested on Windows 11. The required PyTorch build also exists for Linux, but the archive has not been tested there. It does not exist for macOS.

## 2. Run

```
python check.py
```

| Command | What it does | Time on the original laptop |
| --- | --- | --- |
| `python check.py` | Checks all files and plans, rebuilds every table, statistic and figure, and repeats a sample of the evaluations | The file, table, statistics and figure checks take under a minute together. The repeated evaluations take longer |
| `python check.py --train` | Also trains one model again and compares its weights | About 1 minute more |
| `python check.py --full` | Repeats every evaluation | About 7 hours (estimated, not run) |
| `python check.py --only tables` | Runs one check. The names are in `python check.py --help` | Seconds to a few minutes |

`--jobs N` sets how many evaluations run at once. Each uses one processor core and about 0.7 GB of memory. The results go to the folder `results`.

| Result | Meaning |
| --- | --- |
| identical | Every stored value is the same |
| close | Some values differ, but the lock differs by at most 0.5 percentage points |
| different | The lock differs by more than 0.5 percentage points. This counts as a failed check |

On the original laptop (Intel Core i5-13450HX, Windows 11) everything should be identical. On another processor, expect mostly "close", because rounding in the last digits changes a few control steps. Images can differ slightly if the font Arial is missing.

## 3. Where each part of the paper comes from

| Part of the paper | Script | Raw data |
| --- | --- | --- |
| Table 3 and Tables S3, S4, S6 to S13 | `paper/tables.py` | `first_plan/scores`, `new_models/eval` |
| Tables S1 and S2 | `paper/tables.py` | `first_plan/scores` |
| Table S5 (bootstrap intervals) | `paper/recompute.py` | `first_plan/scores`, `new_models/eval` |
| Table S14 and Section S8 | `paper/recompute.py` | `aer_check` |
| Section S3, paired comparison of the interim models | `paper/recompute.py` | `interim_models/paired_scores` |
| Section 4.6 | `paper/recompute.py` | `flank/data`, `flank/calibrated` |
| Figures 1 to 7 | `paper/figure_data.py`, then `paper/make_figures.py` | The folders above |
| All main results in one text file | `paper/results.py` | The folders above |

Tables 1 and 2 describe settings. They are in `first_plan/qstudy/stress.py`, `envs.py` and `controllers.py`.

`paper/reference` holds the project's own earlier result tables. The scripts compare their values with them. For Table S14 and Section S3, `recompute.py` recalculates the mean differences and the tests from the raw data. The bootstrap intervals of these two come from the reference tables.

## 4. Folders

| Folder | Contents |
| --- | --- |
| `first_plan/` | Simulator, training code, settings, 177 models and 14,642 evaluations. It has its own `README.md` and `check.py`. The original models of the paper are `rl__dither__plain`, `rl__rabi__plain` and the variants in Section S2 |
| `new_models/` | The 20 new models behind the main results, their code, settings, training logs and scores. `eval/` also holds the scores of the interim models, in the files that start with `earlier_` |
| `interim_models/` | The 20 interim models, the two amendments that planned them, and the scores of the paired comparison |
| `flank/` | Fixed-flank follow-up: plans, simulator with the flank probe, and the tracking error of every step |
| `aer_check/` | Scores of the check with Qiskit Aer |
| `paper/` | Scripts, tables, figure data and figures of the paper |
| `records/` | Notes on the choice of the PPO settings and the PID gains, and on the correction described in Section S1 |
| `checks/` | Scripts used by `check.py` |

## 5. Analysis plans

`PLANS.csv` lists each plan with its date, its SHA-256 hash and what it covers. `python check.py --only plans` compares the hashes. The files in `flank/data` record the hash of `flank/plans/flank_plan_inputs.json`, which holds the settings fixed together with the flank plan. None of the plans was placed in a public registry. The two amendments and the first plan also cover studies that the paper does not report.

## 6. Words that differ from the paper

| In the files | In the paper |
| --- | --- |
| `ofat_…` | one-factor tests |
| `g2_sigmaRO_i_j` | joint grid, drift step number i and readout error number j, counted from 0 |
| `nom` | nominal condition |
| `P1`, `P2` | lock in the nominal condition, one-factor average |
| `earlier`, `advancing` | interim models |
| `ctrl:bayes:nominal`, `ctrl:bayes:oracle` | nominal and matched Bayesian tracker |
| `rl__…__plain` | plain PPO |
| `filter`, `gru8`, `DR`, `DRcurr`, `full` | tracker inputs, memory, randomized training, gradual randomized training, combined |
| `lock_w1000` | lock within ±1 kHz |
| `sealed` | test episodes |

## 7. Train a model again

Training one new model took 8 to 27 minutes on the original laptop. Run this inside `new_models`, in PowerShell:

```
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:PAPERFIX_D_LEAN_WORKERS = "1"; $env:PYTHONPATH = "code"
python code/qstudy/train_ppo.py --config configs/dither_advancing_config.json --seed 2010 --out ../results/dither_2010
```

On another processor the weights may differ from the published ones, because training is sensitive to rounding.

## 8. Unchanged files

The files listed in `new_models/FROZEN.sha256`, the scripts in `flank/original_scripts`, the training logs and the notes in `records` are kept exactly as they were. Some of them name folders of the original computer, such as `C:\Projects\PAPERFIX`. The scripts in `paper` and `checks` do the same work with paths inside this archive.

## 9. Licence and citation

- **Code and settings:** MIT License, in `LICENSE`
- **Models, scores, tables, figure data and documents:** Creative Commons Attribution 4.0 (CC BY 4.0), in `LICENSE-DATA.md`
- **The seven finished figures in `paper/figures`:** part of the article, under the terms of the published article

`CITATION.cff` says how to cite the archive.
