# FIX‑5 manuscript evidence replay

**PASS.** The three requested displays were rendered in a clean scratch directory from copied FIX‑5 tables using the archived plotting code. The outputs include single- and double-column PDF, PNG, and caption versions. All 18 files matched the corresponding archived SHA-256 hashes. The original flank comparison was recomputed independently of figure rendering from the nine saved arrays, using the archived table routine and shared episode resamples.

| Display | Double-column PDF | Companion table |
| --- | --- | --- |
| Absolute lock and probe gains | [Figure 1](replay/figures/figure1_probe_comparison_double.pdf) | [Verified values and intervals](replay/tables/probe_comparison_values.csv) |
| Joint grid and shared settings | [Figure 2](replay/figures/figure2_joint_grid_double.pdf) | [Cells, absolute summary, and shared comparisons](replay/tables/joint_grid_and_shared_values.csv) |
| Lock at the five retained widths | [Figure 3](replay/figures/figure3_lock_tolerance_double.pdf) | [Evaluated points and intervals](replay/tables/lock_tolerance_values.csv) |
| Original fixed-flank comparison | [Archived caption](inputs/PAPERFIX_MANUSCRIPT/run2/captions/flank_followup.md) | [Recomputed FIX‑5 table](replay/tables/flank_followup.csv) |

### Reproduce from the verified copies

Run these PowerShell commands from C:\Projects\PAPERFIX_MANUSCRIPT\final_closeout. The preflight copy command was run once on the empty closeout workspace. The three commands below use those copies and local scratch paths.

~~~powershell
& .\run_local.ps1 preflight
& .\run_local.ps1 original
& .\run_local.ps1 replay
~~~

The wrapper invokes C:\Users\akash\anaconda3\python.exe with -I -S -B and uses the installed packages through their explicit environment path. The replay matched the recorded Python 3.13.18, NumPy 2.1.3, pandas 2.2.3, SciPy 1.15.3, and Matplotlib 3.10.0. Agg rendered the figures with a private Matplotlib cache. Pillow 10.4.0 was available for comparison if a PNG differed. The commands and timings are in [COMMANDS.log](COMMANDS.log).

### Input provenance and checks

- Figure sources are run2\code\publication.py and PAPERFIX_FIGS\code\figstyle.py. The extracted Figure 1–3 routines are unchanged. The wrapper excluded the Figure 4 plotting block, disabled unrelated imports and run-driver code, and checked the instrumented plot objects before promoting exports. Source tables are run2\tables\lock_results.csv, grid_cells.csv, shared_settings.csv and probe_information.csv. Figure metadata uses run2\logs\sealed_input_manifest.csv and sealed_extraction.json. Exact original and copied paths, baselines, and hashes are in the [preflight inventory](protected_inputs_preflight.csv). Exact archive and output hashes, labels, axis limits and scales are in the [figure verification record](replay/figure_verification.json).
- Figure 1 checked four absolute points, three gain estimates, and all seven interval pairs. Figure 2 checked 50 joint-grid cells, the four displayed absolute values, the four centered-Rabi shared/outside interval pairs, and the ±20 pp color scale. Figure 3 checked all 40 absolute points and interval pairs, labels at 0.5, 1, 2, 3.333 and 5 kHz, and marker-only traces. Both layouts passed. Headline caption values, interval endpoints, widths and relevant counts were checked against FIX‑5.
- The table replay used the nine saved run2\data_new arms with their sidecars, MANIFEST.json, flank_plan_inputs.json and flank_pilot.json. The replay preserved 1,000 indexed episodes per arm and setting, five retained lock widths plus MAE, 10,000 paired draws at seed 1729, and equal setting weights. All 144 rows and 432 numerical entries reconciled. The CSV hash differs from FIX‑5 because parse/reserialization and floating-point arithmetic changed the last printed digits, with a maximum absolute difference of 4.55 × 10⁻¹³. Row keys, evidence tiers, and the pooled caption matched. [Flank verification record](replay/original_flank_verification.json)
- The older intervals were kept out of these figures. The FIX‑5 comparison records 47 earlier interval endpoints differing by over 0.01 pp, with a maximum of approximately 0.172 pp. For the centered-Rabi shared prefix, FIX‑5 uses +3.48 pp for the upper bound, while the older archive used +3.46 pp. The separate S2 follow-up table is [here](s2/s2_readout_calibration_followup.csv).

The clean replay used archived figure tables as its numerical inputs, so this pass verifies their identity, plotting, and caption use. The upstream aggregation of 1,298 archived evaluations is outside this figure replay. The nine-arm flank table was recomputed from its saved per-step errors.

