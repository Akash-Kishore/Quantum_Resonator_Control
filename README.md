# RMIPR–QRC paper package

This branch contains the audited inputs for writing Methods and Results for the simulated qubit frequency-tracking benchmark.

> **Correction, 23 December 2026.** Contrasts C‑7 and C‑8 in the frozen contrast table have been replaced, because the domain-randomized models were first evaluated under the wrong conditions. C‑1 and Figures 1–4 are unaffected. See the [correction note](paper/results/T1_Z1_CORRECTION.md).

## Methods and evidence tiers

| Evidence tier | Writing inputs |
| --- | --- |
| Frozen preregistered comparison | [Protocol and freeze addendum](paper/methods/frozen/PREREG.md), [frozen selection](paper/methods/frozen/selection.json), [analysis settings](paper/methods/frozen/analysis_config.json), [C‑1 source table](paper/results/T1_Z1_contrasts.csv), [applicable condition notes](paper/results/T1_Z1_contrasts.FOOTNOTES.md) |
| Retrospective archive analysis | [Analysis plan](paper/methods/ANALYSIS_PLAN_FINAL.md), [methods constants](paper/results/methods_numbers.csv), [shared-setting map](paper/results/shared_setting_map.csv) |
| Prespecified Bayesian flank comparison | [Flank plan](paper/methods/FLANK_PLAN.md), [pilot decision](paper/methods/FLANK_PLAN_ADDENDUM.md), [recorded inputs](paper/methods/flank_plan_inputs.json) |
| Later targeted Bayesian S2 calibration | [Control plan](paper/methods/S2_CONTROL_PLAN.md), [results and interpretation](paper/methods/S2_CONTROL_RESULTS.md), [exact table](paper/results/s2_readout_calibration_followup.csv) |

## Figures and exact results

The [figures directory](paper/figures) contains the corrected PDFs and PNGs at the supplied widths. The [captions directory](paper/captions) contains the archived caption text. Final typesetting should align the captions with the corrected exports.

| Display | Default PDF | Numerical source |
| --- | --- | --- |
| Figure 1 · Absolute lock and probe gains | [Double column](paper/figures/figure1_probe_comparison_double.pdf) | [Absolute scores and gains](paper/results/lock_results.csv) |
| Figure 2 · Joint grid and shared settings | [Double column](paper/figures/figure2_joint_grid_double.pdf) | [Grid cells](paper/results/grid_cells.csv), [shared settings](paper/results/shared_settings.csv), [absolute scores](paper/results/lock_results.csv) |
| Figure 3 · Lock against tolerance | [Double column](paper/figures/figure3_lock_tolerance_double.pdf) | [Five retained widths and intervals](paper/results/lock_results.csv) |
| Analytic probe response | [Double column](paper/figures/figure4_probe_response_double.pdf) | [Response curves](paper/results/probe_response.csv), [nominal information per shot](paper/results/probe_information.csv) |
| Original Bayesian flank study | [Full width](paper/figures/flank_followup.pdf) | [Original flank table](paper/results/flank_followup.csv) |
| Calibrated S2 follow-up | Small results table | [S2 lock and MAE contrasts](paper/results/s2_readout_calibration_followup.csv) |

Use the frozen C‑1 interval with the preregistered result and the FIX‑5 intervals with Figures 1–3. The original flank figure uses the original tracker assumptions. Figure 2 colors saturate beyond ±20 percentage points while the cell labels retain their numeric values. Figure 3 treats the tested widths as discrete positions, offsets the markers for readability and includes intervals that can lie within the symbols. The analytic dither observation is the positive-channel probability minus the negative-channel probability.

Use equal simulated shots per control step when reporting the comparisons. The PPO policies were trained separately by probe with a simulator-state reward. The ranking comparisons are conditional on the panel and width. Scope the readout intervention to the configured tracker in simulated S2. Its residual interval spans zero. See [citation records](paper/references/references_check.csv) and the [related-work claim check](paper/references/RELATED_WORK_CHECK.md).

## Supporting branches

- [Supplement](https://github.com/Akash-Kishore/Quantum_Resonator_Control/tree/codex/qrc-supplement/supplement) holds the seven mapped supplemental displays, captions, and source tables.
- [Reproducibility and provenance](https://github.com/Akash-Kishore/Quantum_Resonator_Control/tree/codex/qrc-reproducibility/evidence) holds the original corrected ZIP, the sealed result inputs and paired arrays, plus verification records and analysis source.
- [Previous GitHub main](https://github.com/Akash-Kishore/Quantum_Resonator_Control/tree/codex/qrc-legacy-main) preserves the exact pre-publication repository tree and history.
