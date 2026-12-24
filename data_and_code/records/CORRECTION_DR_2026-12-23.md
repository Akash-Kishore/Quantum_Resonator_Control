# Correction to the DR and DRcurr results

23 December 2026

**All earlier DR and DRcurr results in this project were wrong and have been replaced.** Both arms are dither PPO models trained with domain randomization. No other model or controller is affected.

## Cause

The evaluation configs for these two arms still held the training entry `dr`. Every scored episode therefore drew random shots, readout error, drift and delay instead of the condition in its label. The evaluator saves only simple settings, so the result files did not record that the option was on.

The entry is missing from the saved settings of exactly 2,058 sealed evaluations, all DR or DRcurr. The other 12,584 record it as off.

## What was done

1. All 2,058 evaluations were repeated with `dr` removed and nothing else changed. The [corrected scores](../data_new/DR_rescore/README.md) sit beside the sealed originals, which are untouched.
2. `code/paperfix/raw.py` now reads the corrected scores and stops if one is missing. `code/qstudy/evaluate.py` now refuses a config that still holds `dr`.
3. The affected tables and figures were rebuilt with the project's own scripts. Before the fix, the same scripts reproduced the previous versions of these files byte for byte, apart from PDF timestamps.

## Results

| Quantity | Before | Corrected |
| --- | ---: | ---: |
| DR, stressed lock over 34 one-factor labels (%) | 51.53 | 53.13 |
| DRcurr, stressed lock over 34 one-factor labels (%) | 61.81 | 67.02 |
| DR, nominal lock (%) | 53.19 | 58.96 |
| DRcurr, nominal lock (%) | 63.71 | 75.32 |
| C-7, DRcurr minus plain PPO (pp) | -15.35 [-21.04, -10.35] | -10.14 [-16.93, -4.19] |
| C-7, Holm-adjusted p | 0.000087 | 0.00525 |
| C-8, DRcurr minus DR (pp) | +10.28 [+5.19, +16.01] | +13.89 [+6.26, +22.31] |
| C-8, Holm-adjusted p | 0.0357 | 0.0208 |
| C-5, Holm-adjusted p | 0.00363 | 0.00435 |
| Failed episodes, of 3,259,500 | 1,454,356 | 1,436,709 |
| Failures with a stored trace | 78,105 (5.37%) | 78,301 (5.45%) |

Both contrasts keep their direction. Plain dither PPO still scores higher than either DR arm.

## Files rebuilt

- **`PAPERFIX/tables`:** `T1_Z1_contrasts`, `T2_Z1_P1P2_per_config`, `T2_34cell_sensitivity`, `T2_audit_comparison`, `contrast_audit_comparison`, `results_master`, `matched_protocol_comparisons`, `sealed_run_metrics`, `taxonomy_by_seed`, `taxonomy_by_config`, `taxonomy_totals`
- **`PAPERFIX/figures`:** `FA` and comparative charts 04 to 14
- **`PAPERFIX_FIGS`:** `ofat_controllers`, `matched_comparisons_stressed`, `matched_comparisons_nominal_z1`, their data table and the figure catalog
- **`PAPERFIX_MANUSCRIPT/run2`:** `taxonomy_totals`, `taxonomy_by_config` and the number ledger
- **Records:** the evidence index, the closing report, `paper_package` and its manifest

The previous version of every changed file is in `archive_old_outputs/DR_correction_2026-12-23`, with a list of old and new SHA-256 values.

## Limits

- The corrected scores are a post-hoc re-evaluation, not the original sealed evaluation. Say so wherever DR or DRcurr appears in the paper.
- `T2_audit_comparison` and `contrast_audit_comparison` now report mismatches for DR, DRcurr, C-5, C-7 and C-8. This is expected, because the November audit used the same invalid scores.
- Six validation-only runs of a Ramsey DRcurr side experiment (`results/val/aerft__*`) have the same fault. No table, figure or claim uses them, so they were not repeated. Do not use them.
- Dated records were left as written. These include the closeout snapshots in `PAPERFIX_MANUSCRIPT/final_closeout`, the visual-check sheets in `PAPERFIX_FIGS` and the integrity logs. They describe the earlier files, so their hashes no longer match the rebuilt ones.
