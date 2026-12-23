# Correction to contrasts C-7 and C-8

23 December 2026

**The first published values of C-7 and C-8 were wrong. [T1_Z1_contrasts.csv](T1_Z1_contrasts.csv) now holds corrected values.** The direction of both contrasts is unchanged. Their sizes, intervals and p-values are not. The Holm-adjusted p-value of C-5 also changes, because the adjustment ranks all contrasts together.

| Quantity | First published | Corrected |
| --- | ---: | ---: |
| DRcurr, mean lock over the 34 one-factor labels (%) | 61.81 | 67.02 |
| DR, mean lock over the 34 one-factor labels (%) | 51.53 | 53.13 |
| C-7, DRcurr minus plain PPO (pp) | -15.35 [-21.04, -10.35] | -10.14 [-16.93, -4.19] |
| C-7, exact Mann-Whitney p, then Holm-adjusted p | 0.000011, 0.000087 | 0.00105, 0.00525 |
| C-7, Cliff's delta | -1.00 | -0.82 |
| C-8, DRcurr minus DR (pp) | +10.28 [+5.19, +16.01] | +13.89 [+6.26, +22.31] |
| C-8, exact Mann-Whitney p, then Holm-adjusted p | 0.00893, 0.0357 | 0.00520, 0.0208 |
| C-8, Cliff's delta | +0.68 | +0.72 |
| C-5, Holm-adjusted p | 0.00363 | 0.00435 |

Brackets give 95% paired model-seed bootstrap intervals.

## Cause

The evaluation settings of `rl__dither__DR` and `rl__dither__DRcurr` still contained the domain-randomization option used in training. Each evaluation therefore drew random shots, readout error, drift and delay instead of the condition named in its label. The saved records kept only simple settings, so they did not show that the option was on.

Two checks confirm this. The stored mean lock of each configuration is identical at all five drift levels of the joint grid. Re-running one model of each configuration at three conditions with the option on reproduces the stored episode scores exactly.

## Corrected evaluation

All 10 DR and 10 DRcurr models were evaluated again with the option off. The trained models, evaluation seed base (900000) and lock definition are the same as before, and so are the episode counts: 300 per one-factor label and 100 per joint-grid cell. The separate 1,000-episode nominal evaluation was not repeated. [T1_Z1_dr_corrected_cells.csv](T1_Z1_dr_corrected_cells.csv) lists the mean lock of every model and condition.

Seven of the 34 one-factor labels repeat the nominal condition: `ofat_action_delay_0`, `ofat_dac_bits_12`, `ofat_drift_kind_gaussian`, `ofat_drift_sigma_500`, `ofat_omega_5000`, `ofat_readout_0.02`, `ofat_shots_1024`. The cell table lists that condition once, as `nom`. Count it seven times to rebuild the 34-label means.

The statistics use the same code, bootstrap seed and number of draws as the original table. That code reproduces the first published C-7, C-8 and Holm values from the original records.

## Status and limits

- The corrected values are a post-hoc re-evaluation. They are not the original sealed evaluation.
- The plain PPO, Bayesian, PID, hill-climbing and filter evaluations did not use this option. C-1 to C-6, TR-1 and TR-2 keep their estimates and intervals.
- Figures 1 to 4 and the flank study contain no DR or DRcurr results.
- The original records stay in the project archive and must not be used for DR or DRcurr claims.
