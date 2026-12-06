# Prespecified fixed-flank comparison

**PRESPECIFIED-FOLLOWUP.**

Compare centered Rabi, a single fixed flank at +2500 Hz relative to the commanded frequency, and two-point dither with the same nominal Bayesian tracker and 1,024 equal simulated shots per control step. Retain the frozen N0 grid, prior, hyperparameters, action limits, quantisation, and readout assumptions. Only the observation likelihood's probe response changes. In S2, the physical readout flips increase while the tracker keeps its nominal readout assumptions.

| Setting | Drift σ (Hz) | Readout flip probability | Matched condition |
| --- | ---: | ---: | --- |
| S0 | 500 | 0.02 | g2_sigmaRO_1_1 |
| S1 | 1000 | 0.02 | g2_sigmaRO_2_1 |
| S2 | 500 | 0.2 | g2_sigmaRO_1_4 |

Main seed base 2047864103 and pilot seed base 2047864104 had no exact digit-string match in 26,445 saved metadata/table files scanned. Use the same evaluation seed base and indexed drift streams across arms and settings. Hold the three settings fixed.

Pilot 50 episodes per arm on S0. Use 1,000 main episodes per arm and setting unless a pilot extrapolation exceeds 20 minutes per arm, in which case record the addendum before running 500 episodes. Exclude pilots from estimates.

Primary lock is the fraction of post-burn-in steps within ±1,000 Hz, inclusive. Secondary metrics are lock at the other retained half-widths and mean absolute error. Use 10,000 paired episode resamples, seed 1729, shared across arms and settings. Report all arm contrasts by setting and with equal setting weights.

Use the pooled primary comparison for interpretation. Dither leads when the full interval exceeds +1 pp. The arms are practically equivalent when the interval lies inside ±1 pp. The flank leads when the full interval is below −1 pp. Other outcomes are inconclusive.

Use a private simulator copy. Test existing-probe bit parity, the flank measurement distribution with physical readout flips, posterior recovery on a known monotone branch, and nominal per-shot Fisher information equality before the pilot.
