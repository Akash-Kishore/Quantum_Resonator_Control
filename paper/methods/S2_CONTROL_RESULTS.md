# S2 calibrated-readout control

**Later targeted follow-up.** This control was motivated by the original S2 result and was outside the frozen preregistration. For this configured Bayesian tracker in S2, the dither-minus-flank lock gap fell from **+65.24 pp** to **+0.06 pp** after readout calibration. The change was **−65.18 pp** (95% interval **−65.82 to −64.55 pp**). The reduction shows that readout-model mismatch contributed to the original S2 gap. The calibrated interval spans zero, so the direction of any residual gap is inconclusive and the interval alone cannot establish equivalence.

## Absolute outcomes

| Probe and assumed flip probability in each direction | Lock at ±1 kHz (%) | MAE (Hz) |
| --- | ---: | ---: |
| Fixed flank, 2% archived | 26.52 [25.90, 27.13] | 4,295.99 [3,916.50, 4,682.26] |
| Two-point dither, 2% archived | 91.76 [91.61, 91.91] | 459.91 [457.94, 461.97] |
| Fixed flank, 20% calibrated | 94.44 [94.34, 94.55] | 416.79 [415.30, 418.32] |
| Two-point dither, 20% calibrated | 94.50 [94.40, 94.60] | 416.05 [414.57, 417.52] |

## Paired contrasts

| Contrast | Lock difference (pp) | MAE difference (Hz) |
| --- | ---: | ---: |
| Original dither minus flank | +65.24 [+64.61, +65.87] | −3,836.09 [−4,222.97, −3,456.89] |
| Calibrated dither minus flank | +0.06 [−0.03, +0.14] | −0.74 [−1.57, +0.09] |
| Calibrated gap minus original gap | −65.18 [−65.82, −64.55] | +3,835.35 [+3,456.71, +4,222.24] |

The primary outcome is the per-episode fraction of the 180 retained steps with absolute tracking error ≤1,000 Hz. MAE uses the same post-burn-in steps. Each point is a mean across 1,000 paired episodes. Brackets give 95% percentile intervals from 10,000 draws with seed 1729. Each draw used the same episode indices across all four arms. Intervals are conditional on S2 and the fixed tracker configurations.

The simulator held physical 0→1 and 1→0 error at 20% and used 1,024 equal simulated shots per control step. The nominal tracker’s two assumed readout probabilities were the only configuration change. Both new arms reproduced the archived drift-stream hash for episode indices 0–999. The original lock gap and both interval endpoints reconciled with the archived FIX‑5 table. The flank and dither arm runtimes were 27.19 s and 33.41 s. [Plan](S2_CONTROL_PLAN.md) · [Intervention checks]https://github.com/Akash-Kishore/Quantum_Resonator_Control/tree/codex/qrc-reproducibility/evidence/archive/PAPERFIX_MANUSCRIPT/final_closeout/s2/intervention_check.json · [Result table](../results/s2_readout_calibration_followup.csv) · [Array and sidecar receipts]https://github.com/Akash-Kishore/Quantum_Resonator_Control/tree/codex/qrc-reproducibility/evidence/archive/PAPERFIX_MANUSCRIPT/final_closeout/s2/verified_result.json

