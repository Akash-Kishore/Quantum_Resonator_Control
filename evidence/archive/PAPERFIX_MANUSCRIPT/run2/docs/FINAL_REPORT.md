# Manuscript evidence report

**Tier 0 integrity alert.** Protected baseline comparisons recorded findings (after_hill 2, after_raw 2, finish 2, reconciliation 0, start 2). Findings include a parent repository ref outside the frozen baseline and a tracked-status difference in the independent GitHub checkout. The alert logs list affected paths and observations. Affected inputs require full-SHA-256 verification against the designated D: backup manifest. [Integrity alert](INTEGRITY_ALERT.md) · [Finding reconciliation](../logs/integrity_reconciliation.json)

## Integrity and execution

The starting audit verified 84,798 loose Git objects. 33,874 had last-write times before the first logged command. The closing audit verified 84,798 objects. The two objects from the prior stop passed decompression, Git header and SHA-1 checks. Their creation times precede the baseline and their observed freshening predates the command log. [Object deviations](DEVIATIONS.md) · [Initial audit](../logs/integrity_start.json) · [Closing audit](../logs/integrity_finish.json)

| Protected input identity | Initial vs closing |
| --- | --- |
| PAPER_EVIDENCE_INDEX.md | MATCH |
| MANIFEST.csv | MATCH |
| ANALYSIS_REPORT.md | MATCH |
| FIGURE_CATALOG.csv | MATCH |
| closeout.json | MATCH |
| closeout.json | MATCH |
| frozen_tag | MATCH |

0 generated table, figure or caption receipts have the UNVERIFIED-SOURCE flag. The confirmed Git findings concern protected metadata paths outside the sealed episode and simulator inputs.

The framework self-test passed. It exercised transient retry, persistent failure, a blocked dependent, continued independent work, and process kill and resume. [Self-test](../logs/selftest.json)

| Step | State | Attempts | Reason |
| --- | --- | ---: | --- |
| A1_initial_integrity | DONE | 6 |  |
| A2_committed_plan | DONE | 1 |  |
| A3_raw_extraction | DONE | 2 |  |
| A3_integrity_after_raw | DONE | 2 |  |
| A3_A6_recomputation | DONE | 2 |  |
| A7_hill_climb | DONE | 2 |  |
| A7_integrity_after_raw | DONE | 1 |  |
| A8_probe_information | DONE | 3 |  |
| A9_figures | DONE | 3 |  |
| A11_references | DONE | 1 |  |
| A12_supplement | DONE | 3 |  |
| A10_number_ledger | DONE | 3 |  |
| A13_verify | DONE | 3 |  |
| B1_plan | DONE | 3 |  |
| B2_simulator_tests | DONE | 3 |  |
| B3_pilot | DONE | 2 |  |
| B4_fixed_controller_runs | DONE | 2 |  |
| B5_followup_analysis | DONE | 2 |  |
| final_integrity | DONE | 5 |  |

[Machine-readable step state](../state/steps.json).

## Absolute lock and probe gains

**EXPLORATORY-RETROSPECTIVE.** Sealed frozen evaluations, equally weighted within each condition set.

| Set at ±1,000 Hz | PPO centered | PPO dither | Bayesian centered | Bayesian dither | PPO gain (pp) | Bayesian gain (pp) | Bayesian gain − PPO gain (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| one factor (34) | 56.58% | 77.16% | 51.52% | 81.22% | +20.58 | +29.70 | +9.12 pp (+6.75 to +11.25) · 10/10 positive model-seed contrasts |
| joint (25) | 36.87% | 55.10% | 41.15% | 63.64% | +18.23 | +22.50 | +4.27 pp (+1.17 to +7.27) · 7/10 positive model-seed contrasts |

The intervals hold the stress set fixed. PPO model-seed uncertainty is distinct from the nominal Bayesian tracker's episode-level uncertainty. PPO training used simulator-state information in its reward. Within matched conditions the sensing comparisons use equal simulated shots per control step.

Matched archived tables differed by at most 9.14824e-14 pp for absolute and relative panel means and 1.93179e-12 pp for cell comparisons. 0 matched mean deviations exceeded 0.01 pp. Earlier headline summaries rounded some contrasts to one decimal place. [Reconciliation](../tables/reconciliation.csv)

47 matched percentile endpoints differed by over 0.01 pp, with a maximum absolute difference of 0.172 pp. This run uses independent model-seed and fixed-episode pseudorandom streams. [Bootstrap endpoint comparison](../tables/bootstrap_reconciliation.csv)

## Shared settings

Centered Rabi gave +1.25 pp (-1.04 to +3.48) in the one-factor panel and +1.25 pp (-1.04 to +3.48) in the joint panel across 9 shared physical settings on the same 100-episode prefix. After excluding every mapped label, centered Rabi gave +4.68 pp (+2.67 to +6.52) across 19 one-factor settings and -7.38 pp (-9.57 to -5.34) across 16 joint settings. The sign reversal survived removing the shared settings. The shared-setting analysis reuses evaluation episodes and trained policies. It cannot serve as an independent replication or isolate a stressor interaction. [Shared-setting results](../tables/shared_settings.csv)

The archived shared-setting point estimate was +1.25 pp with an interval of -1.04 to +3.46 pp. The recomputed upper bound moved by +0.023 pp.

## Tolerance and cell spread

Lock was recomputed at 500, 1000, 2000, 3333, 5000 Hz half-widths. Complete step-error arrays were present for 0 of 1,298 runs under the archive checks. Full per-step distributions across all arms are unavailable. The retained widths and selected archive examples do not establish distribution dominance. [Absolute lock and contrast intervals](../tables/lock_results.csv)

**EXPLORATORY-RETROSPECTIVE.** Cell gaps in pp at the primary width.

| Set | Probe | Minimum (cell) | Q1 | Median | Q3 | Maximum (cell) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| one_factor | rabi | -38.72 (ofat_action_delay_1) | -3.13 | +10.98 | +12.55 | +26.78 (ofat_drift_kind_sinusoid) |
| one_factor | dither | -50.37 (ofat_omega_10000) | -5.42 | -5.06 | -3.74 | +41.52 (ofat_omega_2500) |
| joint | rabi | -33.56 (g2_sigmaRO_0_4) | -15.40 | -7.47 | -0.67 | +22.78 (g2_sigmaRO_0_1) |
| joint | dither | -17.36 (g2_sigmaRO_3_4) | -12.78 | -6.78 | -5.07 | -1.07 (g2_sigmaRO_0_0) |

## Archived hill-climbing context

At ±1,000 Hz, PPO minus hill climb was +11.06 pp across the 6 joint cells selected because PPO beat the nominal Bayesian tracker and +1.52 pp across all 25 joint cells. PPO minus the nominal Bayesian tracker was -4.28 pp across all cells. Within the selected cells, the descriptive mean difference in episode p95 absolute error was -105.9 Hz for PPO minus hill climb. The selected subset does not support a mechanism claim. [All joint cells](../tables/hill_cells.csv)

For those 6 selected cells, PPO minus the nominal Bayesian tracker's episode p95 absolute error was -403.4 Hz. This identifies the comparator for the earlier p95 result. [Selected-cell p95 comparisons](../tables/hill_selected_p95.csv)

## Local Fisher information

At zero error, centered Rabi gives 0.00000 kHz⁻² per shot. A fixed +2500 Hz flank and two-point dither both give 0.13727 kHz⁻² per shot under the nominal parameters. Dither uses 512 shots per labelled flank out of 1,024 total. The local calculation describes the measurement geometry around zero error. [Source table](../tables/probe_information.csv)

## Main displays

### Probe comparison

[double PDF](../figures/figure1_probe_comparison_double.pdf) · [double PNG](../figures/figure1_probe_comparison_double.png) · [single PDF](../figures/figure1_probe_comparison_single.pdf) · [single PNG](../figures/figure1_probe_comparison_single.png)

**EXPLORATORY-RETROSPECTIVE.** At ±1,000 Hz across 34 one-factor labels, mean lock increased from 56.58% to 77.16% for frozen PPO and from 51.52% to 81.22% for the nominal Bayesian tracker. The nominal Bayesian tracker gain minus PPO gain was +9.12 pp (+6.75 to +11.25). Bars are pointwise 95% bootstrap intervals and the gray band marks ±1 pp. Within each matched condition, the probes use equal simulated shots per control step. The evaluations are frozen and the cross-probe summary is retrospective.

### Joint grid

[double PDF](../figures/figure2_joint_grid_double.pdf) · [double PNG](../figures/figure2_joint_grid_double.png) · [single PDF](../figures/figure2_joint_grid_single.pdf) · [single PNG](../figures/figure2_joint_grid_single.png)

**EXPLORATORY-RETROSPECTIVE.** Cell values show PPO minus the nominal Bayesian tracker in pp at ±1,000 Hz. Joint means were -4.28 pp (-6.47 to -2.19) for centered Rabi and -8.55 pp (-10.56 to -6.70) for dither. Across 9 common settings on the same 100-episode prefix the centered-Rabi difference was +1.25 pp (-1.04 to +3.48) in each panel. Outside the overlap it was +4.68 pp (+2.67 to +6.52) on 19 one-factor settings and -7.38 pp (-9.57 to -5.34) on 16 joint settings. This analysis reuses episodes and policies. It provides neither independent replication nor an isolated stressor interaction estimate. The shared color scale saturates beyond ±20 pp.

### Lock tolerance

[double PDF](../figures/figure3_lock_tolerance_double.pdf) · [double PNG](../figures/figure3_lock_tolerance_double.png) · [single PDF](../figures/figure3_lock_tolerance_single.pdf) · [single PNG](../figures/figure3_lock_tolerance_single.png)

**EXPLORATORY-RETROSPECTIVE.** Absolute post-burn-in lock at the 5 retained half-widths (0.5, 1, 2, 3.333, 5 kHz) with pointwise 95% bootstrap intervals. PPO intervals vary model seeds and the nominal Bayesian tracker intervals vary episodes. The one-factor centered-Rabi gap was +5.06 pp (+2.87 to +6.99) at 1 kHz and -0.74 pp (-2.52 to +0.70) at 2 kHz. Point offsets are for legibility. Only selected full step-error traces are retained, so the sampled widths support no distribution dominance claim.

### Probe response

[double PDF](../figures/figure4_probe_response_double.pdf) · [double PNG](../figures/figure4_probe_response_double.png) · [single PDF](../figures/figure4_probe_response_single.pdf) · [single PNG](../figures/figure4_probe_response_single.png)

**EXPLORATORY-RETROSPECTIVE.** The fixed flank is at +2.5 kHz relative to the commanded frequency. Dither allocates 512 of 1,024 shots to each labelled channel. At zero tracking error, information per shot is 0.00000, 0.13727, and 0.13727 kHz⁻² for centered Rabi, the fixed flank, and dither, respectively. The gray band marks ±1 kHz. The curves describe nominal measurement geometry.


## Supplement and citation checks

- [Supplement evidence map](SUPPLEMENT_MAP.md)
- [Related-work claim checks](RELATED_WORK_CHECK.md)
- 12 reference records reviewed. 12 were verified. [Publisher and preprint records](../tables/references_check.csv)

## Fixed-flank follow-up

**PRESPECIFIED-FOLLOWUP.** The equal-setting paired dither-minus-flank contrast at ±1,000 Hz was +21.80 pp (+21.59 to +22.02, 95% interval; 1,000 episodes per arm and setting). The prespecified reading was **dither leads**. The result applies to the three tested settings and the nominal Bayesian tracker. PPO behavior and hardware performance remain outside that inference. [All contrasts](../tables/flank_followup.csv) · [Figure](../figures/flank_followup.pdf) · [Plan](FLANK_PLAN.md)

## Manuscript claim boundaries

### May state

- Describe observed absolute lock changes, controller ordering, and conditional sampling uncertainty using the verified sealed-data tables.
- Describe sensitivity to the tested lock tolerances and to the choice of averaged settings. Identify the fixed baselines as the configured PID and the nominal Bayesian tracker.
- Use the phrase “equal simulated shots per control step.” State that PPO training used simulator-state information in its reward.

### Must not state

- Probe dominance, a drift-limited ceiling or headroom result, a variance-share decomposition, or a PPO mechanism.
- Equal acquisition time, hardware performance, or quantum advantage on the basis of this package.
- Independent replication from the shared settings, an isolated stressor interaction, or distribution dominance from the retained widths.

## Limitations

The retired and historical LC and QACT materials are excluded from substantive claims. Condition panels and policies are fixed and seeds are reused across related figures. Episode intervals for fixed controllers are conditional on their archived configurations. Main display contrasts are retrospective. The sensing response calculation and any fixed-flank result apply to the nominal surrogate configuration and selected setting rules.

[Conservative analysis decisions](DECISIONS.md) · [Number ledger](../numbers.tex) · [Backup verification](../logs/backup_verification.json)
