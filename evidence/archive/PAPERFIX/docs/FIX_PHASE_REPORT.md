# Fix phase report

**Final closeout. Simulation-only.** Tier 1 is the frozen study. Tier 2 is exploratory relative to that study. The existing closing verdict is **MATCH** for the protected trees, sealed raw files, repos, worktrees, audit folder and relocated ZIP. The C:\Projects repository remains at 12f44fd with the two expected modified files. The final session performed read-only analysis of retained experiment data and ran the three deferred infrastructure jobs once each. Training, evaluation and the closing scan were already complete.

| Tier 2 item | Completed registered jobs | Analysis coverage |
| --- | ---: | --- |
| A | 57 | 3 timing probes, 33 A1 grid jobs and 21 A2 closed-loop cells |
| B | 50 | 10 reward-OFF trainings and 40 re-evaluation cells across all four arms and both drift regimes |
| C | 80 | Two environments × four shot budgets × two checkpoints × five model seeds |
| D | 90 | 30 trainings and 60 model evaluations, yielding 2,220 retained condition files |

The independent script recomputed the measurement and paired summaries from the raw counts or trajectories, checked the archive SHA-256 against cell metadata, and compared headline values and their model-level summaries against the published CSVs. It matched A1, A2, B and D and matched C apart from one exact p-value corrected below. Best seed is a descriptive extremum. Seed means and CIs treat each retained seed or matched label equally. Pooled values describe the retained episodes. Equal episode budgets make the pooled and seed means coincide for the displayed balanced arms. Fixed-controller intervals condition on the controller and resample paired episodes. [Independent script](../code/tools/final_independent_check.py) · [Tier 2 results master](../tables/results_master_tier2.csv) · [Job ledger](../data_new/tier2_final_jobs.csv)

## Tier 1 repairs and evidence

- The raw index verified 14,642 evaluation sidecars and archives, reconciled 1,820 raw-only keys and identified 822 collision groups and one legacy validation pair without a backing raw pair. The 286 historical CLI-Aer results used surrogate configurations. Exact historical executable attribution remains open. [Index summary](../db_new/index_summary.json)
- T2 agrees with the independent audit for all nine configurations. The frozen endpoint uses 34 Rabi, 34 dither and 40 Ramsey OFAT cells, excluding the nominal cell. The 34-cell sensitivity removes Ramsey T2 sweeps and retains the different probe-specific omega and tau sweeps. FB/T4 uses nominal evaluation. FC/T5 reports E4 sample SD 0.10993 at one million nominal steps. T6 reports the stressed RB factorial. [T2 audit](../tables/T2_audit_comparison.csv) · [T2 data](../tables/T2_Z1_P1P2_per_config.csv) · [Captions](../figures/CAPTIONS.md)
- The archived plain-model dither-minus-Rabi P2 contrast was +0.2058 [0.1850, 0.2305] in lock fraction. Matched dither PPO trails the fixed PID by 0.0565 and fixed Bayes by 0.0406 in the same endpoint. Controller intervals are conditional on the retained PPO policies. Cross-probe dither–Ramsey comparisons depend on probe-specific OFAT membership. [Tier 1 contrasts](../tables/T1_Z1_contrasts.csv) · [OFAT footnotes](../tables/T1_Z1_contrasts.FOOTNOTES.md)
- TR-1 −0.31363 [−0.36160, −0.26408], TR-2 +0.14461 [0.11659, 0.17262] and TR-4 +0.15823 [0.05940, 0.24047] use paired model-seed bootstrap intervals and separately reported independent-sample Mann–Whitney tests. Their Holm p-values are 0.03968, 0.03968 and 0.04762. SENS-2R is descriptive, +0.12976 [0.09162, 0.17030]. TR-3 and TR-5 remain pending. [Transfer table](../tables/T3_Z2A_transfer.csv)
- The archived V4 Gaussian verification shows 2,153 Hz seed-mean MAE across five models and 85.22% near-amplitude steps. The best MAE seed was 3 at 1,543 Hz. The verification table gives model-level CIs and pooled estimates. The retained PID JSON supports historical point estimates, and incomplete historical QACT episodes prevent exact replay of the full historical endpoint. [Classical verification](../tables/classical_verification.csv) · [PID record](../tables/PID_archived_summary.md)
- The sealed arrays give 1,454,356 failures in 3,259,500 episodes. The taxonomy classified 78,105 failures from captured traces, a 5.37% capture rate [5.33%, 5.41%] with a descriptive Wilson interval. The categories and action diagnostics describe that captured subset. [Taxonomy totals](../tables/taxonomy_totals.csv)

## A1 and A2 · Genuine Aer fidelity

A1 compared 11 nominal detunings per probe with 200 repeats per grid job. Total shot budget was 1,024 per probe measurement, split across channels for dither and Ramsey IQ. All 55 channel-level mean-difference intervals fell within ±0.02 count fraction. The largest absolute Aer-minus-surrogate mean difference was 0.003672. Empirical variance ratios ranged from 0.785 to 1.328. No distribution test rejected after Holm correction. The mean-equivalence margins carry the agreement claim. [A1 table](../tables/tier2_A1_fidelity.csv)

A2 compared 400 matched-drift nominal episodes per cell. All three PPO groups, with five seeds each, had paired Aer-minus-surrogate lock intervals wholly inside ±0.05. The six fixed-controller comparisons also fell inside the margin, conditional on the tested controllers. The unrounded values and individual policy intervals are in the tables. [A2 paired results](../tables/tier2_A2_paired.csv) · [Conditional intervals](../tables/tier2_A2_conditional_episode_intervals.csv)

| Probe | Aer minus surrogate lock [95% CI] | Best Aer / surrogate seed and lock | Aer model mean [95% CI] | Surrogate model mean [95% CI] | Pooled Aer / surrogate, 2,000 episodes each |
| --- | --- | --- | --- | --- | --- |
| Rabi | −0.001275 [−0.003081, 0.000786] | 101 0.7348 / 101 0.7348 | 0.7007 [0.6783, 0.7227] | 0.7019 [0.6800, 0.7212] | 0.7007 / 0.7019 |
| Dither | +0.000511 [−0.000056, 0.001244] | 104 0.9276 / 104 0.9276 | 0.9166 [0.9055, 0.9243] | 0.9161 [0.9050, 0.9240] | 0.9166 / 0.9161 |
| Ramsey IQ | +0.000064 [−0.000764, 0.000742] | 101 0.9242 / 101 0.9242 | 0.8600 [0.8335, 0.8931] | 0.8599 [0.8331, 0.8934] | 0.8600 / 0.8599 |

A1 and A2 show agreement between surrogate and Aer at the measurement and closed-loop levels for these probes. They validate the implementation under the tested simulation assumptions. The underlying physics and hardware response remain unvalidated. A2 ran at the registered nominal condition and retained the 400-episode budget. Genuine Aer beyond these cells remains future work.

## B · Observation gradient × reward gradient

All 40 cells passed the trace and static-guard check across 40,000 episodes and 8,000,000 steps. Shared drift prefixes matched across the evaluation arms, and no episode was flagged static or showed changing drift with a stationary control frequency. All arms and labels are retained. [Trajectory checks](../tables/tier2_B_trajectory_checks.csv) · [2×2 arm summaries](../tables/tier2_B_2x2.csv)

Observation effect is MAE with observation gradient ON minus MAE with it OFF at a fixed reward setting. A negative value favors observation gradient ON. Interaction is the observation effect under reward-gradient ON **minus** the effect under reward-gradient OFF. Positive interaction means the observation gradient is less favorable under reward-gradient ON. Intervals below bootstrap the five paired directory labels. Their underlying archived training RNG seeds are unrecoverable, limiting the analysis to descriptive comparisons without an exact model-pair test.

| Regime | Observation effect, reward ON | Observation effect, reward OFF | Interaction |
| --- | --- | --- | --- |
| Gaussian | +53.95 Hz [22.10, 85.80] | −131.29 Hz [−265.46, 12.66] | +185.24 Hz [58.53, 299.27] |
| OU | +25.38 Hz [−113.10, 208.87] | −203.47 Hz [−451.73, 100.92] | +228.85 Hz [−96.58, 520.06] |

The Gaussian interaction is the only one of the six registered factorial-effect intervals excluding zero. The simple effects are follow-up descriptions. The OU interaction and both marginal effects in each regime are unresolved. [Factorial results](../tables/tier2_B_factorial.csv) · [Simple effects with per-label estimates](../tables/final_B_simple_effects.csv)

| Regime | Observation / reward | Best MAE label (Hz) | Seed mean MAE [95% CI], Hz | Pooled MAE, 5,000 episodes |
| --- | --- | --- | --- | --- |
| Gaussian | ON / ON | 2 (3,733) | 3,901 [3,812, 3,989] | 3,901 |
| Gaussian | ON / OFF | 4 (3,659) | 3,798 [3,696, 3,906] | 3,798 |
| Gaussian | OFF / ON | 2 (3,651) | 3,847 [3,726, 3,949] | 3,847 |
| Gaussian | OFF / OFF | 4 (3,712) | 3,929 [3,799, 4,057] | 3,929 |
| OU | ON / ON | 2 (1,195) | 1,416 [1,244, 1,589] | 1,416 |
| OU | ON / OFF | 1 (1,141) | 1,305 [1,154, 1,515] | 1,305 |
| OU | OFF / ON | 2 (1,213) | 1,391 [1,231, 1,558] | 1,391 |
| OU | OFF / OFF | 4 (1,246) | 1,509 [1,330, 1,687] | 1,509 |

## C · Environment-fixed transfer

The V2 identity control reproduced zero differences in all eight configurations. In V3, mean MAE fell in every configuration and mean lock increased by 0.0838 to 0.1046. The paired MAE intervals all cross zero and static fractions were unchanged. No configuration passed the joint improvement rule. The five seed pairs give a minimum attainable two-sided exact sign-flip p-value of 2/2⁵ = **0.0625**. Significance at 0.05 is unreachable by design, even before Holm adjustment. At 16,384 shots for the final checkpoint, the published 0.375 omitted two floating-point ties. The independent tie-safe result is **0.4375**, with Holm p still 1.0. The corrected table governs the paper. [Corrected paired table](../tables/final_C_paired.csv)

Each V3 cell below gives aligned minus original MAE in Hz / lock fraction by seed. Negative MAE and positive lock favor alignment. Original and aligned results, including static fractions, are in the per-seed table. [V3 per-seed results](../tables/final_C_V3_per_seed.csv)

| Shots | Checkpoint | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 256 | Best | −16788 / +0.186 | −9104 / +0.191 | +75 / −0.083 | +1402 / +0.015 | −1227 / +0.125 |
| 256 | Final | −15797 / +0.198 | −2057 / +0.178 | +1788 / −0.052 | +1142 / +0.089 | −1232 / +0.092 |
| 1,024 | Best | −16750 / +0.187 | −9408 / +0.190 | +489 / −0.090 | +1628 / +0.021 | −879 / +0.123 |
| 1,024 | Final | −15628 / +0.199 | −1877 / +0.178 | +1607 / −0.057 | +1090 / +0.095 | −1153 / +0.093 |
| 4,096 | Best | −16789 / +0.189 | −9909 / +0.188 | +451 / −0.094 | +1505 / +0.012 | −1005 / +0.124 |
| 4,096 | Final | −15505 / +0.204 | −1824 / +0.180 | +1493 / −0.041 | +1134 / +0.086 | −1217 / +0.093 |
| 16,384 | Best | −16796 / +0.188 | −10018 / +0.187 | +323 / −0.094 | +1500 / +0.013 | −1007 / +0.124 |
| 16,384 | Final | −15736 / +0.200 | −1762 / +0.185 | +1459 / −0.040 | +1233 / +0.079 | −1368 / +0.098 |

At 1,024 shots the V3 best-checkpoint original MAE averaged 9,775 Hz [4,140, 16,423], best seed 3 at 3,051 Hz. Aligned MAE averaged 4,791 Hz [4,676, 4,907], best seed 1 at 4,611 Hz. The paired MAE contrast was −4,984 Hz [−11,612, 671], and lock rose from 0.0915 to 0.1776. For final checkpoints, original MAE averaged 7,838 Hz [3,723, 14,234], best seed 2 at 2,883 Hz. Aligned MAE averaged 4,646 Hz [4,548, 4,743], best seed 2 at 4,490 Hz. The paired contrast was −3,192 Hz [−9,534, 848], and lock rose from 0.0879 to 0.1895. Each displayed arm-mean equals its 1,000-episode pool at rounding. The master table gives all budgets, both metrics, best seeds and pooled values. One hundred periodic checkpoint candidates lacked their own identifiable normalizer pair. The retained historical best checkpoint uses later normalization statistics. Complete matched historical before/after episodes are unavailable. [Tier 2 results master](../tables/results_master_tier2.csv) · [Checkpoint inventory](../data_new/C_checkpoint_inventory.csv)

## D · Advancing-seed retraining

Every D model and condition passed the trace consistency check over 708,000 episodes and 141,600,000 steps. The guard flagged 176 episodes across 14 cells, all dither and all with drifting resonance and stationary control frequency. Archived seed 103 accounts for 73, and advancing seeds 102, 105 and 106 account for 38, 45 and 20. No Rabi or Ramsey IQ episode triggered the guard. The flags identify condition-specific degenerate episodes, with no model flagged across every condition. [Per-model and condition checks](../tables/final_D_trajectory_checks.csv)

| Probe | Archived best seed (P2 lock) | Archived mean [95% CI] | Advancing best seed (P2 lock) | Advancing mean [95% CI] | Advancing minus archived [95% CI] | Holm p |
| --- | --- | --- | --- | --- | --- | ---: |
| Dither | 101 (0.8087) | 0.7721 [0.7561, 0.7869] | 107 (0.8120) | 0.7584 [0.6863, 0.8006] | −0.0137 [−0.0910, 0.0371] | 0.9414 |
| Rabi | 101 (0.6171) | 0.5662 [0.5432, 0.5857] | 104 (0.5674) | 0.5196 [0.4912, 0.5429] | −0.0466 [−0.0735, −0.0194] | 0.0410 |
| Ramsey IQ | 106 (0.8110) | 0.7508 [0.7329, 0.7703] | 103 (0.7993) | 0.7325 [0.6927, 0.7661] | −0.0183 [−0.0609, 0.0220] | 0.9141 |

The pooled P2 locks equal the displayed arm means at rounding with 102,000 episodes per arm for dither and Rabi, and 120,000 for Ramsey IQ. The three P2 MAE changes were +205, +55 and +118 Hz respectively. None met the registered improvement rule. P1 is descriptive. [D paired results](../tables/tier2_D_paired.csv)

**Dither over Rabi survives retraining.** The re-evaluation uses ten matched model seeds and the same 34 OFAT condition labels for dither and Rabi, with the probes' respective sensing configurations. In P2, the dither-minus-Rabi mean was **+0.2059 [0.1847, 0.2304]** for archived models and **+0.2388 [0.1891, 0.2698]** for advancing-seed models. Nominal P1 gives **+0.2150 [0.1879, 0.2481]** and **+0.2581 [0.2043, 0.2949]** respectively. The paired seed bootstrap excludes zero in both arms at both endpoints and all ten seed differences are positive in each. This is an exploratory retention check of the frozen finding in the tested simulator. [Paired contrasts and per-seed differences](../tables/final_D_dither_minus_rabi.csv)

**Dither seed 102.** Nominal lock fell from 0.8923 to 0.5559 (−0.3363), with MAE rising from 494 to 1,026 Hz. P2 lock fell from 0.7825 to 0.4552 (−0.3274), with MAE rising from 1,468 to 2,806 Hz. Both nominal traces pass the static guard for all 1,000 episodes and share identical drift. The retrained policy moves actively and uses actions with magnitude at least 0.99 on 42.84% of post-burn-in nominal steps versus 0% for archived. Median per-episode action variance is 0.5525 versus 0.0174, and ±2 kHz occupancy falls from 99.81% to 87.22%. It also has 38 no-response episodes across four stressed cells (action delay 3, drift sigma 2,000 and 4,000, and omega 2,500). The nominal loss is consistent with the observed high-amplitude control and broader tracking errors. The trajectory and logs do not identify why training produced that policy. The selected checkpoint's validation lock was 0.5269 at 1.1M steps versus 0.8224 at 1.8M archived. [Seed 102 raw traces and source index](PAPER_EVIDENCE_INDEX.md) · [Trajectory diagnostics](../logs/final_independent_D.json)

**Rabi is worse under the observed advancing-seed protocol.** P2 lock loses 4.66 percentage points [−7.35, −1.94], and P1 loses 5.65 points [−8.90, −2.41]. The decline is already visible on the training validation logs. Nine of ten advancing runs have a lower best validation lock than their archived partners. The mean selected validation score fell from 0.6078 to 0.5623, and the mean at the final validation declined from 0.5418 to 0.5166. Both groups used the same two-million-step budget and 20 validations at 100,000-step intervals. The callback evaluates the current policy on the fixed four-condition validation set at seed base 500000 and saves the first strict best mean ±1 kHz lock score together with its normalizer. The model ZIP timesteps match the selected logged steps. Archived checkpoints were selected at 1.1–2.0M and advancing checkpoints at 0.8–1.8M. The logs support weaker achieved validation performance and exclude early termination or final-checkpoint substitution as explanations. They do not identify the learning mechanism behind the decline or establish how other checkpoint-selection rules would have performed. [Checkpoint audit](../tables/final_D_checkpoint_selection.csv) · [Selection callback](../code/qstudy/train_ppo.py)

## Throttling, checks and exclusions

The watchdog logged six suspensions and six resumes. Five suspensions were RAM-triggered (one C cell, one A2 cell, Rabi seed 105 twice and Rabi seed 107 once). One was triggered by the VRAM reserve (Ramsey IQ seed 101). Of 1,546 host samples, 27 fell below 1.5 GB RAM reserve and zero fell below the 10 GB disk reserve. The policy also reserved three of 16 cores and 1,536 MiB VRAM, with an 83 °C ceiling. The C-first projection stayed inside the T0+60h threshold. The 15-minute first-B condition was waived after B's first run completed in 619 seconds. The measurement-only launch trial and the rejected in-process B path contributed no outcomes. Lean worker routes passed archived bit-identical parity, both B arms and all six D cases. The A Aer engine accounted for roughly 0.93 hours across timing, A1 and A2, within the 24-hour cap. No registered outcome cell was cut or left incomplete. [Watchdog events](../logs/watchdog.log) · [Resources](../logs/resources.csv) · [Decisions](DECISIONS.md)

All nine perturbation and agreement tests passed in the one deferred generator run. Its whole-tree path lint initially failed on the relocated ZIP path in the scanner. The scanner now reads that path from the authorization record. A targeted rerun passed the lint and ZIP unit tests without executing a scan. The result-literal checks found no hardcoded result values in the covered generators, including the Tier 2 analysis and independent script. The deferred provenance checker flagged eight workspace-local operational records with stale digests or inputs. It verified 5,272 of 5,280 outputs. The legacy report job succeeded in scratch. [Test report](TEST_REPORT.md) · [Job reconciliation](JOB_RECONCILIATION.md) · [Paper evidence index](PAPER_EVIDENCE_INDEX.md)

The recorded ZIP SHA-256 is 429b43115d622996bcaadb708d346d04b1e1d6f7dd2c90a90aa514869124ec55. The user confirmed matching full-file hashes before removing the C: copy. The pre-start manifest stored a sampled digest, and the authorized D: full-file digest is the retained reference. [Closing tree verdict](../logs/integrity_final.json) · [Git verdict](../logs/integrity_final_git.json) · [ZIP verdict](../logs/integrity_final_zip.json)

## Claims register

| Paper claim | Disposition | Evidence and wording |
| --- | --- | --- |
| The study uses documented surrogate and hybrid simulation protocols. | SUPPORTED | Report engine configuration and budget per endpoint. |
| Frozen plain dither locks more than frozen plain Rabi. | SUPPORTED | C-1 on the common 34 OFAT labels. |
| Dither leads Rabi after advancing-seed retraining. | SUPPORTED | Exploratory D comparison on the matched seeds and tested condition labels. |
| Dither outranks Ramsey across a common stress distribution. | SOFTENED | Report the probe-specific endpoints and the unequal OFAT membership. |
| PPO generally outperforms classical controllers. | DROPPED | Fixed PID and Bayes exceed dither PPO in its matched OFAT panel. |
| Frozen nominal/stressed transfer and sample-efficiency contrasts characterize those protocols. | SUPPORTED | Preserve nominal and stressed endpoints, checkpoint types and unresolved TR-3/TR-5. |
| Historical CLI-Aer results establish genuine Aer behavior. | DROPPED | The historical results used surrogate configurations. |
| A1 establishes count-mean agreement within the registered nominal margin. | SUPPORTED | All 55 channel comparisons pass. |
| A2 establishes nominal closed-loop lock agreement within the registered margin. | SUPPORTED | Three PPO probe groups pass. Controller intervals are conditional. |
| Aer agreement validates the simulated physics. | DROPPED | A1 and A2 validate the implementation for the tested probes. |
| Observation gradient causally interacts with the reward bonus. | SOFTENED | Gaussian contrast is descriptive. Training seed identities are missing. |
| V3 feature alignment improves transfer under the registered rule. | DROPPED | Mixed seed effects, intervals crossing zero and a five-pair exact-test floor. |
| V3 alignment yields favorable means in the tested settings. | SOFTENED | Report all seeds, metrics and decision criteria together. |
| Advancing reset streams improve stressed lock. | DROPPED | No probe passed the P2 improvement rule. |
| Advancing-seed Rabi tracks worse in this retrain. | SUPPORTED | Paired P2 loss and weaker best validation. The training mechanism remains open. |
| Failure categories estimate population prevalence. | DROPPED | Complete lock arrays support incidence. Selected traces support descriptive categories. |
| The method establishes quantum or general learning advantage. | DROPPED | The evidence compares particular simulated policies and protocols. |
| The system is deployable on a circuit, firmware or hardware. | DROPPED | No deployment or hardware validation. |
| All historical endpoints can be replayed exactly. | DROPPED | Historical executable variants and complete QACT episodes remain unavailable. |
| The code and evidence of the retained paper artifacts can be traced. | SUPPORTED | Use the final evidence index, closing verdicts and documented provenance exceptions. |

## Paper readiness

| Section | Verdict | Evidence requirement |
| --- | --- | --- |
| Introduction and discussion | Ready with limited scope | Describe a simulation study. Broad novelty or advantage requires evidence outside this package. |
| Methods | Ready | Disclose routes, controls, seeds, shot and episode budgets, archive pairing limits and exploratory status. |
| Frozen core results | Ready | Use indexed corrected Tier 1 tables, the actual OFAT memberships and the transfer endpoint labels. |
| A fidelity | Ready as exploratory implementation validation | Include the margins, nominal conditions, phase-specific sample sizes and simulator scope. |
| B factorial | Ready as descriptive | Include both regimes, simple effects, archived labels and absence of a defensible exact model-pair test. |
| C transfer | Ready as mixed evidence | Use corrected p, the per-seed table and the five-pair floor. Exclude an improvement claim. |
| D retraining | Ready as exploratory | Include both D contrasts and the Dither 102 exceptions. State the limits of which training mechanisms can be isolated. |
| Taxonomy and reproducibility | Ready with qualifications | Give capture coverage and the limits of historical replay, plus the provenance exceptions. |
| Deployment and physics validation | Future work | Circuit and hardware deployment, detector settling versus the firmware wait, genuine Aer at scale and measurement of the Ramsey aliasing range remain open. |

The watchdog and launcher exited with the ledger terminal. Outstanding issues are the eight historical workspace provenance exceptions, incomplete historical QACT coverage, the unsupported C periodic normalizer pairings and the pending Tier 1 transfer comparisons. [Shutdown record](DECISIONS.md)

