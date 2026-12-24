# Revised preregistration amendment 2

**EXPLORATORY/POST-HOC** relative to the frozen study. This dated revision lives separately from the sealed first Amendment 2 and from Amendments 1, 3 and 4. The numerical plan is bound by `expansion_plan.sha256`. Existing outcomes and the original deadline stay fixed. This document records the changes from Amendment 1 for the remaining work.

## A. Aer fidelity

A1 retains the original detuning grid, shot budget, repeat count, analysis and separate timing namespace. A2 increases the episode budget from 200 to **400 episodes per cell**. The checkpoints, model labels, controllers, nominal comparison condition, burn-in, horizons, seed base, matched drift protocol, primary lock margin and Holm family are unchanged. The prelaunch budget uses the slowest measured Aer batch for each probe, scales those 200-repeat batches to the new budget, and charges the full reset-plus-step horizon. The existing **24-hour A Aer cap** applies to the combined recorded A/A1 timing and A2 work. No A2 cell may start when its forecast would exhaust that allowance. Controller intervals remain conditional on the fixed controller.

## C. Aligned transfer

The experiment retains the Amendment 1 checkpoints, normalizer pairings, environments, four shot budgets, two feature orders, model labels, seed base and statistical rules. The hold from Amendment 4 is waived. The existing C cell resumes at below-normal priority, with one evaluation cell and one training lane at most. The watchdog uses the multiple measured instances of the unchanged B process mode and measured C footprints. Suspend evaluations when they threaten a reserve or prevent B training from starting. Continue to honour the existing headroom and temperature checks.

## B. Gradient factorial

Retain the original SB3 SubprocVecEnv parent, all sixteen training workers, one evaluation worker, the frozen worker NumPy streams, PPO parameters, requested step budget, validation rule and normalizer. In commit `d1064ea`, the B process path uses the pinned SB3 worker pipe loop and skips the unused child algorithm imports while retaining the frozen Gymnasium interfaces. Both arms passed matching-seed tests across 2,000 steps. Observations, rewards, dones and normalization statistics agreed bit for bit. Worker USS changed from roughly 256 MB to 25 MB. Full timing and memory measurements are in `logs/B_lean_worker_test.json` and `logs/B_measured_admission.json`. The in-process alternative failed and was excluded.

The fresh B re-evaluation retains both regimes, all four arms, all archived model labels and the same evaluation base and episode budget. For each completed cell, rederive MAE, lock fraction, action variance and the static policy guard from the stored full trajectories. Check episode lengths, finite values and trace padding, and report drift without a control response. Publish per-label guard and trajectory classifications immediately, then an arm-level 2×2 table as soon as the four arms are complete. The model-label pairing, primary effect definitions, intervals, and six-comparison family from Amendment 1 remain in force.

## D. Fixed-seed retrain

Expand D from dither/plain model seeds 101–105 to **dither/plain, Rabi/plain and Ramsey IQ/plain, each at model seeds 101–110**. Use each probe's frozen training configuration, original requested step budget, learning rate, worker count, rollout and batch parameters, checkpoint selection and validation normalization. Enable only the existing opt-in advancing reset and the registered training namespace. The corresponding frozen checkpoints and normalizers must pass the inventory and integrity gate. The frozen and advancing partners share the same evaluation seed base and episode index order per probe. The dither namespace is retained and the newly added Rabi and Ramsey namespaces are separate. `paperfix/expansion_plan.json` records these values.

Retain the original nominal and applicable OFAT episode counts. P1 uses the separate nominal condition. P2 pools the frozen probe-applicable OFAT membership with nominal excluded. Dither and Rabi use 34 cells and Ramsey uses 40. Do not compare raw P2 aggregates across probes as a matched comparison. Within each probe, compute advancing-minus-frozen paired model-seed effects, bootstrap intervals and standardized paired effect sizes. Use an exact two-sided sign-flip sensitivity test conditional on exchangeability of the matched seed differences under the null. The primary Holm family is exactly the three probe-level P2 lock-fraction contrasts. Missing or incomplete pairs stay visible and retain their family slots. P1, trajectory and static metrics are descriptive. Claim improvement only with a positive paired interval, a favorable Holm-adjusted test, favorable MAE and static checks, and the full registered comparison.

## Sequence and cutoffs

Continue C and B training where overlap is measured and safe, finish the priority C and B work, then A2, then D. D proceeds in strict probe priority order, dither, Rabi, Ramsey. The scheduler retains partial D condition results and checks the launch cutoff between conditions. Start no new work after T0+108 hours. Work that cannot complete under the unchanged cutoff rules is marked INCOMPLETE, retaining all evidence and checkpoints. No circuit, firmware, hardware or HIL work is part of this amendment.
