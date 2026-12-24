# Pre-registration (written before any RL result of the study existed)
Study: tracking a drifting qubit frequency with RL, PID and Bayesian filtering in a simulated quantum environment.
## Definitions
- Error e_t = true offset - control offset at probe time. Burn-in: first 20 of 200 steps are excluded. Lock fraction L(W) = mean over t>=20 of 1[|e_t|<=W].
- PRIMARY WIDTH W = 1000 Hz. Secondary: 500, 2000, 3333, 5000 Hz. Other metrics: rms, median |e|, 95th percentile |e|, lock-loss rate (>=20 consecutive steps with |e|>10000 Hz), mean reward.
- Oracle ceiling at nominal: L(1000)=0.954 (one-step drift sigma 500 Hz).
## Nominal condition
probe as named; drift gaussian sigma 500 Hz/step; shots 1024 total per step (split in two halves for two-circuit probes); Rabi frequency 5000 Hz; dither delta 2500 Hz; Ramsey tau 50 us; T2 200 us; readout error e01=e10=0.02; action scale
3000 Hz/step; action delay 0; DAC 12 bits; observation not quantised; horizon 200.
## Endpoints
P1 = L(1000) at the nominal condition (1000 sealed episodes). P2 = macro-average of L(1000) over all OFAT stress cells (300 sealed episodes each). Per-seed score = mean over episodes. Any other quantity is EXPLORATORY.
## Stress conditions
OFAT around nominal (one factor changed at a time): drift_kind {gaussian, ou, onef, telegraph, sinusoid}; drift_sigma {250, 500, 1000, 2000, 4000}; shots {64, 128, 256, 512, 1024, 4096, 16384}; readout error e01=e10 {0, 0.02, 0.05, 0.10, 0.20};
t2 (us) {25, 50, 100, 200, 800, inf}; action_delay {0,1,2,3}; dac_bits {6, 8, 10, 12, 16}; omega (Hz) {2500, 5000, 10000}; tau (us) {25, 50, 100}. Grids: shots x t2 (7 x 6) and drift_sigma x readout error (5 x 5), 100 episodes per cell.
Factors that do not apply to a probe (omega for Ramsey, tau for Rabi/dither) are skipped for that probe and excluded from its P2 average (documented).
## Seeds and splits
Training seeds: exploratory 0-4; confirmatory 100-109 (fresh). Tuning episodes seed base 100000; validation 500000; sealed 900000 (used once, after the freeze). Episode e uses drift RNG [base, e, 1] and measurement RNG [base, e, 2] for all methods (paired).
## Methods
RL: PPO (SB3), reward 1 - min(1,|e|/4000) - 0.01|a| (privileged training signal; the observation never contains the true frequency), net 2x128 tanh, 2M steps, hyperparameters from the frozen tuning table.
Baselines: NoControl; Oracle (reference ceiling); HillClimb (single Rabi probe); PID per probe (grid-tuned on tuning seeds); Bayes tracker with assumed-nominal parameters; Bayes tracker with oracle parameters.
## Confirmatory contrasts (all on P2; Holm correction over the 8)
C-1 RL dither vs RL rabi (plain, K=1). C-2 RL ramsey_iq vs RL dither (plain). C-3 best plain RL vs PID (same probe). C-4 best plain RL vs Bayes assumed-nominal (same probe). C-5 hybrid (filter features) vs plain (same probe as C-3).
C-6 best memory variant vs K=1 on probe rabi. C-7 best DR variant vs fixed-condition training (same probe). C-8 DRcurr vs DR (same probe as C-7). The selected configurations are named in the FREEZE ADDENDUM.
## Statistics
Seed-level Mann-Whitney U (exact, two-sided) + Cliff's delta + bootstrap 95% CI (10000 resamples of seeds, fixed seed) for RL-vs-RL contrasts; paired seed-score minus baseline-score differences with bootstrap CI and the count of seeds above the baseline for RL-vs-baseline
contrasts. Pooled-episode p-values are never used for inference. Everything outside the 8 contrasts is exploratory.
## Rules
Negative or null results are reported. No run, seed, or condition is dropped. Sealed evaluations are run once. Model selection uses validation seeds only.

## FREEZE ADDENDUM (written 2026-10-15; supersedes any conflicting text above)
1. Hyperparameters (tuning rule with 3-seed replicate, docs\tuning.md): learning_rate 3e-4, ent_coef 0.0, gamma 0.99, n_envs/n_steps/batch/epochs as in train_ppo defaults, 2,000,000 steps.
2. Confirmatory seeds are 101-110 (seed 100 was used for tuning; every mention of 100-109 above means 101-110).
3. Confirmatory configs, 10 seeds each: rl__rabi__plain, rl__rabi__gru8, rl__dither__plain, rl__dither__filter, rl__dither__DR, rl__dither__DRcurr, rl__dither__full, rl__ramsey_iq__plain, rl__ramsey_iq__gru8. Mapping: C1=rl__rabi__plain (legacy analog), C2=rl__dither__plain, C3=rl__dither__filter, C4=rl__ramsey_iq__gru8, C5=rl__dither__DRcurr, C6=rl__dither__full (probe of C2; trained only in the confirmatory phase with the corrected filter features because exploratory "full" results were VALID). Contrast sides: C-1 dither plain vs rabi plain; C-2 ramsey plain vs dither plain; C-3 dither plain vs ctrl:pid(dither); C-4 dither plain vs ctrl:bayes:nominal(dither); C-5 dither filter vs dither plain; C-6 rabi gru8 vs rabi plain; C-7 dither DRcurr vs dither plain; C-8 dither DRcurr vs dither DR.
4. Baseline definitions: ctrl:bayes:nominal assumes N0 (random walk, sigma 500 Hz, tau 50 us, T2 200 us exponential, readout 0.02/0.02, omega 5000, dither delta 2500) and sees only observables; ctrl:bayes:oracle uses the true cell parameters (moment-matched random walk for non-Gaussian drifts); hybrid filter features use N0 in training and evaluation; ctrl:oracle is a measured reference (previous true offset known); ctrl:pid gains are the frozen per-probe tuned gains; ctrl:hill is rabi only.
5. Ties and margins recorded before freezing: C6 margin to the runner-up was below one sd (no contrast uses C6); C-6 uses rabi gru8 although its margin to rabi K4 (0.020) was below one sd; memory variants did not improve over plain in exploration; fixed-from-start domain randomization underperformed plain in exploration. These are reported, not hidden.
6. Protocol deviations before freezing (details in events.md and docs\03_session_handover.md): anomalies A1-A11, the readout-OFAT invalidation (A10), the curriculum bug (A8), the filter/Bayes parameter-isolation fix (M2 F1-F2), the tuning replicate (F6), the seed shift (item 2).
7. Re-run policy: a sealed evaluation may be re-run only if the pre-flight/post-flight configuration audit (audit_eval_cfg) aborts it (infrastructure fault); never because of its results; every case is logged.
8. Compute estimate and order: z1_ confirmatory first, then S15-S17 trainings; evaluations follow each model.
