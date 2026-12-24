# Pre-registration 2 (new studies S15-S19; written before any new-study training or sealed evaluation)
Inherits all definitions of PREREG.md (error at probe time, burn-in 20 of 200 steps, lock fraction L(W), primary W=1000 Hz, nominal condition, oracle ceiling 0.954, paired seeds, Holm per family).
## Platform-normalised units
All platform parameters are mapped to simulation units with tau_sim = 50 us; frequencies scale by k = tau_platform/50us. Lock width W = 1000 Hz in simulation units corresponds to 0.05 cycles of the Ramsey time (platform-independent).
## Lock states and failure taxonomy
As specified in S18 (state machine: LOCKED >=3 steps within W; LOST >=3 steps beyond 10000 Hz; failure onset = first >=20-step run beyond 10000 Hz; rule order F1-F8). Thresholds are fixed and not tuned.
## S15 Transfer study
Arms and seeds: environments LG, LB, RG, RB (rabi probe, 5 seeds 200-204); dither LG and RB; classical-randomised LG-DR; fine-tune budgets 50k/200k/500k/1M; PPO/SAC/TD3. Sealed base 920000.
Fine-tune arms: FT-A uses the frozen hyperparameters; FT-B uses learning_rate = frozen/10 and frozen observation-normalisation statistics (no updates) during fine-tuning. Both arms are run for every budget. TR-2 (primary) uses FT-B; FT-A is reported as secondary. Reason (pre-freeze exploratory evidence): Aer fine-tuning with the frozen learning rate lowered lock for 2 of 3 seeds.
Endpoints: P1T = lock_w1000 in the quantum surrogate nominal condition (1000 episodes); P2T = macro-average lock_w1000 over the OFAT cells applicable to the probe (300 episodes each). Transfer gap = P1 in the training environment minus P1 in the quantum environment.
Confirmatory contrasts (Holm over 5): TR-1 LG zero-shot vs RB-from-scratch (2M steps) on P2T. TR-2 LG+FT 200k vs RB 200k snapshot on P2T. TR-3 LG-DR zero-shot vs LG zero-shot on P2T. TR-4 LB zero-shot vs LG zero-shot on P2T. TR-5 SAC(500k) vs PPO(500k snapshot) on RB-trained P2T.
Statistics: seed-level Mann-Whitney U (exact, two-sided), Cliff's delta, bootstrap 95% CI of the mean difference (10000 resamples of seeds). Everything else is exploratory (including all correlation analyses).
## S16 Platform study
Profiles in qphysics_ext.PROFILES (tags G/A/S). Grid: drift multiplier {1,10,100,1000,10000} x shots {64,256,1024,4096}. Sealed base 950000, 200 episodes per cell.
Zero-shot platform evaluation of the Part-1 candidates C1-C6 uses seeds 101-103; every mention of seeds 100-102 for C1-C6 (S16 zero-shot platform evaluation, S17.6 envelope, Part 1 12.3 Aer subset) reads 101-103.
Endpoints: m*(method,profile) at default shots; lock_w1000 at multiplier 1 and 100. Confirmatory contrasts over the 6 non-speculative profiles (Holm over 4): PL-1 m* of RL zero-shot (best plain config) vs PID (paired by profile, Wilcoxon signed-rank). PL-2 generalist vs per-profile specialists, non-inferiority margin 0.02 on lock_w1000 at multiplier 100 (bootstrap CI over profiles and seeds). PL-3 m* of bayes:nominal vs bayes:oracle (paired by profile, Wilcoxon). PL-4 leave-one-platform-out generalist vs zero-shot best plain RL on the held-out profile (paired by profile, Wilcoxon).
The Majorana-class profile is hypothetical and excluded from all confirmatory contrasts. Sensitivity and fidelity-ladder analyses are exploratory.
## S17 Adaptive sensing and robustness
Adaptive environment as specified (physical-time coupling, lambda in {0,0.02,0.05,0.1,0.2}, seeds 400-404). Sealed base 960000. Confirmatory contrasts (Holm over 3): AD-1 adaptive-RL Pareto area vs best fixed-mode bayes:nominal Pareto area (bootstrap CI over seeds); AD-2 adaptive-RL vs information-rule policy (same area measure); CP-1 recovery time after jumps, bayes with CUSUM vs without (paired by episode, Wilcoxon, 1000 episodes with at least one jump). Acceptance for CP-1 validity: false-alarm rate <= 0.02 per 100 steps.
Everything else in S17 (calibration, fallback, envelope, generalisation, reward-mismatch) is exploratory.
## S19 Complexity: descriptive, no hypothesis tests.
## Rules
Negative or null results are reported; no run, seed or condition is dropped; sealed evaluations run once; thresholds in this file are never changed after freezing.
Bayes baselines in S16/S17 follow the Part-1 FREEZE ADDENDUM item 4: ctrl:bayes:nominal assumes N0, never the platform parameters; ctrl:bayes:oracle uses the platform/cell parameters.
