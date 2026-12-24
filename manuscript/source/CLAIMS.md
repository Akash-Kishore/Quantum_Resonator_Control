# Every sentence and its evidence

Written by `claims.py`. Paths are relative to `C:/Projects`.

## 0_front.md

| Sentence | Evidence |
| --- | --- |
| The frequency of a qubit drifts, and feedback can keep the drive on resonance. | introduction, sentence on frequency noise and feedback (burnett2019, vepsalainen2022) |
| Reinforcement learning is one way to design this feedback, but its success also depends on what is measured. | sivak2022 for the method; Table 3 for the dependence on the measurement |
| To separate the influence of the measurement from that of the controller, we compare, in simulation, agents trained with proximal policy optimization (PPO), a Bayesian tracker and a proportional–integral–derivative (PID) controller, all under the same drift and with the same number of shots. | design of the study, Methods 3.2 to 3.6 |
| The measurement is either a single Rabi probe at the drive frequency or a two-point dither, which measures on both sides of it. | design of the study, Methods 3.2 to 3.6 |
| The main outcome is the share of time steps with an error within ±1 kHz. | design of the study, Methods 3.2 to 3.6 |
| With ten newly trained models per probe, the dither raised this share for PPO by 24.5 percentage points (95% interval 22.5 to 26.5) in 34 tests that change one factor at a time, and by 20.2 points (17.7 to 22.7) on a grid of 25 combinations of drift and readout error. | rebuilt from the scores or settings by `check_text.py` |
| For a given probe, PPO and the classical controllers differed by 2.5 to 7.8 points. | rebuilt from the scores or settings by `check_text.py`; Table 3, checked by `check_text.py` |
| PPO was behind both of them with the dither, and with the single probe its order relative to the tracker depended on the tests. | Table 3, checked by `check_text.py` |
| In three further settings, measuring on one fixed side served the Bayesian tracker about as well as the dither once the readout error was calibrated. | `PAPERFIX_MANUSCRIPT/final_closeout/S2_CONTROL_PLAN.md`, `final_closeout/s2` |
| The pulses were ideal, so these results do not predict the performance of a real device. | Methods 3.1 and 3.2 (no decoherence in the pulse); limits in 5.4 |

## 1_introduction.md

| Sentence | Evidence |
| --- | --- |
| The transition frequency of a qubit does not stay fixed. | sources of the next two sentences (burnett2019, schlor2019, shulman2014) |
| In superconducting qubits it shows 1/f noise [@burnett2019] and can switch between distinct levels [@schlor2019; @berritta2026b], and in a semiconductor spin qubit it was found to diffuse [@shulman2014]. | source opened: burnett2019, schlor2019, berritta2026b, shulman2014 |
| The errors of quantum processors also vary in time, although the most common tools for measuring them assume that they are constant [@proctor2020]. | source opened: proctor2020 |
| One remedy is feedback, in which the frequency is measured repeatedly and the drive or the qubit is corrected. | shulman2014 and vepsalainen2022, cited nearby |
| In a transmon qubit, feedback of this kind raised the coherence time by 26% and lowered the error of single-qubit gates [@vepsalainen2022]. | rebuilt from the scores or settings by `check_text.py`; source opened: vepsalainen2022 |
| Reinforcement learning has been proposed as a way to design quantum control of this kind, because an agent can learn from measurement outcomes alone, without a model of the device [@sivak2022]. | source opened: sivak2022 |
| Trained agents have designed gates for a superconducting processor [@baum2021] and initialized a superconducting qubit in real time [@reuer2023]. | source opened: baum2021, reuer2023 |
| More recently, an agent adjusted the control settings of a processor during error correction and made it more stable while drift was added on purpose [@sivak2026]. | source opened: sivak2026 |
| A feedback loop needs a suitable measurement and a rule that turns it into a correction. | degen2017, ludlow2015, nicholson2015 in the following sentences |
| The choice of measurement has a long history in optical clocks. | degen2017, ludlow2015, nicholson2015 in the following sentences |
| The response to a pulse is symmetric about the resonance, so a measurement at its center does not reveal the direction of a small error [@degen2017]. | source opened: degen2017 |
| Clocks measure on the sides of the line instead, often on both, and use the difference as the error signal [@ludlow2015; @nicholson2015]. | source opened: ludlow2015, nicholson2015 |
| A study that changes only the controller cannot tell how much of the performance is due to the measurement. | logic of a one-factor design |
| For qubits, a recent preprint compares pulses within the same simple feedback rule [@oren2026], and other work compares ways of estimating the frequency [@berritta2024b]. | source opened: oren2026, berritta2024b |
| In our literature search, completed in December 2026, we found no study of qubit frequency tracking that varies both the probe and the controller under the same drift and with the same number of shots. | rebuilt from the scores or settings by `check_text.py` |
| This paper makes that comparison in simulation. | design of the study, Methods 3.2 to 3.6 |
| The probe is either a single Rabi measurement at the drive frequency, called centered Rabi, or a two-point dither that spends half of the shots on each side. | design of the study, Methods 3.2 to 3.6 |
| Each probe is combined with an agent trained by proximal policy optimization (PPO) and with a Bayesian tracker, and a proportional–integral–derivative (PID) controller on the dither serves as a further reference. | design of the study, Methods 3.2 to 3.6 |
| We ask how much PPO gains from the dither, how it compares with the classical controllers on the same probe, and whether the answers hold for newly trained models and when drift and readout error change together. | design of the study, Methods 3.2 to 3.6 |
| The comparison covers 34 tests that change one factor at a time and a grid of 25 combinations of drift and readout error. | rebuilt from the scores or settings by `check_text.py` |
| We score each controller by its lock, the share of time steps with an error within ±1 kHz. | design of the study, Methods 3.2 to 3.6 |
| The dither raised the average lock of PPO by 24.5 percentage points on the first set of tests and by 20.2 on the second. | rebuilt from the scores or settings by `check_text.py` |
| The gap between PPO and a classical controller on the same probe was smaller, 2.5 to 7.8 points. | rebuilt from the scores or settings by `check_text.py` |
| With dither, PPO trailed both classical controllers on both sets, and with centered Rabi it led the tracker on the first set but not on the second. | Table 3, checked by `check_text.py` |
| Our original PPO models turned out to have been trained on repeated and shared data. | training record in `PAPERFIX/docs/PREREG_AMENDMENT_1.md`; Tables S3 to S5 |
| We therefore trained new models without this fault. | training record in `PAPERFIX/docs/PREREG_AMENDMENT_1.md`; Tables S3 to S5 |
| The numbers above are theirs, and we report every set. | training record in `PAPERFIX/docs/PREREG_AMENDMENT_1.md`; Tables S3 to S5 |
| We also tested the Bayesian tracker with a probe on one fixed side of the resonance, called the fixed flank. | Methods 3.5 and 3.6 |
| In the three settings tested, the advantage of the dither over this flank came from an uncalibrated readout. | `PAPERFIX_MANUSCRIPT/final_closeout/S2_CONTROL_PLAN.md`, `final_closeout/s2` |
| The dither itself is not new, and all results come from simulation. | nicholson2015 and ludlow2015 (dither); Methods 3 |
| We make no claim about the performance of a real device or about a quantum advantage. | describes the paper itself |

## 2_related_work.md

| Sentence | Evidence |
| --- | --- |
| Several experiments follow a qubit frequency with estimation and feedback. | sources cited in the same paragraph |
| @shulman2014 used a Bayesian method to estimate the splitting of a spin qubit faster than its surroundings changed, and lengthened its coherence time from tens of nanoseconds to more than 2 µs. | rebuilt from the scores or settings by `check_text.py`; source opened: shulman2014 |
| Later work on spin qubits followed two fluctuating parameters at once [@berritta2024a], and added a physical model of the drift and measurement times that adapt to earlier outcomes [@berritta2024b]. | source opened: berritta2024a, berritta2024b |
| In superconducting qubits, @vepsalainen2022 estimated the offset from repeated Ramsey measurements, while @berritta2025 chose each measurement so that it divides the likely frequencies in two, much like a binary search. | source opened: vepsalainen2022, berritta2025 |
| For a qubit that jumps between two frequencies, a single measurement can be enough to correct it [@berritta2026b]. | source opened: berritta2026b |
| Most of these studies improve the estimator or the measurement sequence on a device. | sources cited in the same paragraph |
| The pulse itself has been studied in simulation by @oren2026, who tracked a fluctuating frequency with single-shot Ramsey measurements and with a shaped pulse whose response is close to a step, and found a lower noise floor for the shaped pulse. | source opened: oren2026 |
| Our Bayesian tracker, which serves as a model-based reference for the learned controller, uses a fixed probe and is therefore simpler than the estimators above. | `QRC_TESTER/qstudy/controllers.py` BayesTracker, line 165 |
| Other work detects or corrects drift in the errors of gates and circuits. | sources cited in the same paragraph |
| @proctor2020 detected drift from its spectrum in experiments on a trapped-ion qubit, and then reduced it. | source opened: proctor2020 |
| In a recent preprint, a variant of linear–quadratic–Gaussian control regulated the gates of a superconducting processor over a week [@marceaux2026]. | source opened: marceaux2026 |
| Another preprint proposes two calibration protocols, one of which updates the settings after every shot, and tests them in numerical simulations [@magann2025]. | source opened: magann2025 |
| Optical clocks solve a closely related problem, since a laser has to follow an atomic resonance. | sources cited in the same paragraph |
| A common servo measures on both sides of the line and integrates the difference [@ludlow2015], and one strontium clock feeds this difference to a digital PID controller [@nicholson2015]. | source opened: ludlow2015, nicholson2015 |
| If the sides are always measured in the same order, correlated noise can lead to servo errors [@lindvall2023]. | source opened: lindvall2023 |
| Machine learning is now used in many parts of quantum technology, from the analysis of measurements to feedback [@krenn2023]. | source opened: krenn2023 |
| In estimation, networks have been trained to choose the measurement settings while a Bayesian method processes the outcomes [@fiderer2021; @belliardo2024]. | source opened: fiderer2021, belliardo2024 |
| Our setting is the reverse, with a fixed measurement and a learned agent that chooses the correction. | Methods 3.2 and 3.4 |
| @borah2021 compared an agent with Bayesian feedback in simulation, although for a different task, the cooling of a system in a double-well potential. The closest example we found in form is an optical cavity, where an agent trained with Q-learning kept a laser locked for eight days on average despite slow drift [@fazzari2024]. | source opened: borah2021, fazzari2024 |
| Results of reinforcement learning vary between training runs. | sources cited in the same paragraph |
| Changing only the random seed can give statistically different results [@henderson2018], and averages over a few runs can mislead when no uncertainty is given [@agarwal2021]. | source opened: henderson2018, agarwal2021 |
| Simple methods can also be stronger than expected. | sources cited in the same paragraph |
| On standard control tasks, a random search over linear policies matched the sample efficiency of the best methods of its time [@mania2018]. | source opened: mania2018 |
| For these reasons we trained ten models for each probe and each set, report intervals over models, and compare PPO with classical controllers on the same test episodes. | Methods 3.5 and 3.6 |

## 3_methods.md

| Sentence | Evidence |
| --- | --- |
| We simulate one qubit whose transition frequency drifts, and a controller that tries to keep the drive on resonance. | `QRC_TESTER/qstudy/envs.py` BatchEnv |
| All frequencies are offsets from a fixed nominal frequency. | `QRC_TESTER/qstudy/envs.py` BatchEnv |
| At step $t$ the qubit has the true offset $x_t$, the drive has the offset $u_t$, and the tracking error is | `QRC_TESTER/qstudy/envs.py` BatchEnv |
| Each step follows the same order (Fig. 1a). | `QRC_TESTER/qstudy/envs.py` step(), lines 284 to 307 |
| From the measurements made so far, the controller chooses an action $a_t$ between −1 and 1, which moves the drive by up to $\Delta_{\max} = 3$ kHz: | rebuilt from the scores or settings by `check_methods.py` |
| Here $Q$ rounds to the resolution of a 12-bit control over ±25 kHz, which is 12.2 Hz, and limits the result to that range. | rebuilt from the scores or settings by `check_methods.py` |
| The qubit then drifts, and the probe measures it with the new error $e_t$. | `QRC_TESTER/qstudy/envs.py` step(), lines 284 to 307 |
| In the nominal condition the drift is a random walk, | `QRC_TESTER/qstudy/qphysics.py` Drift, line 64 |
| with a step size $\sigma$ of 500 Hz, also limited to ±25 kHz. | rebuilt from the scores or settings by `check_methods.py` |
| Table 1 lists the other nominal settings and types of drift. | `QRC_TESTER/qstudy/stress.py` and first plan, `QRC_TESTER/qstudy/PREREG.md` |
| Diffusion like that of a random walk [@shulman2014], 1/f noise [@burnett2019] and telegraph switching [@schlor2019] have been observed in the frequencies of solid-state qubits. | source opened: shulman2014, burnett2019, schlor2019 |
| The other two types are added as further test cases. | `QRC_TESTER/qstudy/stress.py` and first plan, `QRC_TESTER/qstudy/PREREG.md` |
| Because the qubit drifts after the drive has moved, a controller that knew $x_{t-1}$ exactly would still be left with one drift step of error. | `QRC_TESTER/qstudy/envs.py` step(), lines 284 to 307 |
| An episode has 200 steps and starts with the drive at zero, the qubit at a random offset within ±5 kHz, and one measurement. | rebuilt from the scores or settings by `check_methods.py` |
| The first 20 steps are left out of every score. | rebuilt from the scores or settings by `check_methods.py` |
| The main outcome is the lock, the share of the remaining 180 steps with an error within ±1 kHz: | rebuilt from the scores or settings by `check_methods.py` |
| Every probe uses the same rectangular π pulse. | `QRC_TESTER/qstudy/qphysics.py` rabi_p, readout and sample_counts, lines 8 to 39 |
| For a drive detuned by $\Delta$ and a Rabi rate $\Omega$, both in hertz, Rabi's solution gives the excitation probability [@degen2017] | source opened: degen2017 |
| Readout errors change this to $p = \varepsilon_{01} + (1 - \varepsilon_{01} - \varepsilon_{10}) P$, where $\varepsilon_{01}$ is the chance of reading 1 from state 0 and $\varepsilon_{10}$ the chance of reading 0 from state 1. | `QRC_TESTER/qstudy/qphysics.py` rabi_p, readout and sample_counts, lines 8 to 39 |
| Both are 2% in the nominal condition. | rebuilt from the scores or settings by `check_methods.py` |
| The counts are binomial draws with probability $p$. | `QRC_TESTER/qstudy/qphysics.py` rabi_p, readout and sample_counts, lines 8 to 39 |
| We compare three ways to spend the shots of one step (Fig. 1b). | `QRC_TESTER/qstudy/envs.py` _measure(), line 205 |
| Centered Rabi takes all 1,024 shots at the drive frequency, so $\Delta = e_t$. | rebuilt from the scores or settings by `check_methods.py` |
| The two-point dither takes 512 shots with the drive shifted by $+\delta$ and 512 with it shifted by $-\delta$, where $\delta = 2.5$ kHz. | rebuilt from the scores or settings by `check_methods.py` |
| The difference between the two measured fractions gives the direction of the error (Fig. 1c). | `QRC_TESTER/qstudy/envs.py` _measure(), line 205 |
| Two-sided probing of this kind is long established in optical clocks [@nicholson2015; @ludlow2015]. | source opened: nicholson2015, ludlow2015 |
| The third probe, the fixed flank, takes all 1,024 shots with the drive shifted by $+\delta$. | `PAPERFIX_MANUSCRIPT/run2/docs/FLANK_PLAN.md`, `run2/tables/flank_followup.csv` |
| It was tested only with the Bayesian tracker, in the follow-up described in Section 3.6. | `PAPERFIX_MANUSCRIPT/run2/docs/FLANK_PLAN.md`, `run2/tables/flank_followup.csv` |
| To compare the probes without a controller, we calculate the Fisher information about the error in one shot. | `QRC_TESTER/qstudy/qphysics.py` fisher_rabi, line 57; `paper_figures/build_data.py` |
| It sets the lower bound on the uncertainty of any unbiased estimate [@degen2017]. | source opened: degen2017 |
| For a readout of 0 or 1 it is | `QRC_TESTER/qstudy/qphysics.py` fisher_rabi, line 57; `paper_figures/build_data.py` |
| For dither, $I$ is the average over its two sides. | `QRC_TESTER/qstudy/qphysics.py` fisher_rabi, line 57; `paper_figures/build_data.py` |
| The result in Fig. 1d describes the measurement alone and does not show what a trained controller uses. | definition of the Fisher information; the tracker and PPO also use memory |
| The measurement model is idealized. | `QRC_TESTER/qstudy/qphysics.py` and `QRC_TESTER/qstudy/envs.py` |
| The pulse has no relaxation, dephasing or amplitude error, and at the nominal Rabi rate of 5 kHz it lasts 100 µs, so real qubits would need coherence times well above that for the model to hold. | rebuilt from the scores or settings by `check_methods.py` |
| The drift per step is fixed, which means that a test with more shots does not include the extra drift that a longer measurement would allow. | `QRC_TESTER/qstudy/qphysics.py` and `QRC_TESTER/qstudy/envs.py` |
| We also match the number of shots rather than the measurement time. | `QRC_TESTER/qstudy/qphysics.py` and `QRC_TESTER/qstudy/envs.py` |
| The pulses alone take 0.1 s per step at 1,024 shots, before any reset, readout or frequency switching. | rebuilt from the scores or settings by `check_methods.py` |
| Table 2 compares the controllers. | `QRC_TESTER/qstudy/controllers.py` |
| All of them act through Eq. 2, with the same limits, and none except the oracle has access to the true frequency when it is tested. | `QRC_TESTER/qstudy/controllers.py` |
| **PPO.** The learned controller is a neural network trained with proximal policy optimization [@schulman2017]. | source opened: schulman2017 |
| At each step it receives the drive offset, its previous action and the scaled probe signals. | `QRC_TESTER/qstudy/envs.py` obs(), line 259 |
| For centered Rabi these are the measured fraction and its change since the last step, which is available from the third measurement and zero before that. | `QRC_TESTER/qstudy/envs.py` obs(), line 259 |
| For dither they are the two fractions and their difference. | `QRC_TESTER/qstudy/envs.py` obs(), line 259 |
| It has no other memory and is not told which test it is in. | `QRC_TESTER/qstudy/envs.py` obs(), line 259 |
| **Bayesian tracker.** The tracker keeps a probability for each of 601 frequencies between −30 and 30 kHz, starting from a normal distribution with a standard deviation of 8 kHz. | `QRC_TESTER/qstudy/controllers.py` BayesTracker, lines 165 to 365 |
| At each step it spreads the probabilities by the assumed drift, updates them with the binomial likelihood of the counts, and moves the drive toward the mean of the main peak, taken within 5 kHz of its maximum. | `QRC_TESTER/qstudy/controllers.py` BayesTracker, lines 165 to 365 |
| With centered Rabi both sides of the resonance fit the first counts equally well, so the tracker starts by picking one of two tied peaks. | `QRC_TESTER/qstudy/controllers.py` BayesTracker, lines 165 to 365 |
| It assumes the nominal drift, readout error and Rabi rate in every test, so we call it the nominal Bayesian tracker. | `QRC_TESTER/qstudy/controllers.py` BayesTracker, lines 165 to 365 |
| A second version, which is given the true values of each test, is reported as a check. | `QRC_TESTER/qstudy/controllers.py` BayesTracker, lines 165 to 365 |
| Neither version models an action delay. | `QRC_TESTER/qstudy/controllers.py` BayesTracker, lines 165 to 365 |
| **PID.** The PID controller acts on twice the difference between the two measured fractions of the dither, and its integral term is limited to ±1. | `QRC_TESTER/qstudy/controllers.py` PIDController, lines 104 to 163 |
| It is not used with centered Rabi, because that signal does not show the direction of the error. | eq. 5 (symmetric response); first plan, `QRC_TESTER/qstudy/PREREG.md` |
| Its gains were chosen from 36 combinations by their lock on 200 separate tuning episodes in the nominal condition. | rebuilt from the scores or settings by `check_methods.py` |
| In one of the 34 one-factor tests, the Ornstein–Uhlenbeck drift, it used gains tuned for that type of drift. | `MiniProject_Sem4/qstudy/docs/tuning.md` and the sealed configuration files |
| We call it the configured PID, because other gains could give other results. | describes the paper itself |
| **Reference points.** Without control the drive stays at zero. | `QRC_TESTER/qstudy/controllers.py` NoControl, line 48 |
| A simple hill-climbing rule for centered Rabi is described in the Supplement. | Section S7 of the Supplement |
| The oracle moves the drive toward the previous true offset $x_{t-1}$, with the same limits, rounding and delay as the other controllers. | `QRC_TESTER/qstudy/controllers.py` Oracle, line 58 |
| It serves as a reference but not as an upper bound, because an action delay also delays its corrections. | `QRC_TESTER/qstudy/controllers.py` Oracle, line 58 |
| The reward at each step is | `QRC_TESTER/qstudy/envs.py` step(), line 300 |
| It uses the true error, which only a simulator can supply. | `QRC_TESTER/qstudy/envs.py` step(), line 300 |
| The trained policy never observes that error, but a laboratory system would not have this training signal. | `QRC_TESTER/qstudy/envs.py` obs(), line 259 (the error is not among the inputs) |
| We used the PPO implementation in Stable-Baselines3 [@raffin2021]. | source opened: raffin2021 |
| The policy and the value function are separate networks, each with two hidden layers of 128 tanh units. | rebuilt from the scores or settings by `check_methods.py` |
| Eight simulators run in parallel, and each update uses 256 steps from each of them, ten passes over the data and minibatches of 256. | rebuilt from the scores or settings by `check_methods.py` |
| The learning rate is 3 × 10^−4^, the discount factor 0.99, the advantage parameter 0.95, the clipping range 0.2, the entropy coefficient 0, the value coefficient 0.5 and the gradient norm limit 0.5. | rebuilt from the scores or settings by `check_methods.py` |
| Observations and rewards are scaled by running statistics. | `QRC_TESTER/qstudy/train_ppo.py` VecNormalize, line 284 |
| The learning rate, the entropy coefficient and the discount factor were chosen from eight combinations, each trained once with the dither probe for 1,000,000 steps. | rebuilt from the scores or settings by `check_methods.py` |
| The two best settings were trained again with three other seeds. | `MiniProject_Sem4/qstudy/docs/tuning.md`; first plan, `QRC_TESTER/qstudy/PREREG.md`, item 1 of the frozen list |
| Their mean scores differed by less than the spread between seeds, so the simpler setting, without an entropy bonus, was kept. | `MiniProject_Sem4/qstudy/docs/tuning.md`; first plan, `QRC_TESTER/qstudy/PREREG.md`, item 1 of the frozen list |
| The same values were used for centered Rabi, for which PPO was not tuned separately. | `MiniProject_Sem4/qstudy/docs/tuning.md`; first plan, `QRC_TESTER/qstudy/PREREG.md`, item 1 of the frozen list |
| Each model was trained for just over 2,000,000 steps in the nominal condition. | rebuilt from the scores or settings by `check_methods.py` |
| After every 100,000 steps the policy was scored on separate validation episodes, 100 for each of four conditions, and the best of these 20 versions was kept. | rebuilt from the scores or settings by `check_methods.py` |
| The conditions were the nominal one, a drift step of 1 kHz, 128 shots per step, and a shorter coherence time. | `QRC_TESTER/qstudy/stress.py` VAL_SET, line 16; `QRC_TESTER/qstudy/train_ppo.py` ValCallback, line 64 |
| The last has no effect on these probes, so the nominal condition counted twice. | `QRC_TESTER/qstudy/stress.py` VAL_SET, line 16; `QRC_TESTER/qstudy/train_ppo.py` ValCallback, line 64 |
| The choice of model was therefore exposed to two of the settings that also appear in the one-factor tests, although on different episodes. | `QRC_TESTER/qstudy/stress.py` VAL_SET, line 16; `QRC_TESTER/qstudy/train_ppo.py` ValCallback, line 64 |
| We trained three sets of ten models for each probe, all with the settings above. | `QRC_TESTER`, `PAPERFIX/data_new/D/runs`, `PAPERFIX_SEEDS/runs`: ten models per probe and set |
| After the original models had been analyzed, we found that each of the eight simulators had replayed one episode, with the same drift path and the same random numbers, throughout training. | `PAPERFIX/docs/PREREG_AMENDMENT_1.md`; `QRC_TESTER/qstudy/envs.py` reset(), line 131 |
| Models with neighboring seeds also shared most of these episodes: the ten models of a probe used 17 different episodes where 80 were intended. | rebuilt from the scores or settings by `check_methods.py` |
| The interim models correct the first problem only. | `PAPERFIX/docs/PREREG_AMENDMENT_1.md`; `QRC_TESTER/qstudy/envs.py` reset(), line 131 |
| Every episode has new drift and new measurement noise, but the seeds are those of the original models, so models with neighboring seeds still shared most of their training data. | `PAPERFIX/docs/PREREG_AMENDMENT_1.md`; `QRC_TESTER/qstudy/envs.py` reset(), line 131 |
| The new models correct both problems, because every episode is new and no two models share training data. | second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md`, section on what changed; `logs/seed_check_*.json` |
| The main results use the new models, and the original and interim models are reported beside them. | second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md`, section on what changed; `logs/seed_check_*.json` |
| Every trained model was tested without exploration noise and without further training, on two sets of tests. | `QRC_TESTER/qstudy/train_ppo.py` ValCallback uses deterministic actions; `QRC_TESTER/qstudy/evaluate.py` |
| In the one-factor tests, one setting of Table 1 changes at a time, which gives 34 tests of 300 episodes each. | rebuilt from the scores or settings by `check_methods.py` |
| Seven of them repeat the nominal condition, once for each setting, so we also report the average over the other 27. | `QRC_TESTER/qstudy/stress.py` and `results_reference.py` (34 labels, 7 nominal) |
| The joint grid combines the five drift steps with the five readout errors of Table 1, which gives 25 conditions of 100 episodes each. | `QRC_TESTER/qstudy/stress.py` and `results_reference.py` (34 labels, 7 nominal) |
| All controllers were tested on the same episodes, with the same starting offsets and drift paths. | first plan, `QRC_TESTER/qstudy/PREREG.md`, section on seeds (tuning 100000, validation 500000, test 900000) |
| Episodes for tuning, validation and testing came from separate random seeds. | first plan, `QRC_TESTER/qstudy/PREREG.md`, section on seeds (tuning 100000, validation 500000, test 900000) |
| The score of a model in a test is its mean lock over the episodes. | first plan, `QRC_TESTER/qstudy/PREREG.md` and second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md`, sections on outcomes |
| We then average over the tests of a set, giving each test equal weight. | first plan, `QRC_TESTER/qstudy/PREREG.md` and second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md`, sections on outcomes |
| The main outcomes are these averages for the one-factor tests and the joint grid at ±1 kHz. | first plan, `QRC_TESTER/qstudy/PREREG.md` and second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md`, sections on outcomes |
| We also report the lock at ±0.5, ±2, ±3.33 and ±5 kHz. | keys of the score files |
| There are four planned comparisons: | second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md`, list of comparisons |
| PPO with dither against PPO with centered Rabi | second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md`, list of comparisons |
| PPO with dither against the nominal Bayesian tracker with dither | second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md`, list of comparisons |
| PPO with dither against the configured PID with dither | second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md`, list of comparisons |
| PPO with centered Rabi against the nominal Bayesian tracker with centered Rabi | second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md`, list of comparisons |
| The unit of analysis is the trained model, because models trained in the same way can differ widely [@henderson2018]. | source opened: henderson2018 |
| We report intervals along with the averages, as recommended for comparisons with few training runs [@agarwal2021]. | source opened: agarwal2021 |
| For comparison 1 we report a 95% interval from Welch's method for unequal variances [@delacre2017]. | source opened: delacre2017 |
| For the others we report a 95% t interval over the ten models, with the score of the classical controller held fixed. | `results_reference.py` interval() and welch(); second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md` |
| These intervals describe the variation between trained models on these tests. | `results_reference.py` interval() and welch(); second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md` |
| They do not include the uncertainty from the choice of tests, and they are not adjusted for multiple comparisons. | `results_reference.py` interval() and welch(); second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md` |
| As a check, we also computed bootstrap intervals [@efron1979] by resampling both the models and the episodes of the classical controllers 10,000 times. | source opened: efron1979 |
| For the new models, all 24 of these bootstrap intervals, which cover ±1 and ±2 kHz with and without the repeated nominal tests, led to the same reading as the t intervals. | `PAPERFIX_SEEDS/results`, compared by `supplement_tables.py` |
| **Fixed flank and calibration.** This follow-up compared the three probes with the nominal Bayesian tracker in three settings: the nominal condition, a drift step of 1 kHz, and a readout error of 20%. | `PAPERFIX_MANUSCRIPT/run2/docs/FLANK_PLAN.md`, `run2/tables/flank_followup.csv` |
| Each probe was tested on the same 1,000 new episodes per setting. | `PAPERFIX_MANUSCRIPT/run2/docs/FLANK_PLAN.md`, `run2/tables/flank_followup.csv` |
| The intervals come from 10,000 paired resamples of the episodes. | `PAPERFIX_MANUSCRIPT/run2/docs/FLANK_PLAN.md`, `run2/tables/flank_followup.csv` |
| An interval that lies entirely within ±1 point was defined in advance as practically equal. After seeing the result, we repeated the setting with 20% readout error for the flank and the dither, this time giving the tracker the true readout error. | `run2/docs/FLANK_PLAN.md`, line 19; `PAPERFIX_MANUSCRIPT/final_closeout/S2_CONTROL_PLAN.md`, `final_closeout/s2` |
| The first analysis plan was completed after exploratory runs with other random seeds, which were used to choose the settings. | first plan, `QRC_TESTER/qstudy/PREREG.md` (seeds 0 to 4 exploratory) and `PREREG.sha256` |
| It was fixed, with a file hash, on 15 October 2026. | first plan, `QRC_TESTER/qstudy/PREREG.md` (seeds 0 to 4 exploratory) and `PREREG.sha256` |
| The original models were trained and tested from 17 October 2026. | first plan, `QRC_TESTER/qstudy/PREREG.md` (seeds 0 to 4 exploratory) and `PREREG.sha256` |
| The plan was not placed in a public registry, so we provide the file and its hash with the data. | first plan, `QRC_TESTER/qstudy/PREREG.md` (seeds 0 to 4 exploratory) and `PREREG.sha256` |
| It set ±1 kHz as the main tolerance and named two outcomes, the lock in the nominal condition over 1,000 episodes and the average of the one-factor tests. | first plan, `QRC_TESTER/qstudy/PREREG.md`, lines 11 and 21 to 26 |
| The first is reported in Table S7. | first plan, `QRC_TESTER/qstudy/PREREG.md`, lines 11 and 21 to 26 |
| The eight comparisons of the plan all use the second, and comparisons 1 to 3 above are among them. | first plan, `QRC_TESTER/qstudy/PREREG.md`, lines 11 and 21 to 26 |
| The other five concern PPO variants and a Ramsey probe and are reported in the Supplement (Section S2), together with the rank tests and bootstrap intervals that this plan specified. | first plan, `QRC_TESTER/qstudy/PREREG.md`, lines 11 and 21 to 26 |
| Comparison 4, the joint-grid averages, the results at other tolerances and the readings of single tests were not among its planned comparisons. | first plan, `QRC_TESTER/qstudy/PREREG.md`, lines 11 and 21 to 26 |
| For the original models they are exploratory. | first plan, `QRC_TESTER/qstudy/PREREG.md`, lines 11 and 21 to 26 |
| The interim set was planned in two amendments, as a test of whether new episodes improve the models. | `PAPERFIX/docs/PREREG_AMENDMENT_1.md` section D; `PAPERFIX/docs/amendment_2_revision/PREREG_AMENDMENT_2.md` section D; training logs of 30 November 2026 |
| The first, fixed on 29 November 2026, covered five dither models. | `PAPERFIX/docs/PREREG_AMENDMENT_1.md` section D; `PAPERFIX/docs/amendment_2_revision/PREREG_AMENDMENT_2.md` section D; training logs of 30 November 2026 |
| The second, fixed on 30 November 2026 before any interim model was trained, extended this to ten models per probe and added centered Rabi and Ramsey. | `PAPERFIX/docs/PREREG_AMENDMENT_1.md` section D; `PAPERFIX/docs/amendment_2_revision/PREREG_AMENDMENT_2.md` section D; training logs of 30 November 2026 |
| The interim models for dither and centered Rabi were trained later that day. | `PAPERFIX/docs/PREREG_AMENDMENT_1.md` section D; `PAPERFIX/docs/amendment_2_revision/PREREG_AMENDMENT_2.md` section D; training logs of 30 November 2026 |
| A second plan was fixed on 23 December 2026, before the new models were trained. | second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md` and `FROZEN.sha256` |
| It set all four comparisons on both sets of tests, the intervals and the rules for reading them: a comparison holds if its interval for the new models excludes zero in the direction found with the original models. | second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md` and `FROZEN.sha256` |
| Under the same plan, the interim models were scored on the same test episodes. | second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md` and `FROZEN.sha256` |
| Because these episodes had already been used for the original models, the new models only check that the results do not depend on one set of training runs. | second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md` and `FROZEN.sha256` |
| They are not an independent replication. | second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md` and `FROZEN.sha256` |
| The departures from the first plan that affect the main text are the repeated and shared training episodes of the original models and the drift-specific PID gains described above. | Section S1 of the Supplement |
| Section S1 of the Supplement lists all of them. | Section S1 of the Supplement |
| The simulations used Python 3.10.19, NumPy 1.26.4 [@harris2020], PyTorch 2.1.2 [@paszke2019], Stable-Baselines3 2.2.1 [@raffin2021] and Gymnasium 0.29.1 [@towers2024]. | rebuilt from the scores or settings by `check_methods.py`; source opened: harris2020, paszke2019, raffin2021, towers2024 |
| The intervals were computed with SciPy 1.11.4 [@virtanen2020]. | source opened: virtanen2020 |
| Training one new model took 8 to 27 minutes on a laptop processor. | rebuilt from the scores or settings by `check_methods.py` |
| The author used Claude (Anthropic) to write and check analysis code, search the literature, prepare the figures and draft the text of this article, and Codex (OpenAI) to clean up the project files and run audits. | statement of the author, 24 December 2026 |
| The author reviewed and revised all of it and takes full responsibility for the content. | statement of the author, to be confirmed on reading the final text |

## 4_results.md

| Sentence | Evidence |
| --- | --- |
| Unless another tolerance is named, all values are the lock within ±1 kHz, and differences are in percentage points. | rebuilt from the scores or settings by `check_text.py` |
| PPO values are means over the ten new models, and brackets give 95% intervals. | rebuilt from the scores or settings by `check_text.py` |
| PPO with dither held the lock for 78.7% of the steps in the one-factor tests, against 54.1% with centered Rabi (Table 3, Fig. 2a). | rebuilt from the scores or settings by `check_text.py` |
| The difference is 24.5 points [22.5, 26.5]. | rebuilt from the scores or settings by `check_text.py` |
| On the joint grid the values were 55.8% and 35.6%, a difference of 20.2 points [17.7, 22.7]. | rebuilt from the scores or settings by `check_text.py` |
| In both sets of tests, every dither model scored higher than every centered Rabi model. | Table 3, checked by `check_text.py`; `supplement_tables.md` Table S8 |
| Both classical controllers scored higher than PPO on the same dither. | Table 3, checked by `check_text.py`; `supplement_tables.md` Table S8 |
| The gap to the nominal Bayesian tracker was 2.5 points [1.3, 3.8] in the one-factor tests and 7.8 points [5.8, 9.9] on the joint grid. | rebuilt from the scores or settings by `check_text.py` |
| For the configured PID it was 4.1 points [2.8, 5.4] and 5.4 points [3.4, 7.5]. | rebuilt from the scores or settings by `check_text.py` |
| With centered Rabi, the order depended on the tests. | Table 3, checked by `check_text.py`; `supplement_tables.md` Table S8 |
| PPO was ahead of the nominal Bayesian tracker by 2.6 points [0.9, 4.3] in the one-factor tests and behind it by 5.5 points [3.8, 7.3] on the joint grid. | rebuilt from the scores or settings by `check_text.py` |
| Part of the one-factor lead comes from the seven tests that repeat the nominal condition. | `results_reference.py` without the seven nominal labels |
| Over the other 27 tests it was 0.8 points [−0.9, 2.5], and this interval includes zero. | rebuilt from the scores or settings by `check_text.py` |
| The other three comparisons kept their direction without the repeats: | `results_reference.py` without the seven nominal labels |
| 24.0 points [22.0, 26.1] for the PPO gain from dither, −2.4 [−3.8, −0.9] for PPO minus the tracker with dither and −4.4 [−5.9, −2.9] for PPO minus the PID. | rebuilt from the scores or settings by `check_text.py` |
| The first plan also named the nominal condition itself as an outcome, scored on 1,000 episodes (Supplement, Table S7). | rebuilt from the scores or settings by `check_text.py` |
| There PPO held 92.0% [91.0, 93.1] with dither and 65.5% [63.5, 67.6] with centered Rabi. | rebuilt from the scores or settings by `check_text.py` |
| All four differences had the same direction as in the one-factor tests. | `supplement_tables.md` Table S7 |
| With centered Rabi, PPO led the tracker by 9.4 points [7.4, 11.4] in this condition, which is the one it was trained in. | rebuilt from the scores or settings by `check_text.py` |
| In these tests, changing the probe made a larger difference than changing the controller. | next sentence and Table 3, checked by `check_text.py` |
| Going from centered Rabi to dither raised the average lock of PPO and the nominal Bayesian tracker by 20.2 to 29.7 points, while on the same probe PPO and the classical controllers differed by 2.5 to 7.8 points. | rebuilt from the scores or settings by `check_text.py` |
| The tracker gained more from dither than PPO did. | Table 3, checked by `check_text.py`; `supplement_tables.md` Table S8 |
| The difference between the two gains was 5.2 points [3.2, 7.2] in the one-factor tests and 2.3 points [−0.2, 4.8] on the joint grid. | rebuilt from the scores or settings by `check_text.py` |
| This comparison was not planned, and its second interval includes zero. | second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md` (not in its list) |
| The better classical controller with dither came within 1.1 points of the oracle on each set of tests. | rebuilt from the scores or settings by `check_text.py` |
| Giving the Bayesian tracker the true values of each test changed its averages by 0.5 to 2.1 points, so on average its nominal assumptions made little difference. | rebuilt from the scores or settings by `check_text.py` |
| For centered Rabi, a simple hill-climbing rule came close to PPO. | `supplement_tables.md` Tables S3 and S7, Section S7 |
| It averaged 51.3% in the one-factor tests and 35.3% on the joint grid (Supplement, Section S7). | rebuilt from the scores or settings by `check_text.py` |
| All four planned comparisons held in the new models on both sets of tests (Fig. 3, Tables S3 to S5), although the size of the differences changed. | rebuilt from the scores or settings by `check_text.py` |
| In the one-factor tests, the PPO gain from dither was 20.6 points with the original models and 24.5 with the new ones, and the PPO lead over the tracker with centered Rabi fell from 5.1 to 2.6 points. | rebuilt from the scores or settings by `check_text.py` |
| The interim models were less conclusive. | `supplement_tables.md` Tables S3 to S5 |
| All eight averages had the same direction, but three of the four one-factor intervals included zero. | `supplement_tables.md` Tables S3 to S5 |
| With dither, PPO minus the tracker was −5.3 points [−13.0, 2.4], and PPO minus the PID was −6.9 points [−14.6, 0.8]. | rebuilt from the scores or settings by `check_text.py` |
| With centered Rabi, PPO minus the tracker was 0.3 points [−2.9, 3.4]. | rebuilt from the scores or settings by `check_text.py` |
| The bootstrap intervals for the two dither comparisons were narrower, [−12.5, −1.1] and [−14.1, −2.7], so their reading depends on the type of interval. The gain from dither was 24.1 points [16.1, 32.1], and all four joint-grid intervals excluded zero. | rebuilt from the scores or settings by `check_text.py` |
| One model caused most of the added spread (Table S8). | `supplement_tables.md` Table S8 |
| It reached 45.8% in the one-factor tests, while the other nine dither models of that set reached 74.5% to 81.3%. | rebuilt from the scores or settings by `check_text.py` |
| Without it, the standard deviation of the one-factor averages falls from 10.8 to 2.0 points. | rebuilt from the scores or settings by `check_text.py` |
| We kept it in all averages. | `supplement_tables.md` Table S8 |
| Among the 30 dither models in Table 3 it was the only one below 70%, which shows that training with these settings occasionally gives a much weaker model. | rebuilt from the scores or settings by `check_text.py` |
| New episodes alone did not improve the models: the interim averages were below the original ones for both probes and on both sets of tests. | `supplement_tables.md` Tables S3 to S5 |
| A planned comparison of paired models, on separate test episodes, found a clear drop only with centered Rabi (Supplement, Section S3). | `PAPERFIX/docs/PREREG_AMENDMENT_1.md` section D; `PAPERFIX/docs/amendment_2_revision/PREREG_AMENDMENT_2.md` section D; `run2/tables/supplement/tier2_D_paired.csv` |
| Of the four results, the one-factor lead of PPO with centered Rabi is the weakest. | `supplement_tables.md` Tables S3 to S5 |
| It was smaller in both later sets than in the original one. | `supplement_tables.md` Tables S3 to S5 |
| Without the nominal repeats it was 3.1 points [0.7, 5.5] with the original models, −1.4 [−4.4, 1.6] with the interim models and 0.8 [−0.9, 2.5] with the new ones. | rebuilt from the scores or settings by `check_text.py` |
| The readings in this section and the next were not planned. | first plan, `QRC_TESTER/qstudy/PREREG.md` and second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md` (no single-test comparisons) |
| They show where the averages come from and should not be taken as separate tests of a hypothesis. | first plan, `QRC_TESTER/qstudy/PREREG.md` and second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md` (no single-test comparisons) |
| The Supplement gives every score (Tables S9 to S13). | rebuilt from the scores or settings by `check_text.py` |
| PPO had a higher mean lock with dither than with centered Rabi in 33 of the 34 one-factor tests (Fig. 4). | rebuilt from the scores or settings by `check_text.py` |
| The exception was a Rabi rate of 10 kHz, twice the rate used in training, where the difference was −3.3 points [−21.9, 15.2]. | rebuilt from the scores or settings by `check_text.py` |
| The ten dither models ranged from 0.3% to 75.1% in that test. | rebuilt from the scores or settings by `check_text.py` |
| The nominal Bayesian tracker did better with dither in 30 tests. | rebuilt from the scores or settings by `check_text.py`; `supplement_tables.md` Tables S9 to S12 |
| Its exceptions were the three tests with an action delay, where centered Rabi was ahead by 1.6 to 3.2 points, and a Rabi rate of 2.5 kHz. | rebuilt from the scores or settings by `check_text.py` |
| At that rate the tracker held 33.5% with dither and 58.2% with centered Rabi. | rebuilt from the scores or settings by `check_text.py` |
| Given the true Rabi rate, the matched tracker held 95.3% with dither, so this loss came from assuming the wrong rate. | rebuilt from the scores or settings by `check_text.py` |
| Delayed actions changed the order of the controllers (Fig. 4d). | `supplement_tables.md` Tables S9 to S12 |
| With dither and a delay of one step, PPO held 60.6% [50.2, 71.0], the PID 53.9% and the nominal Bayesian tracker 36.0%. | rebuilt from the scores or settings by `check_text.py` |
| With two steps the values were 30.9% [22.0, 39.8], 17.2% and 13.3%, and with three steps 17.9% [11.6, 24.3], 14.1% and 9.5%. | rebuilt from the scores or settings by `check_text.py` |
| The PPO interval lay above the tracker at every delay, but above the PID only at two steps. | `supplement_tables.md` Tables S9 to S12 |
| None of the controllers was designed or trained for a delay. | `QRC_TESTER/qstudy/controllers.py` and `QRC_TESTER/qstudy/train_ppo.py` (action delay zero in training) |
| With centered Rabi and one step of delay, PPO held 0.4%. | rebuilt from the scores or settings by `check_text.py` |
| Fast drift was hard for every controller. | `supplement_tables.md` Tables S9 to S12 |
| At a drift step of 4 kHz, which is more than the 3 kHz that the drive can move in one step, PPO with dither held 6.7%, the PID 10.8% and the tracker 20.4%. | rebuilt from the scores or settings by `check_text.py` |
| A readout error of up to 10% changed the lock of PPO with dither by less than one point. | rebuilt from the scores or settings by `check_text.py` |
| At 20% it fell to 79.6% [65.8, 93.4], because two of the ten models dropped to 35.7% and 52.3% while the others stayed above 86%. | rebuilt from the scores or settings by `check_text.py` |
| With fewer or more shots than in training, PPO with dither held 85.0% with 64 shots, 92.1% with the nominal 1,024 and 92.5% with 16,384. | rebuilt from the scores or settings by `check_text.py` |
| Counted over the 34 tests with dither, the PPO interval was above the nominal Bayesian tracker in four tests: the three delays and the Rabi rate of 2.5 kHz. | rebuilt from the scores or settings by `check_text.py` |
| It was below the tracker in 28 tests and included its score in two. | rebuilt from the scores or settings by `check_text.py` |
| Against the PID it was above in one test, below in 29 and undecided in four. | rebuilt from the scores or settings by `check_text.py` |
| The mean of PPO with centered Rabi was above the tracker in 24 tests, seven of which are the nominal repeats. | rebuilt from the scores or settings by `check_text.py` |
| It was lower in the other ten: drift steps of 1 kHz and more, telegraph drift, readout errors of 10% and more, 16,384 shots, delays of one and three steps, and a Rabi rate of 2.5 kHz. | rebuilt from the scores or settings by `check_text.py` |
| On the joint grid, PPO gained from dither in all 25 conditions, by 1.5 to 52.9 points (Fig. 5a). | rebuilt from the scores or settings by `check_text.py` |
| The smallest gains came at a drift step of 4 kHz, where PPO held at most 6.4%. | rebuilt from the scores or settings by `check_text.py` |
| The largest came with the slowest drift and 20% readout error. | rebuilt from the scores or settings by `check_text.py` |
| There PPO held 88.4% with dither and 35.5% with centered Rabi. | rebuilt from the scores or settings by `check_text.py` |
| The nominal Bayesian tracker also gained in every condition, by 5.7 to 40.6 points. | rebuilt from the scores or settings by `check_text.py` |
| PPO with centered Rabi was ahead of the tracker in six of the 25 conditions, by 5.7 to 14.5 points (Fig. 5b). | rebuilt from the scores or settings by `check_text.py` |
| All six combine a drift step of 500 Hz or less with a readout error of 5% or less. | rebuilt from the scores or settings by `check_text.py` |
| In the other 19 conditions it was behind, by up to 34.5 points. | rebuilt from the scores or settings by `check_text.py` |
| The two sets of tests cover this region very differently. | `supplement_tables.md` Tables S9 to S12 |
| In 29 of the 34 one-factor tests, the drift step and the readout error lie in the region where PPO leads, while only six of the 25 joint conditions do. | rebuilt from the scores or settings by `check_text.py` |
| This helps to explain why the order of the two controllers differs between the sets. | `supplement_tables.md` Tables S9 to S12 |
| With dither, PPO was behind the tracker in all 25 conditions, by 0.2 to 18.5 points (Fig. 5c). | rebuilt from the scores or settings by `check_text.py` |
| The gap was at most 0.4 points with the slowest drift and up to 10% readout error, and it was widest at a drift step of 2 kHz and 20% readout error. | rebuilt from the scores or settings by `check_text.py` |
| PPO was also behind the PID in all 25 conditions, by 0.2 to 13.7 points. | rebuilt from the scores or settings by `check_text.py` |
| PPO held the lock more often with dither at all five tolerances and on both sets of tests (Fig. 6). | `supplement_tables.md` Table S6 |
| In the one-factor tests the gain was 22.8 points at ±0.5 kHz and 24.5 at ±1 kHz. | rebuilt from the scores or settings by `check_text.py` |
| It then narrowed to 11.6 points at ±2 kHz and 7.2 at ±5 kHz, as the lock with centered Rabi rose. | rebuilt from the scores or settings by `check_text.py` |
| The comparisons between controllers were more sensitive to the tolerance. | `supplement_tables.md` Table S6 |
| With dither, PPO and the tracker were level at ±2 kHz in the one-factor tests, with a difference of 0.2 points [−0.8, 1.2]. | rebuilt from the scores or settings by `check_text.py` |
| On the joint grid the gap between them grew with the tolerance, from 7.8 points at ±1 kHz to 10.7 at ±2 kHz and 16.2 at ±5 kHz. | rebuilt from the scores or settings by `check_text.py` |
| PPO had more errors above 5 kHz than the tracker there: | `supplement_tables.md` Table S6 |
| 22.6% of the steps against 6.3%. | rebuilt from the scores or settings by `check_text.py` |
| The one-factor lead of PPO with centered Rabi changed sign. | `supplement_tables.md` Table S6 |
| It was 2.6 points at ±1 kHz, −0.9 points [−1.7, −0.2] at ±2 kHz and −6.1 points at ±5 kHz. | rebuilt from the scores or settings by `check_text.py` |
| PPO kept the error very small more often than the tracker did, but it also had more errors above 5 kHz: | `supplement_tables.md` Table S6 |
| 11.3% of the steps against 5.1%. | rebuilt from the scores or settings by `check_text.py` |
| The results at ±2 kHz were planned for the new models, and those at the other three tolerances were not. | rebuilt from the scores or settings by `check_text.py` |
| The lock was saved only at these five tolerances, so we cannot compare the full distributions of the error. | keys of the score files |
| The follow-up asked whether dither has an advantage over measuring on only one side of the resonance. | `PAPERFIX_MANUSCRIPT/run2/docs/FLANK_PLAN.md`, `run2/tables/flank_followup.csv` |
| Averaged over its three settings, the nominal Bayesian tracker held 85.0% with dither, 63.2% with the fixed flank and 53.0% with centered Rabi (Fig. 7a). | rebuilt from the scores or settings by `check_text.py` |
| Dither led the flank by 21.8 points [21.6, 22.0]. | rebuilt from the scores or settings by `check_text.py` |
| Nearly all of this lead came from one setting. | `PAPERFIX_MANUSCRIPT/run2/docs/FLANK_PLAN.md`, `run2/tables/flank_followup.csv` |
| In the nominal condition, dither minus flank was −0.02 points [−0.09, 0.05], and with a drift step of 1 kHz it was 0.18 points [0.08, 0.28]. | rebuilt from the scores or settings by `check_text.py` |
| Both intervals lie within ±1 point, so the two probes were practically equal by the rule set in advance. | rebuilt from the scores or settings by `check_text.py`; `PAPERFIX_MANUSCRIPT/run2/docs/FLANK_PLAN.md`, `run2/tables/flank_followup.csv` |
| With 20% readout error the tracker held 91.8% with dither but only 26.5% with the flank, a difference of 65.2 points [64.6, 65.9]. | rebuilt from the scores or settings by `check_text.py` |
| In that setting the flank was also worse than centered Rabi, which held 58.2%. | rebuilt from the scores or settings by `check_text.py` |
| The tracker assumed 2% readout error in that setting. | rebuilt from the scores or settings by `check_text.py`; `PAPERFIX_MANUSCRIPT/final_closeout/S2_CONTROL_PLAN.md`, `final_closeout/s2` |
| When we gave it the true 20%, it held 94.4% with the flank and 94.5% with dither, and the difference shrank to 0.06 points [−0.03, 0.14] (Fig. 7b). | rebuilt from the scores or settings by `check_text.py` |
| For this tracker and these settings, the lead of dither over a fixed flank came from an uncalibrated readout. | `PAPERFIX_MANUSCRIPT/final_closeout/S2_CONTROL_PLAN.md`, `final_closeout/s2` |
| This repeat was added after we had seen the first result. | `PAPERFIX_MANUSCRIPT/final_closeout/S2_CONTROL_PLAN.md`, `final_closeout/s2` |
| PPO was never trained with the fixed flank, so we cannot say how it would compare. | `PAPERFIX_SEEDS/configs` and first plan, `QRC_TESTER/qstudy/PREREG.md` (no flank models) |

## 5_discussion.md

| Sentence | Evidence |
| --- | --- |
| In this benchmark, replacing the centered probe with a dither changed the average lock more than replacing PPO with a classical controller on the same probe. | Table 3, checked by `check_text.py` |
| The physics behind this is well known. | degen2017, cited two sentences later; eq. 5 |
| Because the response to a centered pulse is symmetric about the resonance (Eq. 5), a small shift changes the signal only in proportion to its square, and the sign of the shift is lost. | degen2017, cited two sentences later; eq. 5 |
| On the side of the line, the signal changes in proportion to the shift and keeps its sign [@degen2017]. | source opened: degen2017 |
| Dither takes half of its shots on each side, as optical clocks have long done [@nicholson2015; @ludlow2015]. | source opened: nicholson2015, ludlow2015 |
| Our comparison measures the size of this effect, and that of a change of controller, under the same simulated drift. | authors' own reading, worded as such |
| For a laboratory that wants to hold a drifting qubit on resonance, the results suggest checking whether the measurement shows the direction of a small error before replacing the controller. | authors' own reading, worded as such |
| We have not tested this on a device. | authors' own reading, worded as such |
| The direction can also be obtained from one side of the line. | ludlow2015, cited in the next sentence |
| In clocks this would be enough in principle, but probing both sides makes the lock insensitive to slow changes in the probe intensity, the line width and the detection efficiency [@ludlow2015]. | source opened: ludlow2015 |
| Our follow-up showed a similar pattern for the readout. | `PAPERFIX_MANUSCRIPT/final_closeout/S2_CONTROL_PLAN.md`, `final_closeout/s2` |
| When the readout error was the 2% that the Bayesian tracker assumed, the flank and the dither were practically equal. When it was 20%, the lock fell to 26.5% with the flank but stayed at 91.8% with dither. | rebuilt from the scores or settings by `check_text.py` |
| @berritta2025 describe a related effect in simulations of a Bayesian frequency estimator: when errors of state preparation and measurement were left out of its model, some estimation errors became very large, and using the correct values made such cases rarer. | source opened: berritta2025 |
| A fixed flank with a calibrated readout may therefore be a workable alternative to dither, although we tested it only with the Bayesian tracker and in three settings. | `PAPERFIX_MANUSCRIPT/final_closeout/S2_CONTROL_PLAN.md`, `final_closeout/s2` |
| On average, PPO with dither did not reach the classical controllers. | Table 3, checked by `check_text.py` |
| This does not show that reinforcement learning is unsuited to such tasks, because the benchmark leaves little to improve: the better classical controller came within 1.1 points of the oracle. | rebuilt from the scores or settings by `check_text.py`; authors' own reading, worded as such |
| The benchmark may also favor the tracker, which in the nominal condition assumes the same drift, line shape and readout error as the simulator. | `QRC_TESTER/qstudy/controllers.py` BayesTracker nominal assumptions |
| The single tests fit this explanation only in part, and none was designed to test it. | `supplement_tables.md` Tables S9 and S10 |
| With dither, PPO was ahead of the tracker in the tests with an action delay, which the tracker does not model, and at a Rabi rate of 2.5 kHz, where the tracker assumes twice the true rate. | rebuilt from the scores or settings by `check_text.py` |
| At a Rabi rate of 10 kHz its assumption was also wrong, yet the tracker held 86.9% and PPO 32.4%. | rebuilt from the scores or settings by `check_text.py` |
| The PID makes no such assumptions and was still ahead of PPO on both sets of tests, so a matching model can be only part of the reason. | Table 3, checked by `check_text.py` |
| With a delay of one step, PPO held 60.6%, and the oracle, which also ignores the delay, held only 35.9%. | rebuilt from the scores or settings by `check_text.py` |
| PPO was therefore ahead of controllers that were not built for delays. | `supplement_tables.md` Tables S9 and S10 |
| We did not test a tracker or a PID designed for them. | `QRC_TESTER/qstudy/controllers.py` (no model of the delay) |
| With centered Rabi, even a simple hill-climbing rule came within 2.8 points of PPO on both sets of tests (Supplement, Section S7). | rebuilt from the scores or settings by `check_text.py` |
| Simple rules are a useful reference for learned controllers, as others have found for standard control tasks [@mania2018]. | source opened: mania2018 |
| Studies of other tasks also report mixed results. | borah2021, reuer2023, baum2021 and fiderer2021 in the following sentences |
| In simulated cooling of a double-well system, an agent and a Bayesian feedback rule reached similar fidelities when both were given an ideal estimate of the state, but the agent did much better when both received the noisy measurement signal [@borah2021]. | source opened: borah2021 |
| In an experiment on qubit initialization, a trained agent matched simple threshold rules that are close to optimal when the readout is strong, and agents with memory needed fewer measurement rounds than such rules when it is weak [@reuer2023]. | source opened: reuer2023 |
| In gate design on a superconducting processor, deep reinforcement learning did about as well as other black-box optimizers or slightly better [@baum2021], and in simulated frequency estimation with dephasing, neural networks that choose the measurement times outperformed established rules [@fiderer2021]. | source opened: baum2021, fiderer2021 |
| These tasks differ from ours, so the numbers cannot be compared. | authors' own reading, worded as such |
| Models trained with the same settings did not all perform alike. | `supplement_tables.md` Table S8 |
| Of the 30 dither models, one reached only 45.8% in the one-factor tests, while the other 29 reached 72.0% to 81.6%. | rebuilt from the scores or settings by `check_text.py` |
| Such variation between random seeds is known in reinforcement learning [@henderson2018]. | source opened: henderson2018 |
| In our interim set, one weak model out of ten was enough to make two of the comparisons with dither uncertain. | `supplement_tables.md` Table S8 |
| The validation step did not prevent this, because it chose among the versions of one run and never between runs. | `QRC_TESTER/qstudy/train_ppo.py` ValCallback, line 64 |
| We suggest training several models and testing each one before use. | authors' own reading, worded as such |
| All PPO models in the main text were trained in the nominal condition only. | `QRC_TESTER/qstudy/configs`, `PAPERFIX_SEEDS/configs` |
| In robotics, randomizing the simulator during training has helped networks trained on simulated images to work on real ones [@tobin2017]. | source opened: tobin2017 |
| Two variants of this kind scored lower than plain PPO in our first set of models. | `supplement_tables.md` Table S1; `PAPERFIX/docs/CORRECTION_DR_2026-12-23.md` |
| However, those models were trained on replayed episodes, and their training had further faults (Supplement, Section S1). | `supplement_tables.md` Table S1; `PAPERFIX/docs/CORRECTION_DR_2026-12-23.md` |
| We therefore cannot say whether such training helps when it is done correctly. | `supplement_tables.md` Table S1; `PAPERFIX/docs/CORRECTION_DR_2026-12-23.md` |
| All results come from one simulated qubit with an analytic line shape, and the 100 µs pulse has no decoherence. | rebuilt from the scores or settings by `check_text.py` |
| In a recent study, two superconducting qubits had average relaxation times of about 0.17 ms [@berritta2026a], so relaxation during such a pulse would not be negligible for them. | rebuilt from the scores or settings by `check_text.py`; source opened: berritta2026a |
| The drift settings were chosen for the benchmark without fitting them to a device. | first plan, `QRC_TESTER/qstudy/PREREG.md` (drift values set in the plan) |
| Measured changes can be larger: in one superconducting qubit they ranged from 5 to 140 kHz [@schlor2019], while our telegraph drift jumps by 3 kHz. | rebuilt from the scores or settings by `check_text.py`; source opened: schlor2019 |
| For these reasons the lock values should not be read as predictions for hardware. | `QRC_TESTER/qstudy/envs.py` and Methods 3.1 and 3.2 |
| We matched the number of shots but not the measurement time, and the drift per step does not grow with the number of shots. | `QRC_TESTER/qstudy/envs.py` and Methods 3.1 and 3.2 |
| Both sides of the dither also see the same frequency, although a real qubit could drift between them. | `QRC_TESTER/qstudy/envs.py` and Methods 3.1 and 3.2 |
| In optical clocks that use Rabi pulses, always probing the two sides in the same order can bias the lock when the noise is correlated in time [@lindvall2023]. | source opened: lindvall2023 |
| Our simulation cannot show such errors. | `QRC_TESTER/qstudy/envs.py` and Methods 3.1 and 3.2 |
| We used one learning algorithm and one network size. | `QRC_TESTER/qstudy/configs`, `PAPERFIX_SEEDS/configs` |
| PPO was tuned with the dither probe only, which may favor dither when the probes are compared, and it was not trained with the fixed flank. | `MiniProject_Sem4/qstudy/docs/tuning.md` |
| The reward uses the true error, which a laboratory does not have. | `QRC_TESTER/qstudy/envs.py` step(), line 300 |
| Reinforcement learning can also be trained on measurement outcomes [@sivak2022; @reuer2023], but we did not test this with PPO. | source opened: sivak2022, reuer2023 |
| The three sets of models were scored on the same test episodes, and the averages give every test equal weight, however often such conditions occur in practice. | Methods 3.6 |
| This matters most for the comparison of PPO and the tracker with centered Rabi, whose direction changed between the two sets of tests. | Table 3, checked by `check_text.py` |

## 6_conclusion.md

| Sentence | Evidence |
| --- | --- |
| We compared probes and controllers for keeping a simulated qubit on resonance while its frequency drifts. | Methods and Table 3, checked by `check_text.py` |
| Changing from a centered Rabi probe to a two-point dither raised the average lock of PPO within ±1 kHz by 24.5 points in the one-factor tests and by 20.2 points on the joint grid. | rebuilt from the scores or settings by `check_text.py` |
| With dither, PPO remained behind a nominal Bayesian tracker and a configured PID, by 2.5 to 7.8 points. | rebuilt from the scores or settings by `check_text.py` |
| With centered Rabi, the order of PPO and the tracker differed between the two sets of tests. | Methods and Table 3, checked by `check_text.py` |
| The values come from ten newly trained models per probe that share no training data, and they agree in direction with those of the original models. | second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md`, `logs/seed_check_*.json`; `supplement_tables.md` Tables S3 and S4 |
| For the tracker, a fixed flank matched the dither as long as the readout error was known. | `PAPERFIX_MANUSCRIPT/final_closeout/S2_CONTROL_PLAN.md`, `final_closeout/s2` |
| These results hold for simulation only. | authors' own reading, worded as such |
| The next step is to repeat the comparison on a device with equal measurement time. | authors' own reading, worded as such |
| In simulation, PPO could also be trained with the fixed flank, and with a reward taken from the measurements instead of the true error. | authors' own reading, worded as such |

## 7_supplement.md

| Sentence | Evidence |
| --- | --- |
| As in the main text, all scores are the lock within ±1 kHz unless another tolerance is named, and differences are in percentage points. | describes the paper itself |
| The first plan was fixed on 15 October 2026 and the second on 23 December 2026 (Section 3.7 of the main text). | rebuilt from the scores or settings by `supplement_tables.py` |
| We departed from the first plan in eight ways: | describes the paper itself |
| Each training simulator replayed one episode, and models with neighboring seeds shared most of these episodes. | `PAPERFIX/docs/PREREG_AMENDMENT_1.md`; `QRC_TESTER/qstudy/envs.py` reset(), line 131 |
| This concerns every PPO model of the first plan, including the variants in Section S2. | `PAPERFIX/docs/PREREG_AMENDMENT_1.md`; `QRC_TESTER/qstudy/envs.py` reset(), line 131 |
| In the test with Ornstein–Uhlenbeck drift, the PID controller used gains tuned for that type of drift. | `MiniProject_Sem4/qstudy/docs/tuning.md` and the sealed configuration files |
| The two variants with randomized training were first scored with the randomization still switched on. | `PAPERFIX/docs/CORRECTION_DR_2026-12-23.md` |
| Their episodes therefore had random conditions instead of those of each test. | `PAPERFIX/docs/CORRECTION_DR_2026-12-23.md` |
| We found this on 23 December 2026 and repeated all 2,058 evaluations with the same models and episodes. | rebuilt from the scores or settings by `supplement_tables.py` |
| This paper uses only the corrected scores. | describes the paper itself |
| The correction changed comparison 7 of Table S2 from −15.4 to −10.1 points and comparison 8 from 10.3 to 13.9 points. | rebuilt from the scores or settings by `supplement_tables.py` |
| Two related faults remain, because they can only be removed by training again. | `PAPERFIX/docs/CORRECTION_DR_2026-12-23.md` |
| The saved version of each model was chosen on one set of random conditions instead of the four intended ones. | `PAPERFIX/docs/CORRECTION_DR_2026-12-23.md` |
| Each of the eight simulators also kept one random condition throughout training, because episodes were replayed. | `PAPERFIX/docs/CORRECTION_DR_2026-12-23.md` |
| Both also concern the combined variant. | `PAPERFIX/docs/CORRECTION_DR_2026-12-23.md` |
| The main text gives t and Welch intervals, which the second plan specified, and no correction for multiple comparisons. | first plan, `QRC_TESTER/qstudy/PREREG.md`, lines 21 to 26; second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md` |
| Table S2 gives the tests of the first plan. | describes the paper itself |
| The first plan allowed one evaluation on the test episodes. | first plan, `QRC_TESTER/qstudy/PREREG.md`, line 17 ("used once"); second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md`; `PAPERFIX/docs/CORRECTION_DR_2026-12-23.md` |
| The corrected scores in item 3 and the scores of the interim and new models used the same episodes again. | first plan, `QRC_TESTER/qstudy/PREREG.md`, line 17 ("used once"); second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md`; `PAPERFIX/docs/CORRECTION_DR_2026-12-23.md` |
| A set of test runs that was meant to use Qiskit Aer used our own simulator by mistake. | `PAPERFIX/docs` and `final_closeout` records on the Aer flag; `supplement_tables.md` Table S14 |
| We do not use these runs. | describes the paper itself |
| The check in Section S8 was done later with Qiskit Aer itself. | `PAPERFIX/docs` and `final_closeout` records on the Aer flag; `supplement_tables.md` Table S14 |
| The first plan also listed a second grid, which varied the number of shots and the coherence time. | first plan, `QRC_TESTER/qstudy/PREREG.md`, line 14; `QRC_TESTER/qstudy/qphysics.py` (the coherence time enters only the Ramsey functions) |
| The coherence time has no effect on centered Rabi or dither in our simulator, so for these probes the grid only repeats the tests of the number of shots. | first plan, `QRC_TESTER/qstudy/PREREG.md`, line 14; `QRC_TESTER/qstudy/qphysics.py` (the coherence time enters only the Ramsey functions) |
| We do not report it. | describes the paper itself |
| The first plan also listed other measures: the root mean square, the median and the 95th percentile of the error, the rate of lost lock and the mean reward. | rebuilt from the scores or settings by `supplement_tables.py`; first plan, `QRC_TESTER/qstudy/PREREG.md`; keys of the files in `QRC_TESTER/scores` |
| We report only the lock. | describes the paper itself |
| The score files of the first plan contain the other measures. | first plan, `QRC_TESTER/qstudy/PREREG.md`; keys of the files in `QRC_TESTER/scores` |
| Three faults in the exploratory runs were found and repaired before the first plan was fixed, and the runs concerned were repeated. | `MiniProject_Sem4/qstudy/docs/03_session_handover.md`, section 6 (A8, A10) and M2; first plan, `QRC_TESTER/qstudy/PREREG.md`, item 6 of the frozen list |
| The gradual form of randomized training had not been applied, all tests of the readout error had used the same value, and the nominal Bayesian tracker had received the true drift step. | `MiniProject_Sem4/qstudy/docs/03_session_handover.md`, section 6 (A8, A10) and M2; first plan, `QRC_TESTER/qstudy/PREREG.md`, item 6 of the frozen list |
| The project also includes studies of other questions, such as the transfer of models between simulated devices. | `PAPERFIX/docs/PREREG_AMENDMENT_1.md` to `_4.md` |
| They are not part of this paper. | describes the paper itself |
| **Ramsey probe.** This probe takes two Ramsey measurements [@degen2017] of 512 shots each, with a waiting time $\tau$ of 50 µs. | rebuilt from the scores or settings by `supplement_tables.py`; source opened: degen2017 |
| The phases of their last pulses differ, so that one fraction follows the cosine of $2\pi\Delta\tau$ and the other the sine. | rebuilt from the scores or settings by `supplement_tables.py` |
| The contrast is $\exp(-\tau/T_2)$ with a coherence time $T_2$ of 200 µs. | rebuilt from the scores or settings by `supplement_tables.py` |
| Together the two fractions give the size and the direction of errors up to ±10 kHz. | `QRC_TESTER/qstudy/qphysics.py` ramsey_p, ramsey_phase, lines 29 to 42 (50 µs delay: unambiguous within ±10 kHz) |
| PPO receives both fractions and the phase calculated from them. | `QRC_TESTER/qstudy/envs.py` obs(), line 259 |
| The one-factor average for this probe covers 40 tests: the three tests of the Rabi rate are replaced by three waiting times from 25 to 100 µs and six coherence times from 25 µs to infinity. | rebuilt from the scores or settings by `supplement_tables.py` |
| **PPO variants.** The first plan included four changes to plain PPO. | first plan, `QRC_TESTER/qstudy/PREREG.md`, lines 21 and 33 to 37 |
| In the variant with memory, the agent sees the last eight steps through a gated recurrent unit [@cho2014] with 64 units, a form chosen from four in exploratory runs. | source opened: cho2014; first plan, `QRC_TESTER/qstudy/PREREG.md`, lines 21 and 33 to 37 |
| In the variant with tracker inputs, it also receives the estimate of the nominal Bayesian tracker, relative to the drive, and its standard deviation. | `QRC_TESTER/qstudy/envs.py` obs(), line 259 |
| Randomized training follows an idea from robotics, where the simulator is varied during training [@tobin2017]. | source opened: tobin2017 |
| Each training simulator draws the shots per step (64 to 4,096), the two readout errors (up to 5% and 8%), the drift step (250 to 1,500 Hz), the type of drift, the delay (0 to 2 steps) and the control resolution (8, 10 or 12 bits) at random. | rebuilt from the scores or settings by `supplement_tables.py` |
| The coherence time is drawn as well, which has no effect with dither. | `QRC_TESTER/qstudy/envs.py` _dr_sample, lines 96 to 118; `QRC_TESTER/qstudy/train_ppo.py` CurriculumCallback, line 168 |
| In the gradual form, the conditions move from the nominal values to the drawn ones over the first half of training. | `QRC_TESTER/qstudy/envs.py` _dr_sample, lines 96 to 118; `QRC_TESTER/qstudy/train_ppo.py` CurriculumCallback, line 168 |
| The combined variant has the memory, the tracker inputs and gradual randomization. | first plan, `QRC_TESTER/qstudy/PREREG.md`, lines 21 and 33 to 37 |
| All variants used the learning rate and discount factor chosen for plain PPO with dither. | first plan, `QRC_TESTER/qstudy/PREREG.md`, lines 21 and 33 to 37 |
| **Results.** No variant scored higher than plain PPO with the same probe (Table S1). | `supplement_tables.md` Tables S1 and S2 |
| In the planned comparisons, memory lowered the average with centered Rabi by 13.3 points, and the tracker inputs and gradual randomization lowered the average with dither by 10.0 and 10.1 points (Table S2). | rebuilt from the scores or settings by `supplement_tables.py` |
| Gradual randomization scored 13.9 points higher than immediate randomization. | rebuilt from the scores or settings by `supplement_tables.py` |
| Plain PPO scored 2.2 points lower with Ramsey than with dither. | rebuilt from the scores or settings by `supplement_tables.py` |
| The bootstrap interval just excludes zero, but the corrected rank test does not indicate a difference (*p* = 0.27), and the two averages cover different tests. | `supplement_tables.md` Tables S1 and S2 |
| Without the six tests of the coherence time, the average with Ramsey was 74.5%. | rebuilt from the scores or settings by `supplement_tables.py` |
| As with dither, both classical controllers were ahead of PPO: the nominal Bayesian tracker reached 81.0% and the configured PID 82.6%, against 74.9% for PPO. | rebuilt from the scores or settings by `supplement_tables.py` |
| These results describe the trained models, and we would not extend them to the methods in general. All of the models were trained on replayed episodes, and randomized training had the further faults listed in Section S1. | Section S1 of the Supplement; `PAPERFIX/docs/CORRECTION_DR_2026-12-23.md` |
| We did not test why the variants scored lower. | describes the paper itself |
| **Tests.** The first plan specified the rank test of @mann1947, Cliff's delta as the size of the effect [@cliff1993], bootstrap intervals [@efron1979] and the correction of @holm1979 for eight comparisons. | source opened: mann1947, cliff1993, efron1979, holm1979 |
| Tables S3 and S4 give the four comparisons of the main text for all three sets of models, and Table S5 gives the bootstrap intervals. | rebuilt from the scores or settings by `supplement_tables.py` |
| Table S6 gives the averages at all five tolerances. | describes the paper itself |
| Table S7 gives the nominal condition, the other outcome named in the first plan. | describes the paper itself |
| That plan set no comparisons for it, so the differences there are descriptive. | first plan, `QRC_TESTER/qstudy/PREREG.md`, lines 21 and 33 to 37 |
| The amendments of November 2026 planned a different comparison for the interim set. | rebuilt from the scores or settings by `supplement_tables.py`; `PAPERFIX/docs/PREREG_AMENDMENT_1.md` section D; `PAPERFIX/docs/amendment_2_revision/PREREG_AMENDMENT_2.md` section D; `run2/tables/supplement/tier2_D_paired.csv` |
| Each interim model was paired with the original model of the same seed, for dither, centered Rabi and Ramsey, and both were scored on a separate set of test episodes. | `PAPERFIX/docs/PREREG_AMENDMENT_1.md` section D; `PAPERFIX/docs/amendment_2_revision/PREREG_AMENDMENT_2.md` section D; `run2/tables/supplement/tier2_D_paired.csv` |
| Training with new episodes changed the one-factor average by −1.4 points [−9.1, 3.7] with dither, by −4.7 points [−7.4, −1.9] with centered Rabi and by −1.8 points [−6.1, 2.2] with Ramsey. | rebuilt from the scores or settings by `supplement_tables.py` |
| The brackets are bootstrap intervals over the ten pairs. | `PAPERFIX/docs/PREREG_AMENDMENT_1.md` section D; `PAPERFIX/docs/amendment_2_revision/PREREG_AMENDMENT_2.md` section D; `run2/tables/supplement/tier2_D_paired.csv` |
| After correction for the three comparisons [@holm1979], an exact sign-flip test found a difference only with centered Rabi (*p* = 0.04; dither *p* = 0.94, Ramsey *p* = 0.91). | rebuilt from the scores or settings by `supplement_tables.py`; source opened: holm1979 |
| The first plan also included a simple rule for centered Rabi. | first plan, `QRC_TESTER/qstudy/PREREG.md`, lines 21 and 33 to 37 |
| It moves the drive by 1 kHz per step in one direction and reverses when the measured fraction falls by more than 0.02. | rebuilt from the scores or settings by `supplement_tables.py` |
| It averaged 51.3% in the one-factor tests and 35.3% on the joint grid. | rebuilt from the scores or settings by `supplement_tables.py` |
| PPO with the same probe was ahead of it by 2.8 points [1.1, 4.5] and 0.3 points [−1.5, 2.0]. | rebuilt from the scores or settings by `supplement_tables.py` |
| Tables S10 and S13 give its score in every test. | rebuilt from the scores or settings by `supplement_tables.py` |
| This comparison was not planned. | first plan, `QRC_TESTER/qstudy/PREREG.md` and second plan, `PAPERFIX_SEEDS/ANALYSIS_PLAN.md` (not in their lists) |
| Our simulator calculates the probability of each outcome and draws the counts from a binomial distribution. | `QRC_TESTER/qstudy/qphysics.py` sample_counts, line 39; `supplement_tables.md` Table S14 |
| To check this code, we ran the same measurements as circuits in Qiskit Aer 0.14.2, the simulator that belongs to Qiskit [@javadi2024]. | rebuilt from the scores or settings by `supplement_tables.py`; source opened: javadi2024 |
| Both use the same model of the pulses and the readout, so the check covers our implementation but not the physical assumptions. | `QRC_TESTER/qstudy/qphysics.py` sample_counts, line 39; `supplement_tables.md` Table S14 |
| We first compared single measurements at 11 detunings between −25 and 25 kHz, with 200 repeats of each. | rebuilt from the scores or settings by `supplement_tables.py` |
| For the three probes this gives 55 comparisons. | rebuilt from the scores or settings by `supplement_tables.py` |
| The mean fractions differed by at most 0.004, and all intervals lay within the margin of ±0.02 set in advance. | rebuilt from the scores or settings by `supplement_tables.py` |
| We then ran the full control loop in the nominal condition. | `QRC_TESTER/qstudy/qphysics.py` sample_counts, line 39; `supplement_tables.md` Table S14 |
| All differences in lock were at most 0.13 points, and all intervals lay within the margin of ±5 points set in advance (Table S14). | rebuilt from the scores or settings by `supplement_tables.py` |
