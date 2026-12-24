# Supplementary information

As in the main text, all scores are the lock within ±1 kHz unless another tolerance is named, and differences are in percentage points.

# S1 Departures from the plans

The first plan was fixed on 15 October 2026 and the second on 23 December 2026 (Section 3.7 of the main text). We departed from the first plan in eight ways:

1. Each training simulator replayed one episode, and models with neighboring seeds shared most of these episodes. This concerns every PPO model of the first plan, including the variants in Section S2.
2. In the test with Ornstein–Uhlenbeck drift, the PID controller used gains tuned for that type of drift.
3. The two variants with randomized training were first scored with the randomization still switched on. Their episodes therefore had random conditions instead of those of each test. We found this on 23 December 2026 and repeated all 2,058 evaluations with the same models and episodes. This paper uses only the corrected scores. The correction changed comparison 7 of Table S2 from −15.4 to −10.1 points and comparison 8 from 10.3 to 13.9 points. Two related faults remain, because they can only be removed by training again. The saved version of each model was chosen on one set of random conditions instead of the four intended ones. Each of the eight simulators also kept one random condition throughout training, because episodes were replayed. Both also concern the combined variant.
4. The main text gives t and Welch intervals, which the second plan specified, and no correction for multiple comparisons. Table S2 gives the tests of the first plan.
5. The first plan allowed one evaluation on the test episodes. The corrected scores in item 3 and the scores of the interim and new models used the same episodes again.
6. A set of test runs that was meant to use Qiskit Aer used our own simulator by mistake. We do not use these runs. The check in Section S8 was done later with Qiskit Aer itself.
7. The first plan also listed a second grid, which varied the number of shots and the coherence time. The coherence time has no effect on centered Rabi or dither in our simulator, so for these probes the grid only repeats the tests of the number of shots. We do not report it.
8. The first plan also listed other measures: the root mean square, the median and the 95th percentile of the error, the rate of lost lock and the mean reward. We report only the lock. The score files of the first plan contain the other measures.

Three faults in the exploratory runs were found and repaired before the first plan was fixed, and the runs concerned were repeated. The gradual form of randomized training had not been applied, all tests of the readout error had used the same value, and the nominal Bayesian tracker had received the true drift step.

The project also includes studies of other questions, such as the transfer of models between simulated devices. They are not part of this paper.

# S2 Ramsey probe and PPO variants

**Ramsey probe.** This probe takes two Ramsey measurements [@degen2017] of 512 shots each, with a waiting time $\tau$ of 50 µs. The phases of their last pulses differ, so that one fraction follows the cosine of $2\pi\Delta\tau$ and the other the sine. The contrast is $\exp(-\tau/T_2)$ with a coherence time $T_2$ of 200 µs. Together the two fractions give the size and the direction of errors up to ±10 kHz. PPO receives both fractions and the phase calculated from them. The one-factor average for this probe covers 40 tests: the three tests of the Rabi rate are replaced by three waiting times from 25 to 100 µs and six coherence times from 25 µs to infinity.

**PPO variants.** The first plan included four changes to plain PPO. In the variant with memory, the agent sees the last eight steps through a gated recurrent unit [@cho2014] with 64 units, a form chosen from four in exploratory runs. In the variant with tracker inputs, it also receives the estimate of the nominal Bayesian tracker, relative to the drive, and its standard deviation.

Randomized training follows an idea from robotics, where the simulator is varied during training [@tobin2017]. Each training simulator draws the shots per step (64 to 4,096), the two readout errors (up to 5% and 8%), the drift step (250 to 1,500 Hz), the type of drift, the delay (0 to 2 steps) and the control resolution (8, 10 or 12 bits) at random. The coherence time is drawn as well, which has no effect with dither. In the gradual form, the conditions move from the nominal values to the drawn ones over the first half of training. The combined variant has the memory, the tracker inputs and gradual randomization. All variants used the learning rate and discount factor chosen for plain PPO with dither.

**Results.** No variant scored higher than plain PPO with the same probe (Table S1). In the planned comparisons, memory lowered the average with centered Rabi by 13.3 points, and the tracker inputs and gradual randomization lowered the average with dither by 10.0 and 10.1 points (Table S2). Gradual randomization scored 13.9 points higher than immediate randomization.

{{table S1}}

Plain PPO scored 2.2 points lower with Ramsey than with dither. The bootstrap interval just excludes zero, but the corrected rank test does not indicate a difference (*p* = 0.27), and the two averages cover different tests. Without the six tests of the coherence time, the average with Ramsey was 74.5%. As with dither, both classical controllers were ahead of PPO: the nominal Bayesian tracker reached 81.0% and the configured PID 82.6%, against 74.9% for PPO.

These results describe the trained models, and we would not extend them to the methods in general. All of the models were trained on replayed episodes, and randomized training had the further faults listed in Section S1. We did not test why the variants scored lower.

**Tests.** The first plan specified the rank test of @mann1947, Cliff's delta as the size of the effect [@cliff1993], bootstrap intervals [@efron1979] and the correction of @holm1979 for eight comparisons.

{{table S2}}

# S3 Planned comparisons in all sets of models

Tables S3 and S4 give the four comparisons of the main text for all three sets of models, and Table S5 gives the bootstrap intervals. Table S6 gives the averages at all five tolerances. Table S7 gives the nominal condition, the other outcome named in the first plan. That plan set no comparisons for it, so the differences there are descriptive.

The amendments of November 2026 planned a different comparison for the interim set. Each interim model was paired with the original model of the same seed, for dither, centered Rabi and Ramsey, and both were scored on a separate set of test episodes. Training with new episodes changed the one-factor average by −1.4 points [−9.1, 3.7] with dither, by −4.7 points [−7.4, −1.9] with centered Rabi and by −1.8 points [−6.1, 2.2] with Ramsey. The brackets are bootstrap intervals over the ten pairs. After correction for the three comparisons [@holm1979], an exact sign-flip test found a difference only with centered Rabi (*p* = 0.04; dither *p* = 0.94, Ramsey *p* = 0.91).

{{table S3}}

{{table S4}}

{{table S5}}

{{table S6}}

{{table S7}}

# S4 Scores of single models

{{table S8}}

# S5 One-factor tests

{{table S9}}

{{table S10}}

{{table S11}}

# S6 Joint grid

{{table S12}}

{{table S13}}

# S7 Hill climbing

The first plan also included a simple rule for centered Rabi. It moves the drive by 1 kHz per step in one direction and reverses when the measured fraction falls by more than 0.02. It averaged 51.3% in the one-factor tests and 35.3% on the joint grid. PPO with the same probe was ahead of it by 2.8 points [1.1, 4.5] and 0.3 points [−1.5, 2.0]. Tables S10 and S13 give its score in every test. This comparison was not planned.

# S8 Check with Qiskit Aer

Our simulator calculates the probability of each outcome and draws the counts from a binomial distribution. To check this code, we ran the same measurements as circuits in Qiskit Aer 0.14.2, the simulator that belongs to Qiskit [@javadi2024]. Both use the same model of the pulses and the readout, so the check covers our implementation but not the physical assumptions.

We first compared single measurements at 11 detunings between −25 and 25 kHz, with 200 repeats of each. For the three probes this gives 55 comparisons. The mean fractions differed by at most 0.004, and all intervals lay within the margin of ±0.02 set in advance. We then ran the full control loop in the nominal condition. All differences in lock were at most 0.13 points, and all intervals lay within the margin of ±5 points set in advance (Table S14).

{{table S14}}
