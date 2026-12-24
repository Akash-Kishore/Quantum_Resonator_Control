# 3 Methods

## 3.1 Tracking task

We simulate one qubit whose transition frequency drifts, and a controller that tries to keep the drive on resonance. All frequencies are offsets from a fixed nominal frequency. At step $t$ the qubit has the true offset $x_t$, the drive has the offset $u_t$, and the tracking error is

$$e_t = x_t - u_t$$ {#1}

Each step follows the same order (Fig. 1a). From the measurements made so far, the controller chooses an action $a_t$ between −1 and 1, which moves the drive by up to $\Delta_{\max} = 3$ kHz:

$$u_t = Q\left( u_{t-1} + \Delta_{\max} a_t \right)$$ {#2}

Here $Q$ rounds to the resolution of a 12-bit control over ±25 kHz, which is 12.2 Hz, and limits the result to that range. The qubit then drifts, and the probe measures it with the new error $e_t$. In the nominal condition the drift is a random walk,

$$x_t = x_{t-1} + \sigma \xi_t, \qquad \xi_t \sim \mathcal{N}(0, 1)$$ {#3}

with a step size $\sigma$ of 500 Hz, also limited to ±25 kHz. Table 1 lists the other nominal settings and types of drift. Diffusion like that of a random walk [@shulman2014], 1/f noise [@burnett2019] and telegraph switching [@schlor2019] have been observed in the frequencies of solid-state qubits. The other two types are added as further test cases. Because the qubit drifts after the drive has moved, a controller that knew $x_{t-1}$ exactly would still be left with one drift step of error.

An episode has 200 steps and starts with the drive at zero, the qubit at a random offset within ±5 kHz, and one measurement. The first 20 steps are left out of every score. The main outcome is the lock, the share of the remaining 180 steps with an error within ±1 kHz:

$$L = \frac{1}{180} \sum_{t=21}^{200} \mathbb{1}\left( \left| e_t \right| \leq 1\ \mathrm{kHz} \right)$$ {#4}

## 3.2 Probes

Every probe uses the same rectangular π pulse. For a drive detuned by $\Delta$ and a Rabi rate $\Omega$, both in hertz, Rabi's solution gives the excitation probability [@degen2017]

$$P(\Delta) = \frac{\Omega^2}{\Omega^2 + \Delta^2} \sin^2\left( \frac{\pi}{2} \sqrt{1 + \frac{\Delta^2}{\Omega^2}} \right)$$ {#5}

Readout errors change this to $p = \varepsilon_{01} + (1 - \varepsilon_{01} - \varepsilon_{10}) P$, where $\varepsilon_{01}$ is the chance of reading 1 from state 0 and $\varepsilon_{10}$ the chance of reading 0 from state 1. Both are 2% in the nominal condition. The counts are binomial draws with probability $p$.

{{figure 1}}

We compare three ways to spend the shots of one step (Fig. 1b). Centered Rabi takes all 1,024 shots at the drive frequency, so $\Delta = e_t$. The two-point dither takes 512 shots with the drive shifted by $+\delta$ and 512 with it shifted by $-\delta$, where $\delta = 2.5$ kHz. The difference between the two measured fractions gives the direction of the error (Fig. 1c). Two-sided probing of this kind is long established in optical clocks [@nicholson2015; @ludlow2015].

The third probe, the fixed flank, takes all 1,024 shots with the drive shifted by $+\delta$. It was tested only with the Bayesian tracker, in the follow-up described in Section 3.6.

To compare the probes without a controller, we calculate the Fisher information about the error in one shot. It sets the lower bound on the uncertainty of any unbiased estimate [@degen2017]. For a readout of 0 or 1 it is

$$I(e) = \frac{1}{p\,(1 - p)} \left( \frac{\partial p}{\partial e} \right)^2$$ {#6}

For dither, $I$ is the average over its two sides. The result in Fig. 1d describes the measurement alone and does not show what a trained controller uses.

The measurement model is idealized. The pulse has no relaxation, dephasing or amplitude error, and at the nominal Rabi rate of 5 kHz it lasts 100 µs, so real qubits would need coherence times well above that for the model to hold. The drift per step is fixed, which means that a test with more shots does not include the extra drift that a longer measurement would allow. We also match the number of shots rather than the measurement time. The pulses alone take 0.1 s per step at 1,024 shots, before any reset, readout or frequency switching.

::: {custom-style="Table Caption"}
**Table 1** Nominal settings and the values used in the one-factor tests
:::

| Setting | Nominal | Values tested |
|:------------------|:-------------|:---------------------------------------------------|
| Type of drift | Random walk | Random walk, Ornstein–Uhlenbeck^a^, 1/f-like^b^, telegraph^c^, sinusoidal^d^ |
| Drift step $\sigma$ | 500 Hz | 250, 500, 1,000, 2,000, 4,000 Hz |
| Readout error, both directions | 2% | 0, 2, 5, 10, 20% |
| Shots per step | 1,024 | 64, 128, 256, 512, 1,024, 4,096, 16,384 |
| Action delay | 0 steps | 0, 1, 2, 3 steps |
| Control resolution | 12 bits | 6, 8, 10, 12, 16 bits |
| Rabi rate $\Omega$ | 5 kHz | 2.5, 5, 10 kHz |
| Probe shift $\delta$ | 2.5 kHz | Not varied |
| Largest change per step $\Delta_{\max}$ | 3 kHz | Not varied |

::: {custom-style="Table Note"}
^a^ Pulled back toward zero by 5% of the offset per step. ^b^ Sum of six Ornstein–Uhlenbeck processes with rates from 0.005 to 0.5 per step. Many sources with widely spread rates add up to 1/f noise [@paladino2014]. ^c^ Jumps between two levels 3 kHz apart with a probability of 2% per step. ^d^ Amplitude 3 kHz and a period of 60 to 120 steps. Types c and d also include a small correlated noise that scales with $\sigma$
:::

## 3.3 Controllers

Table 2 compares the controllers. All of them act through Eq. 2, with the same limits, and none except the oracle has access to the true frequency when it is tested.

**PPO.** The learned controller is a neural network trained with proximal policy optimization [@schulman2017]. At each step it receives the drive offset, its previous action and the scaled probe signals. For centered Rabi these are the measured fraction and its change since the last step, which is available from the third measurement and zero before that. For dither they are the two fractions and their difference. It has no other memory and is not told which test it is in.

**Bayesian tracker.** The tracker keeps a probability for each of 601 frequencies between −30 and 30 kHz, starting from a normal distribution with a standard deviation of 8 kHz. At each step it spreads the probabilities by the assumed drift, updates them with the binomial likelihood of the counts, and moves the drive toward the mean of the main peak, taken within 5 kHz of its maximum. With centered Rabi both sides of the resonance fit the first counts equally well, so the tracker starts by picking one of two tied peaks. It assumes the nominal drift, readout error and Rabi rate in every test, so we call it the nominal Bayesian tracker. A second version, which is given the true values of each test, is reported as a check. Neither version models an action delay.

**PID.** The PID controller acts on twice the difference between the two measured fractions of the dither, and its integral term is limited to ±1. It is not used with centered Rabi, because that signal does not show the direction of the error. Its gains were chosen from 36 combinations by their lock on 200 separate tuning episodes in the nominal condition. In one of the 34 one-factor tests, the Ornstein–Uhlenbeck drift, it used gains tuned for that type of drift. We call it the configured PID, because other gains could give other results.

**Reference points.** Without control the drive stays at zero. A simple hill-climbing rule for centered Rabi is described in the Supplement. The oracle moves the drive toward the previous true offset $x_{t-1}$, with the same limits, rounding and delay as the other controllers. It serves as a reference but not as an upper bound, because an action delay also delays its corrections.

::: {custom-style="Table Caption"}
**Table 2** Controllers compared in the main tests
:::

| Controller | Probes | What it receives | What it assumes | How it was set |
|:---------------|:---------------|:-------------------------|:-------------------------|:-------------------------|
| PPO | Centered Rabi, dither | Drive offset, last action, probe signals | Nothing explicit | Trained in the nominal condition for each probe |
| Nominal Bayesian tracker | Centered Rabi, dither, flank | Counts and drive offset | Nominal values in every test | Fixed in advance |
| Matched Bayesian tracker | Centered Rabi, dither | Counts and drive offset | True values of each test^a^ | Fixed in advance |
| Configured PID | Dither | Difference between the two sides | Nothing explicit | Gains 0.5, 0.02 and 0 from a grid search^b^ |
| Oracle | Not needed | Previous true frequency | Not applicable | Not applicable |

::: {custom-style="Table Note"}
^a^ Types of drift other than the random walk and Ornstein–Uhlenbeck are approximated by a random walk whose steps have the same standard deviation. The action delay is not modeled. ^b^ Proportional, integral and derivative gains. Under Ornstein–Uhlenbeck drift they were 0.5, 0 and 0
:::

## 3.4 Training

The reward at each step is

$$r_t = 1 - \min\left( 1, \frac{\left| e_t \right|}{4\ \mathrm{kHz}} \right) - 0.01 \left| a_t \right|$$ {#7}

It uses the true error, which only a simulator can supply. The trained policy never observes that error, but a laboratory system would not have this training signal.

We used the PPO implementation in Stable-Baselines3 [@raffin2021]. The policy and the value function are separate networks, each with two hidden layers of 128 tanh units. Eight simulators run in parallel, and each update uses 256 steps from each of them, ten passes over the data and minibatches of 256. The learning rate is 3 × 10^−4^, the discount factor 0.99, the advantage parameter 0.95, the clipping range 0.2, the entropy coefficient 0, the value coefficient 0.5 and the gradient norm limit 0.5. Observations and rewards are scaled by running statistics.

The learning rate, the entropy coefficient and the discount factor were chosen from eight combinations, each trained once with the dither probe for 1,000,000 steps. The two best settings were trained again with three other seeds. Their mean scores differed by less than the spread between seeds, so the simpler setting, without an entropy bonus, was kept. The same values were used for centered Rabi, for which PPO was not tuned separately.

Each model was trained for just over 2,000,000 steps in the nominal condition. After every 100,000 steps the policy was scored on separate validation episodes, 100 for each of four conditions, and the best of these 20 versions was kept. The conditions were the nominal one, a drift step of 1 kHz, 128 shots per step, and a shorter coherence time. The last has no effect on these probes, so the nominal condition counted twice. The choice of model was therefore exposed to two of the settings that also appear in the one-factor tests, although on different episodes.

We trained three sets of ten models for each probe, all with the settings above. After the original models had been analyzed, we found that each of the eight simulators had replayed one episode, with the same drift path and the same random numbers, throughout training. Models with neighboring seeds also shared most of these episodes: the ten models of a probe used 17 different episodes where 80 were intended.

The interim models correct the first problem only. Every episode has new drift and new measurement noise, but the seeds are those of the original models, so models with neighboring seeds still shared most of their training data. The new models correct both problems, because every episode is new and no two models share training data. The main results use the new models, and the original and interim models are reported beside them.

## 3.5 Tests

Every trained model was tested without exploration noise and without further training, on two sets of tests. In the one-factor tests, one setting of Table 1 changes at a time, which gives 34 tests of 300 episodes each. Seven of them repeat the nominal condition, once for each setting, so we also report the average over the other 27. The joint grid combines the five drift steps with the five readout errors of Table 1, which gives 25 conditions of 100 episodes each.

All controllers were tested on the same episodes, with the same starting offsets and drift paths. Episodes for tuning, validation and testing came from separate random seeds.

## 3.6 Outcomes and statistics

The score of a model in a test is its mean lock over the episodes. We then average over the tests of a set, giving each test equal weight. The main outcomes are these averages for the one-factor tests and the joint grid at ±1 kHz. We also report the lock at ±0.5, ±2, ±3.33 and ±5 kHz.

There are four planned comparisons:

1. PPO with dither against PPO with centered Rabi
2. PPO with dither against the nominal Bayesian tracker with dither
3. PPO with dither against the configured PID with dither
4. PPO with centered Rabi against the nominal Bayesian tracker with centered Rabi

The unit of analysis is the trained model, because models trained in the same way can differ widely [@henderson2018]. We report intervals along with the averages, as recommended for comparisons with few training runs [@agarwal2021]. For comparison 1 we report a 95% interval from Welch's method for unequal variances [@delacre2017]. For the others we report a 95% t interval over the ten models, with the score of the classical controller held fixed. These intervals describe the variation between trained models on these tests. They do not include the uncertainty from the choice of tests, and they are not adjusted for multiple comparisons. As a check, we also computed bootstrap intervals [@efron1979] by resampling both the models and the episodes of the classical controllers 10,000 times. For the new models, all 24 of these bootstrap intervals, which cover ±1 and ±2 kHz with and without the repeated nominal tests, led to the same reading as the t intervals.

**Fixed flank and calibration.** This follow-up compared the three probes with the nominal Bayesian tracker in three settings: the nominal condition, a drift step of 1 kHz, and a readout error of 20%. Each probe was tested on the same 1,000 new episodes per setting. The intervals come from 10,000 paired resamples of the episodes. An interval that lies entirely within ±1 point was defined in advance as practically equal. After seeing the result, we repeated the setting with 20% readout error for the flank and the dither, this time giving the tracker the true readout error.

## 3.7 Advance planning and departures

The first analysis plan was completed after exploratory runs with other random seeds, which were used to choose the settings. It was fixed, with a file hash, on 15 October 2026. The original models were trained and tested from 17 October 2026. The plan was not placed in a public registry, so we provide the file and its hash with the data. It set ±1 kHz as the main tolerance and named two outcomes, the lock in the nominal condition over 1,000 episodes and the average of the one-factor tests. The first is reported in Table S7. The eight comparisons of the plan all use the second, and comparisons 1 to 3 above are among them. The other five concern PPO variants and a Ramsey probe and are reported in the Supplement (Section S2), together with the rank tests and bootstrap intervals that this plan specified.

Comparison 4, the joint-grid averages, the results at other tolerances and the readings of single tests were not among its planned comparisons. For the original models they are exploratory.

The interim set was planned in two amendments, as a test of whether new episodes improve the models. The first, fixed on 29 November 2026, covered five dither models. The second, fixed on 30 November 2026 before any interim model was trained, extended this to ten models per probe and added centered Rabi and Ramsey. The interim models for dither and centered Rabi were trained later that day.

A second plan was fixed on 23 December 2026, before the new models were trained. It set all four comparisons on both sets of tests, the intervals and the rules for reading them: a comparison holds if its interval for the new models excludes zero in the direction found with the original models. Under the same plan, the interim models were scored on the same test episodes. Because these episodes had already been used for the original models, the new models only check that the results do not depend on one set of training runs. They are not an independent replication.

The departures from the first plan that affect the main text are the repeated and shared training episodes of the original models and the drift-specific PID gains described above. Section S1 of the Supplement lists all of them.

## 3.8 Software and use of AI tools

The simulations used Python 3.10.19, NumPy 1.26.4 [@harris2020], PyTorch 2.1.2 [@paszke2019], Stable-Baselines3 2.2.1 [@raffin2021] and Gymnasium 0.29.1 [@towers2024]. The intervals were computed with SciPy 1.11.4 [@virtanen2020]. Training one new model took 8 to 27 minutes on a laptop processor.

::: {custom-style="Author Note"}
[Author to complete and confirm. The journal requires this statement for any use beyond copy editing. Suggested wording: "The authors used Claude (Anthropic) to write and check analysis code, search the literature, prepare the figures and draft the text of this article. The authors reviewed and revised all of it and take full responsibility for the content." Add any other AI tools used in the project.]
:::
