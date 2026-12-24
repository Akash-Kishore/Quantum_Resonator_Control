# 4 Results

Unless another tolerance is named, all values are the lock within ±1 kHz, and differences are in percentage points. PPO values are means over the ten new models, and brackets give 95% intervals.

## 4.1 Lock by probe and controller

PPO with dither held the lock for 78.7% of the steps in the one-factor tests, against 54.1% with centered Rabi (Table 3, Fig. 2a). The difference is 24.5 points [22.5, 26.5]. On the joint grid the values were 55.8% and 35.6%, a difference of 20.2 points [17.7, 22.7]. In both sets of tests, every dither model scored higher than every centered Rabi model.

Both classical controllers scored higher than PPO on the same dither. The gap to the nominal Bayesian tracker was 2.5 points [1.3, 3.8] in the one-factor tests and 7.8 points [5.8, 9.9] on the joint grid. For the configured PID it was 4.1 points [2.8, 5.4] and 5.4 points [3.4, 7.5].

With centered Rabi, the order depended on the tests. PPO was ahead of the nominal Bayesian tracker by 2.6 points [0.9, 4.3] in the one-factor tests and behind it by 5.5 points [3.8, 7.3] on the joint grid. Part of the one-factor lead comes from the seven tests that repeat the nominal condition. Over the other 27 tests it was 0.8 points [−0.9, 2.5], and this interval includes zero. The other three comparisons kept their direction without the repeats: 24.0 points [22.0, 26.1] for the PPO gain from dither, −2.4 [−3.8, −0.9] for PPO minus the tracker with dither and −4.4 [−5.9, −2.9] for PPO minus the PID.

The first plan also named the nominal condition itself as an outcome, scored on 1,000 episodes (Supplement, Table S7). There PPO held 92.0% [91.0, 93.1] with dither and 65.5% [63.5, 67.6] with centered Rabi. All four differences had the same direction as in the one-factor tests. With centered Rabi, PPO led the tracker by 9.4 points [7.4, 11.4] in this condition, which is the one it was trained in.

{{figure 2}}

::: {custom-style="Table Caption"}
**Table 3** Lock within ±1 kHz (%), averaged over each set of tests
:::

| Controller | Probe | One-factor tests (34) | Without nominal repeats (27) | Joint grid (25) |
|:-------------------------|:---------------|:------------------|:-------------------|:------------------|
| PPO, new models | Dither | 78.7 [77.4, 80.0] | 75.2 [73.7, 76.7] | 55.8 [53.8, 57.9] |
| | Centered Rabi | 54.1 [52.4, 55.9] | 51.2 [49.5, 52.8] | 35.6 [33.8, 37.4] |
| PPO, interim models | Dither | 75.9 [68.2, 83.6] | 72.6 [65.1, 80.0] | 54.2 [49.5, 58.9] |
| | Centered Rabi | 51.8 [48.6, 54.9] | 49.0 [45.9, 52.0] | 35.1 [32.5, 37.7] |
| PPO, original models | Dither | 77.2 [75.3, 79.1] | 73.8 [71.8, 75.7] | 55.1 [52.8, 57.4] |
| | Centered Rabi | 56.6 [54.1, 59.1] | 53.5 [51.1, 55.9] | 36.9 [34.3, 39.4] |
| Nominal Bayesian tracker | Dither | 81.2 | 77.6 | 63.6 |
| | Centered Rabi | 51.5 | 50.4 | 41.1 |
| Matched Bayesian tracker | Dither | 83.4 | 80.3 | 64.5 |
| | Centered Rabi | 52.6 | 51.8 | 40.6 |
| Configured PID | Dither | 82.8 | 79.6 | 61.2 |
| Oracle | None | 83.8 | 80.8 | 64.7 |
| No control | None | 15.4 | 15.9 | 11.6 |

::: {custom-style="Table Note"}
PPO rows give the mean over ten models and its t interval. The other controllers have no trained models, so no such interval applies
:::

In these tests, changing the probe made a larger difference than changing the controller. Going from centered Rabi to dither raised the average lock of PPO and the nominal Bayesian tracker by 20.2 to 29.7 points, while on the same probe PPO and the classical controllers differed by 2.5 to 7.8 points.

The tracker gained more from dither than PPO did. The difference between the two gains was 5.2 points [3.2, 7.2] in the one-factor tests and 2.3 points [−0.2, 4.8] on the joint grid. This comparison was not planned, and its second interval includes zero.

The better classical controller with dither came within 1.1 points of the oracle on each set of tests. Giving the Bayesian tracker the true values of each test changed its averages by 0.5 to 2.1 points, so on average its nominal assumptions made little difference. For centered Rabi, a simple hill-climbing rule came close to PPO. It averaged 51.3% in the one-factor tests and 35.3% on the joint grid (Supplement, Section S7).

## 4.2 Agreement between sets of trained models

All four planned comparisons held in the new models on both sets of tests (Fig. 3, Tables S3 to S5), although the size of the differences changed. In the one-factor tests, the PPO gain from dither was 20.6 points with the original models and 24.5 with the new ones, and the PPO lead over the tracker with centered Rabi fell from 5.1 to 2.6 points.

{{figure 3}}

The interim models were less conclusive. All eight averages had the same direction, but three of the four one-factor intervals included zero. With dither, PPO minus the tracker was −5.3 points [−13.0, 2.4], and PPO minus the PID was −6.9 points [−14.6, 0.8]. With centered Rabi, PPO minus the tracker was 0.3 points [−2.9, 3.4]. The bootstrap intervals for the two dither comparisons were narrower, [−12.5, −1.1] and [−14.1, −2.7], so their reading depends on the type of interval. The gain from dither was 24.1 points [16.1, 32.1], and all four joint-grid intervals excluded zero.

One model caused most of the added spread (Table S8). It reached 45.8% in the one-factor tests, while the other nine dither models of that set reached 74.5% to 81.3%. Without it, the standard deviation of the one-factor averages falls from 10.8 to 2.0 points. We kept it in all averages. Among the 30 dither models in Table 3 it was the only one below 70%, which shows that training with these settings occasionally gives a much weaker model. New episodes alone did not improve the models: the interim averages were below the original ones for both probes and on both sets of tests. A planned comparison of paired models, on separate test episodes, found a clear drop only with centered Rabi (Supplement, Section S3).

Of the four results, the one-factor lead of PPO with centered Rabi is the weakest. It was smaller in both later sets than in the original one. Without the nominal repeats it was 3.1 points [0.7, 5.5] with the original models, −1.4 [−4.4, 1.6] with the interim models and 0.8 [−0.9, 2.5] with the new ones.

## 4.3 Single tests

The readings in this section and the next were not planned. They show where the averages come from and should not be taken as separate tests of a hypothesis. The Supplement gives every score (Tables S9 to S13).

PPO had a higher mean lock with dither than with centered Rabi in 33 of the 34 one-factor tests (Fig. 4). The exception was a Rabi rate of 10 kHz, twice the rate used in training, where the difference was −3.3 points [−21.9, 15.2]. The ten dither models ranged from 0.3% to 75.1% in that test. The nominal Bayesian tracker did better with dither in 30 tests. Its exceptions were the three tests with an action delay, where centered Rabi was ahead by 1.6 to 3.2 points, and a Rabi rate of 2.5 kHz. At that rate the tracker held 33.5% with dither and 58.2% with centered Rabi. Given the true Rabi rate, the matched tracker held 95.3% with dither, so this loss came from assuming the wrong rate.

{{figure 4}}

Delayed actions changed the order of the controllers (Fig. 4d). With dither and a delay of one step, PPO held 60.6% [50.2, 71.0], the PID 53.9% and the nominal Bayesian tracker 36.0%. With two steps the values were 30.9% [22.0, 39.8], 17.2% and 13.3%, and with three steps 17.9% [11.6, 24.3], 14.1% and 9.5%. The PPO interval lay above the tracker at every delay, but above the PID only at two steps. None of the controllers was designed or trained for a delay. With centered Rabi and one step of delay, PPO held 0.4%.

Fast drift was hard for every controller. At a drift step of 4 kHz, which is more than the 3 kHz that the drive can move in one step, PPO with dither held 6.7%, the PID 10.8% and the tracker 20.4%. A readout error of up to 10% changed the lock of PPO with dither by less than one point. At 20% it fell to 79.6% [65.8, 93.4], because two of the ten models dropped to 35.7% and 52.3% while the others stayed above 86%. With fewer or more shots than in training, PPO with dither held 85.0% with 64 shots, 92.1% with the nominal 1,024 and 92.5% with 16,384.

Counted over the 34 tests with dither, the PPO interval was above the nominal Bayesian tracker in four tests: the three delays and the Rabi rate of 2.5 kHz. It was below the tracker in 28 tests and included its score in two. Against the PID it was above in one test, below in 29 and undecided in four. The mean of PPO with centered Rabi was above the tracker in 24 tests, seven of which are the nominal repeats. It was lower in the other ten: drift steps of 1 kHz and more, telegraph drift, readout errors of 10% and more, 16,384 shots, delays of one and three steps, and a Rabi rate of 2.5 kHz.

## 4.4 Drift and readout error together

On the joint grid, PPO gained from dither in all 25 conditions, by 1.5 to 52.9 points (Fig. 5a). The smallest gains came at a drift step of 4 kHz, where PPO held at most 6.4%. The largest came with the slowest drift and 20% readout error. There PPO held 88.4% with dither and 35.5% with centered Rabi. The nominal Bayesian tracker also gained in every condition, by 5.7 to 40.6 points.

{{figure 5}}

PPO with centered Rabi was ahead of the tracker in six of the 25 conditions, by 5.7 to 14.5 points (Fig. 5b). All six combine a drift step of 500 Hz or less with a readout error of 5% or less. In the other 19 conditions it was behind, by up to 34.5 points. The two sets of tests cover this region very differently. In 29 of the 34 one-factor tests, the drift step and the readout error lie in the region where PPO leads, while only six of the 25 joint conditions do. This helps to explain why the order of the two controllers differs between the sets.

With dither, PPO was behind both classical controllers in all 25 conditions, by 0.2 to 18.5 points for the tracker (Fig. 5c) and by 0.2 to 13.7 points for the PID. The gap to the tracker was at most 0.4 points with the slowest drift and up to 10% readout error, and it was widest at a drift step of 2 kHz and 20% readout error.

## 4.5 Other tolerances

PPO held the lock more often with dither at all five tolerances and on both sets of tests (Fig. 6). In the one-factor tests the gain was 22.8 points at ±0.5 kHz and 24.5 at ±1 kHz. It then narrowed to 11.6 points at ±2 kHz and 7.2 at ±5 kHz, as the lock with centered Rabi rose.

{{figure 6}}

The comparisons between controllers were more sensitive to the tolerance. With dither, PPO and the tracker were level at ±2 kHz in the one-factor tests, with a difference of 0.2 points [−0.8, 1.2]. On the joint grid the gap between them grew with the tolerance, from 7.8 points at ±1 kHz to 10.7 at ±2 kHz and 16.2 at ±5 kHz. PPO had more errors above 5 kHz than the tracker there: 22.6% of the steps against 6.3%.

The one-factor lead of PPO with centered Rabi changed sign. It was 2.6 points at ±1 kHz, −0.9 points [−1.7, −0.2] at ±2 kHz and −6.1 points at ±5 kHz. PPO kept the error very small more often than the tracker did, but it also had more errors above 5 kHz: 11.3% of the steps against 5.1%. The results at ±2 kHz were planned for the new models, and those at the other three tolerances were not. The lock was saved only at these five tolerances, so we cannot compare the full distributions of the error.

## 4.6 Fixed flank and readout calibration

The follow-up asked whether dither has an advantage over measuring on only one side of the resonance. Averaged over its three settings, the nominal Bayesian tracker held 85.0% with dither, 63.2% with the fixed flank and 53.0% with centered Rabi (Fig. 7a). Dither led the flank by 21.8 points [21.6, 22.0].

{{figure 7}}

Nearly all of this lead came from one setting. In the nominal condition, dither minus flank was −0.02 points [−0.09, 0.05], and with a drift step of 1 kHz it was 0.18 points [0.08, 0.28]. Both intervals lie within ±1 point, so the two probes were practically equal by the rule set in advance. With 20% readout error the tracker held 91.8% with dither but only 26.5% with the flank, a difference of 65.2 points [64.6, 65.9]. In that setting the flank was also worse than centered Rabi, which held 58.2%.

The tracker assumed 2% readout error in that setting. When we gave it the true 20%, it held 94.4% with the flank and 94.5% with dither, and the difference shrank to 0.06 points [−0.03, 0.14] (Fig. 7b). For this tracker and these settings, the lead of dither over a fixed flank came from an uncalibrated readout. This repeat was added after we had seen the first result. PPO was never trained with the fixed flank, so we cannot say how it would compare.
