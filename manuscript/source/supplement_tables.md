<!-- S1 -->
::: {custom-style="Table Caption"}
**Table S1** PPO variants and Ramsey probe of the first plan: lock within ±1 kHz (%)
:::

| Controller | Probe | Difference from plain PPO | Nominal condition | One-factor average |
|:----------------------|:--------------|:------------------------------------|:--------------------|:--------------------|
| Plain PPO | Centered Rabi | Original models of the main text | 68.4 [65.2, 71.6] | 56.6 [54.1, 59.1] |
| Plain PPO | Dither | Original models of the main text | 90.1 [88.0, 92.2] | 77.2 [75.3, 79.1] |
| Plain PPO | Ramsey | Other probe | 86.5 [84.2, 88.9] | 74.9 [72.7, 77.2] |
| Memory | Centered Rabi | Sees the last eight steps through a gated recurrent unit | 51.4 [48.0, 54.7] | 43.3 [40.7, 45.8] |
| Memory | Ramsey | The same | 81.0 [74.6, 87.3] | 70.4 [64.9, 75.9] |
| Tracker inputs | Dither | Also sees the estimate and uncertainty of the nominal Bayesian tracker | 86.1 [81.7, 90.5] | 67.1 [61.8, 72.5] |
| Randomized training | Dither | Random conditions from the start | 59.0 [50.2, 67.7] | 53.1 [45.4, 60.9] |
| Randomized training, gradual | Dither | Random conditions, introduced over the first half of training | 75.3 [67.9, 82.7] | 67.0 [60.3, 73.8] |
| Combined | Dither | Memory, tracker inputs and gradual randomization, with an entropy coefficient of 0.003 | 59.8 [51.6, 67.9] | 53.9 [47.4, 60.3] |
| Nominal Bayesian tracker | Ramsey | Not applicable | 94.0 | 81.0 |
| Matched Bayesian tracker | Ramsey | Not applicable | 94.0 | 83.2 |
| Configured PID | Ramsey | Not applicable | 90.4 | 82.6 |

::: {custom-style="Table Note"}
PPO rows give the mean over ten models (seeds 101–110) and its 95% t interval. The nominal condition has 1,000 episodes. The one-factor average covers 34 tests, or 40 for the Ramsey probe. All PPO models in this table were trained on replayed episodes
:::

<!-- S2 -->
::: {custom-style="Table Caption"}
**Table S2** The eight comparisons of the first plan, original models, one-factor average (percentage points)
:::

| No. | Comparison | Difference | *U* | Cliff’s delta | *p* | *p* after Holm |
|:-----|:------------------------------------|:------------------------|:-------|:------------|:----------------|:----------------|
| 1 | Plain, dither − plain, Rabi | 20.6 [18.5, 23.0] | 100 | 1.00 | 1.1 × 10^−5^ | 8.7 × 10^−5^ |
| 2 | Plain, Ramsey − plain, dither | −2.2 [−4.4, −0.1] | 27 | −0.46 | 0.089 | 0.27 |
| 3 | Plain, dither − PID | −5.7 [−7.3, −4.2] | – | – | – | – |
| 4 | Plain, dither − nominal tracker | −4.1 [−5.7, −2.6] | – | – | – | – |
| 5 | Tracker inputs − plain, dither | −10.0 [−14.5, −5.9] | 8 | −0.84 | 7.3 × 10^−4^ | 0.0044 |
| 6 | Memory − plain, Rabi | −13.3 [−16.0, −10.7] | 0 | −1.00 | 1.1 × 10^−5^ | 8.7 × 10^−5^ |
| 7 | Gradual randomization − plain, dither | −10.1 [−16.9, −4.2] | 9 | −0.82 | 0.0011 | 0.0053 |
| 8 | Gradual − immediate randomization | 13.9 [6.3, 22.3] | 86 | 0.72 | 0.0052 | 0.021 |

::: {custom-style="Table Note"}
Brackets give 95% bootstrap intervals from paired resamples of the ten model seeds. Comparisons 3 and 4 are against fixed scores and have no rank test. The project’s first analysis resampled the episodes for these two, which gave narrower intervals: [−5.9, −5.5] and [−4.3, −3.9]. The Holm correction counts all eight comparisons. Comparisons 7 and 8 use the corrected scores (Section S1)
:::

<!-- S3 -->
::: {custom-style="Table Caption"}
**Table S3** The four comparisons of the main text at ±1 kHz (percentage points)
:::

| Models | Comparison | One-factor tests (34) | Without nominal repeats (27) | Joint grid (25) |
|:----------|:--------------------------|:------------------------|:------------------------|:------------------------|
| New | PPO, dither − Rabi | 24.5 [22.5, 26.5] | 24.0 [22.0, 26.1] | 20.2 [17.7, 22.7] |
| New | Dither, PPO − tracker | −2.5 [−3.8, −1.3] | −2.4 [−3.8, −0.9] | −7.8 [−9.9, −5.8] |
| New | Dither, PPO − PID | −4.1 [−5.4, −2.8] | −4.4 [−5.9, −2.9] | −5.4 [−7.5, −3.4] |
| New | Rabi, PPO − tracker | 2.6 [0.9, 4.3] | 0.8 [−0.9, 2.5] | −5.5 [−7.3, −3.8] |
| Interim | PPO, dither − Rabi | 24.1 [16.1, 32.1] | 23.6 [15.8, 31.4] | 19.1 [14.0, 24.2] |
| Interim | Dither, PPO − tracker | −5.3 [−13.0, 2.4] | −5.0 [−12.5, 2.4] | −9.4 [−14.1, −4.7] |
| Interim | Dither, PPO − PID | −6.9 [−14.6, 0.8] | −7.1 [−14.5, 0.4] | −7.0 [−11.7, −2.3] |
| Interim | Rabi, PPO − tracker | 0.3 [−2.9, 3.4] | −1.4 [−4.4, 1.6] | −6.0 [−8.7, −3.4] |
| Original | PPO, dither − Rabi | 20.6 [17.6, 23.5] | 20.3 [17.5, 23.2] | 18.2 [15.0, 21.4] |
| Original | Dither, PPO − tracker | −4.1 [−6.0, −2.2] | −3.8 [−5.7, −1.9] | −8.5 [−10.9, −6.2] |
| Original | Dither, PPO − PID | −5.7 [−7.6, −3.7] | −5.8 [−7.8, −3.9] | −6.2 [−8.5, −3.8] |
| Original | Rabi, PPO − tracker | 5.1 [2.6, 7.5] | 3.1 [0.7, 5.5] | −4.3 [−6.8, −1.7] |

::: {custom-style="Table Note"}
Mean difference and 95% interval over ten models: Welch for the first comparison of each set, t for the others
:::

<!-- S4 -->
::: {custom-style="Table Caption"}
**Table S4** The four comparisons of the main text at ±2 kHz (percentage points)
:::

| Models | Comparison | One-factor tests (34) | Without nominal repeats (27) | Joint grid (25) |
|:----------|:--------------------------|:------------------------|:------------------------|:------------------------|
| New | PPO, dither − Rabi | 11.6 [10.4, 12.8] | 12.8 [11.4, 14.2] | 11.8 [9.7, 14.0] |
| New | Dither, PPO − tracker | 0.2 [−0.8, 1.2] | 0.2 [−1.0, 1.5] | −10.7 [−12.8, −8.6] |
| New | Dither, PPO − PID | −1.4 [−2.4, −0.3] | −1.7 [−3.0, −0.4] | −6.5 [−8.6, −4.4] |
| New | Rabi, PPO − tracker | −0.9 [−1.7, −0.2] | −2.4 [−3.2, −1.7] | −8.9 [−9.8, −8.1] |
| Interim | PPO, dither − Rabi | 12.4 [8.8, 16.0] | 13.6 [10.0, 17.3] | 12.6 [9.9, 15.3] |
| Interim | Dither, PPO − tracker | −0.9 [−4.3, 2.6] | −0.7 [−4.3, 2.8] | −11.3 [−13.7, −8.8] |
| Interim | Dither, PPO − PID | −2.4 [−5.8, 1.0] | −2.7 [−6.2, 0.9] | −7.1 [−9.6, −4.7] |
| Interim | Rabi, PPO − tracker | −2.8 [−4.2, −1.3] | −4.2 [−5.6, −2.9] | −10.3 [−11.6, −8.9] |
| Original | PPO, dither − Rabi | 11.1 [9.0, 13.1] | 12.2 [10.2, 14.3] | 13.3 [10.7, 15.9] |
| Original | Dither, PPO − tracker | −0.2 [−1.0, 0.7] | −0.1 [−1.2, 0.9] | −10.2 [−12.1, −8.4] |
| Original | Dither, PPO − PID | −1.7 [−2.6, −0.9] | −2.1 [−3.2, −1.0] | −6.1 [−7.9, −4.3] |
| Original | Rabi, PPO − tracker | −0.7 [−2.7, 1.3] | −2.3 [−4.2, −0.4] | −9.9 [−12.1, −7.8] |

::: {custom-style="Table Note"}
Mean difference and 95% interval over ten models: Welch for the first comparison of each set, t for the others
:::

<!-- S5 -->
::: {custom-style="Table Caption"}
**Table S5** Bootstrap intervals for the same comparisons (percentage points)
:::

| Tolerance | Models | Comparison | One-factor tests (34) | Without nominal repeats (27) | Joint grid (25) |
|:------------|:----------|:------------------------|:----------------------|:----------------------|:----------------------|
| ±1 kHz | New | PPO, dither − Rabi | 24.5 [22.8, 26.3] | 24.0 [22.2, 25.8] | 20.2 [17.9, 22.3] |
| ±1 kHz | New | Dither, PPO − tracker | −2.5 [−3.6, −1.5] | −2.4 [−3.6, −1.2] | −7.8 [−9.6, −6.2] |
| ±1 kHz | New | Dither, PPO − PID | −4.1 [−5.2, −3.1] | −4.4 [−5.6, −3.2] | −5.4 [−7.3, −3.8] |
| ±1 kHz | New | Rabi, PPO − tracker | 2.6 [1.2, 4.1] | 0.8 [−0.5, 2.3] | −5.5 [−6.9, −3.9] |
| ±1 kHz | Interim | PPO, dither − Rabi | 24.1 [16.3, 29.7] | 23.6 [16.0, 29.0] | 19.1 [14.2, 23.0] |
| ±1 kHz | Interim | Dither, PPO − tracker | −5.3 [−12.5, −1.1] | −5.0 [−12.0, −0.9] | −9.4 [−13.8, −6.6] |
| ±1 kHz | Interim | Dither, PPO − PID | −6.9 [−14.1, −2.7] | −7.1 [−14.0, −2.9] | −7.0 [−11.4, −4.2] |
| ±1 kHz | Interim | Rabi, PPO − tracker | 0.3 [−2.6, 2.6] | −1.4 [−4.1, 0.8] | −6.0 [−8.4, −4.0] |
| ±1 kHz | Original | PPO, dither − Rabi | 20.6 [18.1, 23.3] | 20.3 [17.9, 22.9] | 18.2 [15.5, 21.0] |
| ±1 kHz | Original | Dither, PPO − tracker | −4.1 [−5.7, −2.6] | −3.8 [−5.4, −2.2] | −8.5 [−10.6, −6.7] |
| ±1 kHz | Original | Dither, PPO − PID | −5.7 [−7.3, −4.2] | −5.8 [−7.5, −4.2] | −6.2 [−8.2, −4.3] |
| ±1 kHz | Original | Rabi, PPO − tracker | 5.1 [2.8, 7.0] | 3.1 [1.0, 5.0] | −4.3 [−6.5, −2.3] |
| ±2 kHz | New | PPO, dither − Rabi | 11.6 [10.6, 12.6] | 12.8 [11.5, 14.0] | 11.8 [10.0, 13.7] |
| ±2 kHz | New | Dither, PPO − tracker | 0.2 [−0.7, 1.0] | 0.2 [−0.9, 1.3] | −10.7 [−12.4, −8.9] |
| ±2 kHz | New | Dither, PPO − PID | −1.4 [−2.3, −0.6] | −1.7 [−2.9, −0.7] | −6.5 [−8.3, −4.7] |
| ±2 kHz | New | Rabi, PPO − tracker | −0.9 [−1.6, −0.3] | −2.4 [−3.1, −1.8] | −8.9 [−9.7, −8.2] |
| ±2 kHz | Interim | PPO, dither − Rabi | 12.4 [8.9, 15.0] | 13.6 [10.1, 16.3] | 12.6 [10.2, 14.8] |
| ±2 kHz | Interim | Dither, PPO − tracker | −0.9 [−4.1, 1.3] | −0.7 [−4.1, 1.6] | −11.3 [−13.4, −9.4] |
| ±2 kHz | Interim | Dither, PPO − PID | −2.4 [−5.6, −0.3] | −2.7 [−6.0, −0.3] | −7.1 [−9.3, −5.2] |
| ±2 kHz | Interim | Rabi, PPO − tracker | −2.8 [−4.0, −1.6] | −4.2 [−5.4, −3.2] | −10.3 [−11.5, −9.1] |
| ±2 kHz | Original | PPO, dither − Rabi | 11.1 [9.5, 13.0] | 12.2 [10.6, 14.1] | 13.3 [11.1, 15.6] |
| ±2 kHz | Original | Dither, PPO − tracker | −0.2 [−0.9, 0.5] | −0.1 [−1.0, 0.7] | −10.2 [−11.8, −8.7] |
| ±2 kHz | Original | Dither, PPO − PID | −1.7 [−2.4, −1.0] | −2.1 [−3.0, −1.3] | −6.1 [−7.7, −4.6] |
| ±2 kHz | Original | Rabi, PPO − tracker | −0.7 [−2.6, 0.7] | −2.3 [−4.0, −0.8] | −9.9 [−11.8, −8.3] |

::: {custom-style="Table Note"}
Mean difference and 95% bootstrap interval from 10,000 resamples of the models and of the episodes of the classical controllers
:::

<!-- S6 -->
::: {custom-style="Table Caption"}
**Table S6** Average lock (%) at five tolerances, new models
:::

| Tests | Tolerance | PPO, dither | PPO, centered Rabi | Tracker, dither | Tracker, centered Rabi | PID, dither |
|:----------------|:------------|:--------------|:------------------|:----------------|:--------------------|:--------------|
| One-factor | ±0.5 kHz | 52.7 | 29.9 | 57.3 | 28.4 | 58.1 |
| One-factor | ±1 kHz | 78.7 | 54.1 | 81.2 | 51.5 | 82.8 |
| One-factor | ±2 kHz | 90.6 | 79.0 | 90.4 | 79.9 | 92.0 |
| One-factor | ±3.33 kHz | 94.4 | 86.5 | 94.5 | 91.3 | 94.8 |
| One-factor | ±5 kHz | 96.0 | 88.7 | 96.7 | 94.9 | 97.1 |
| Joint grid | ±0.5 kHz | 38.2 | 19.0 | 45.5 | 22.3 | 44.1 |
| Joint grid | ±1 kHz | 55.8 | 35.6 | 63.6 | 41.1 | 61.2 |
| Joint grid | ±2 kHz | 68.7 | 56.9 | 79.4 | 65.8 | 75.3 |
| Joint grid | ±3.33 kHz | 74.6 | 66.1 | 88.5 | 78.6 | 82.7 |
| Joint grid | ±5 kHz | 77.4 | 70.9 | 93.7 | 85.4 | 86.8 |

::: {custom-style="Table Note"}
The tracker is the nominal Bayesian tracker
:::

<!-- S7 -->
::: {custom-style="Table Caption"}
**Table S7** Nominal condition: lock within ±1 kHz (%) and differences (percentage points)
:::

| Models | PPO, dither | PPO, Rabi | PPO, dither − Rabi | Dither, PPO − tracker | Dither, PPO − PID | Rabi, PPO − tracker |
|:----------|:------------------|:------------------|:------------------|:------------------|:------------------|:------------------|
| New | 92.0 [91.0, 93.1] | 65.5 [63.5, 67.6] | 26.5 [24.3, 28.7] | −3.1 [−4.2, −2.0] | −3.1 [−4.1, −2.0] | 9.4 [7.4, 11.4] |
| Interim | 88.8 [80.3, 97.4] | 62.7 [58.9, 66.5] | 26.1 [17.2, 35.1] | −6.4 [−14.9, 2.2] | −6.3 [−14.8, 2.2] | 6.6 [2.8, 10.3] |
| Original | 90.1 [88.0, 92.2] | 68.4 [65.2, 71.6] | 21.7 [18.1, 25.3] | −5.1 [−7.2, −2.9] | −5.0 [−7.1, −2.9] | 12.3 [9.1, 15.5] |

::: {custom-style="Table Note"}
1,000 episodes. Mean and 95% interval over ten models: Welch for the differences between probes, t for the others. The nominal tracker held 95.2% with dither and 56.1% with centered Rabi, the configured PID 95.1%, hill climbing 61.2%, the oracle 95.5% and no control 13.5%
:::

<!-- S8 -->
::: {custom-style="Table Caption"}
**Table S8** Score of every PPO model: lock within ±1 kHz (%)
:::

| Models | Seed | Dither, one-factor | Dither, joint grid | Centered Rabi, one-factor | Centered Rabi, joint grid |
|:------------|:----------|:--------------------|:--------------------|:------------------------|:------------------------|
| New | 2010 | 79.2 | 55.5 | 54.0 | 35.6 |
| New | 2020 | 76.5 | 59.2 | 57.2 | 39.8 |
| New | 2030 | 81.6 | 56.8 | 57.5 | 40.0 |
| New | 2040 | 76.1 | 50.9 | 53.6 | 34.4 |
| New | 2050 | 81.1 | 58.8 | 52.4 | 34.1 |
| New | 2060 | 77.7 | 57.4 | 53.4 | 34.1 |
| New | 2070 | 77.8 | 51.1 | 53.2 | 36.8 |
| New | 2080 | 78.9 | 56.3 | 57.5 | 34.5 |
| New | 2090 | 78.6 | 57.6 | 51.5 | 33.0 |
| New | 2100 | 79.5 | 54.6 | 51.3 | 33.9 |
| Interim | 101 | 79.3 | 53.8 | 53.5 | 34.8 |
| Interim | 102 | 45.8 | 36.1 | 42.1 | 27.4 |
| Interim | 103 | 74.5 | 56.2 | 46.9 | 31.0 |
| Interim | 104 | 80.6 | 57.2 | 56.6 | 36.2 |
| Interim | 105 | 78.7 | 53.0 | 53.2 | 35.3 |
| Interim | 106 | 78.1 | 56.8 | 53.7 | 39.2 |
| Interim | 107 | 81.3 | 57.5 | 55.9 | 39.7 |
| Interim | 108 | 80.0 | 56.7 | 50.2 | 34.4 |
| Interim | 109 | 80.7 | 56.6 | 53.9 | 36.5 |
| Interim | 110 | 80.1 | 58.4 | 51.9 | 36.5 |
| Original | 101 | 80.7 | 55.0 | 61.5 | 41.5 |
| Original | 102 | 78.4 | 56.6 | 53.9 | 33.4 |
| Original | 103 | 75.5 | 49.6 | 56.8 | 38.7 |
| Original | 104 | 79.4 | 58.6 | 59.0 | 40.2 |
| Original | 105 | 78.1 | 56.7 | 57.5 | 38.6 |
| Original | 106 | 79.4 | 57.2 | 58.9 | 39.3 |
| Original | 107 | 75.8 | 51.9 | 56.5 | 37.8 |
| Original | 108 | 72.0 | 50.8 | 57.6 | 35.7 |
| Original | 109 | 74.5 | 55.8 | 55.2 | 31.0 |
| Original | 110 | 77.8 | 58.8 | 48.7 | 32.6 |


<!-- S9 -->
::: {custom-style="Table Caption"}
**Table S9** Every one-factor test with dither: lock within ±1 kHz (%)
:::

| Test | PPO, new models | Nominal tracker | Matched tracker | Configured PID | Oracle |
|:------------------------------|:------------------------|:---------------|:---------------|:---------------|:------------|
| Random walk^a^ | 92.1 [91.0, 93.1] | 95.2 | 95.2 | 95.1 | 95.5 |
| Ornstein–Uhlenbeck drift | 92.7 [91.2, 94.1] | 94.9 | 94.9 | 94.8 | 95.1 |
| 1/f-like drift | 74.6 [72.5, 76.6] | 76.5 | 76.3 | 76.3 | 76.3 |
| Telegraph drift | 96.2 [95.8, 96.7] | 97.9 | 97.9 | 97.5 | 98.0 |
| Sinusoidal drift | 98.9 [98.4, 99.4] | 99.9 | 99.9 | 99.9 | 99.9 |
| Drift step 250 Hz | 99.7 [99.5, 99.9] | 100.0 | 100.0 | 100.0 | 100.0 |
| Drift step 500 Hz^a^ | 92.1 [91.0, 93.1] | 95.2 | 95.2 | 95.1 | 95.5 |
| Drift step 1,000 Hz | 64.1 [62.6, 65.6] | 68.1 | 68.1 | 67.8 | 68.2 |
| Drift step 2,000 Hz | 26.3 [22.2, 30.4] | 39.4 | 39.5 | 37.6 | 39.5 |
| Drift step 4,000 Hz | 6.7 [6.1, 7.3] | 20.4 | 21.2 | 10.8 | 21.3 |
| 64 shots | 85.0 [83.1, 86.9] | 91.5 | 91.5 | 90.4 | 95.5 |
| 128 shots | 88.5 [87.1, 89.9] | 93.2 | 93.2 | 92.8 | 95.5 |
| 256 shots | 90.6 [89.4, 91.7] | 94.3 | 94.3 | 94.3 | 95.5 |
| 512 shots | 91.6 [90.5, 92.7] | 94.8 | 94.8 | 94.7 | 95.5 |
| 1,024 shots^a^ | 92.1 [91.0, 93.1] | 95.2 | 95.2 | 95.1 | 95.5 |
| 4,096 shots | 92.5 [91.4, 93.5] | 95.4 | 95.4 | 95.3 | 95.5 |
| 16,384 shots | 92.5 [91.5, 93.6] | 95.5 | 95.5 | 95.4 | 95.5 |
| Readout error 0% | 91.7 [90.5, 92.9] | 95.2 | 95.2 | 95.2 | 95.5 |
| Readout error 2%^a^ | 92.1 [91.0, 93.1] | 95.2 | 95.2 | 95.1 | 95.5 |
| Readout error 5% | 92.3 [91.4, 93.2] | 95.0 | 95.0 | 95.0 | 95.5 |
| Readout error 10% | 91.6 [90.2, 92.9] | 94.4 | 95.0 | 94.5 | 95.5 |
| Readout error 20% | 79.6 [65.8, 93.4] | 91.6 | 94.5 | 92.8 | 95.5 |
| Delay 0 steps^a^ | 92.1 [91.0, 93.1] | 95.2 | 95.2 | 95.1 | 95.5 |
| Delay 1 step | 60.6 [50.2, 71.0] | 36.0 | 36.0 | 53.9 | 35.9 |
| Delay 2 steps | 30.9 [22.0, 39.8] | 13.3 | 13.3 | 17.2 | 13.1 |
| Delay 3 steps | 17.9 [11.6, 24.3] | 9.5 | 9.5 | 14.1 | 9.6 |
| 6-bit control | 89.4 [88.2, 90.6] | 92.7 | 92.7 | 92.6 | 93.1 |
| 8-bit control | 92.0 [90.9, 93.0] | 95.0 | 95.0 | 94.9 | 95.4 |
| 10-bit control | 92.0 [91.0, 93.1] | 95.2 | 95.2 | 95.0 | 95.5 |
| 12-bit control^a^ | 92.1 [91.0, 93.1] | 95.2 | 95.2 | 95.1 | 95.5 |
| 16-bit control | 92.1 [91.0, 93.1] | 95.2 | 95.2 | 95.0 | 95.4 |
| Rabi rate 2.5 kHz | 68.6 [60.8, 76.4] | 33.5 | 95.3 | 78.0 | 95.5 |
| Rabi rate 5 kHz^a^ | 92.1 [91.0, 93.1] | 95.2 | 95.2 | 95.1 | 95.5 |
| Rabi rate 10 kHz | 32.4 [14.2, 50.6] | 86.9 | 94.1 | 83.7 | 95.5 |

::: {custom-style="Table Note"}
^a^ Repeats the nominal condition. The t intervals are not limited to the range from 0 to 100%
:::

<!-- S10 -->
::: {custom-style="Table Caption"}
**Table S10** Every one-factor test with centered Rabi: lock within ±1 kHz (%)
:::

| Test | PPO, new models | Nominal tracker | Matched tracker | Hill climbing | No control |
|:------------------------------|:------------------------|:---------------|:---------------|:---------------|:------------|
| Random walk^a^ | 65.6 [63.6, 67.7] | 55.9 | 55.9 | 61.1 | 13.8 |
| Ornstein–Uhlenbeck drift | 68.9 [65.9, 71.9] | 57.7 | 66.1 | 61.1 | 45.6 |
| 1/f-like drift | 57.9 [56.6, 59.3] | 56.0 | 55.3 | 49.8 | 45.0 |
| Telegraph drift | 71.9 [66.8, 76.9] | 84.0 | 83.9 | 63.1 | 18.4 |
| Sinusoidal drift | 72.5 [68.5, 76.4] | 49.4 | 52.6 | 66.8 | 20.7 |
| Drift step 250 Hz | 74.5 [69.1, 79.9] | 61.5 | 62.9 | 67.4 | 20.5 |
| Drift step 500 Hz^a^ | 65.6 [63.6, 67.7] | 55.9 | 55.9 | 61.1 | 13.8 |
| Drift step 1,000 Hz | 40.2 [38.4, 42.1] | 44.6 | 43.7 | 37.5 | 8.0 |
| Drift step 2,000 Hz | 11.4 [10.2, 12.5] | 28.4 | 28.1 | 9.0 | 4.6 |
| Drift step 4,000 Hz | 4.4 [4.2, 4.5] | 12.6 | 13.4 | 4.4 | 3.4 |
| 64 shots | 62.2 [60.6, 63.8] | 55.9 | 55.9 | 56.4 | 13.8 |
| 128 shots | 63.9 [62.2, 65.6] | 56.1 | 56.1 | 59.0 | 13.8 |
| 256 shots | 65.0 [63.1, 66.8] | 56.2 | 56.2 | 59.8 | 13.8 |
| 512 shots | 65.5 [63.6, 67.4] | 56.2 | 56.2 | 60.5 | 13.8 |
| 1,024 shots^a^ | 65.6 [63.6, 67.7] | 55.9 | 55.9 | 61.1 | 13.8 |
| 4,096 shots | 65.7 [63.6, 67.7] | 60.7 | 60.7 | 61.2 | 13.8 |
| 16,384 shots | 65.9 [63.7, 68.0] | 73.4 | 73.4 | 61.2 | 13.8 |
| Readout error 0% | 65.0 [63.5, 66.5] | 54.4 | 56.0 | 61.3 | 13.8 |
| Readout error 2%^a^ | 65.6 [63.6, 67.7] | 55.9 | 55.9 | 61.1 | 13.8 |
| Readout error 5% | 64.5 [61.6, 67.4] | 59.3 | 56.0 | 60.7 | 13.8 |
| Readout error 10% | 55.9 [50.6, 61.2] | 59.2 | 56.7 | 59.4 | 13.8 |
| Readout error 20% | 43.2 [36.0, 50.4] | 57.4 | 55.3 | 56.7 | 13.8 |
| Delay 0 steps^a^ | 65.6 [63.6, 67.7] | 55.9 | 55.9 | 61.1 | 13.8 |
| Delay 1 step | 0.4 [0.2, 0.6] | 39.2 | 39.2 | 4.8 | 13.8 |
| Delay 2 steps | 16.5 [11.7, 21.3] | 14.9 | 14.9 | 3.3 | 13.8 |
| Delay 3 steps | 5.4 [3.1, 7.7] | 11.1 | 11.1 | 4.2 | 13.8 |
| 6-bit control | 64.2 [62.2, 66.2] | 56.4 | 56.4 | 64.3 | 13.8 |
| 8-bit control | 65.8 [63.8, 67.7] | 56.7 | 56.7 | 61.5 | 13.8 |
| 10-bit control | 65.6 [63.6, 67.7] | 56.6 | 56.6 | 61.5 | 13.8 |
| 12-bit control^a^ | 65.6 [63.6, 67.7] | 55.9 | 55.9 | 61.1 | 13.8 |
| 16-bit control | 65.7 [63.7, 67.7] | 56.2 | 56.2 | 61.1 | 13.8 |
| Rabi rate 2.5 kHz | 44.3 [42.1, 46.4] | 58.2 | 61.8 | 57.2 | 13.8 |
| Rabi rate 5 kHz^a^ | 65.6 [63.6, 67.7] | 55.9 | 55.9 | 61.1 | 13.8 |
| Rabi rate 10 kHz | 35.7 [30.6, 40.9] | 27.7 | 56.3 | 44.4 | 13.8 |

::: {custom-style="Table Note"}
^a^ Repeats the nominal condition
:::

<!-- S11 -->
::: {custom-style="Table Caption"}
**Table S11** Every one-factor test for the original and interim PPO models: lock within ±1 kHz (%)
:::

| Test | Original, dither | Original, centered Rabi | Interim, dither | Interim, centered Rabi |
|:----------------------------|:----------------------|:----------------------|:----------------------|:----------------------|
| Random walk^a^ | 90.1 [88.0, 92.3] | 68.5 [65.4, 71.6] | 88.8 [80.2, 97.5] | 62.6 [58.9, 66.3] |
| Ornstein–Uhlenbeck drift | 91.5 [90.1, 92.9] | 73.3 [72.1, 74.6] | 87.8 [74.7, 100.9] | 65.2 [59.2, 71.2] |
| 1/f-like drift | 73.3 [71.7, 74.8] | 59.9 [59.1, 60.7] | 71.9 [63.6, 80.3] | 55.7 [52.6, 58.9] |
| Telegraph drift | 95.3 [93.5, 97.1] | 80.0 [76.8, 83.2] | 90.1 [76.6, 103.5] | 68.8 [60.4, 77.2] |
| Sinusoidal drift | 98.0 [96.4, 99.6] | 76.2 [73.7, 78.7] | 93.5 [81.7, 105.4] | 66.6 [60.2, 73.0] |
| Drift step 250 Hz | 98.8 [97.3, 100.3] | 82.7 [79.0, 86.3] | 94.0 [81.1, 106.9] | 71.1 [62.5, 79.8] |
| Drift step 500 Hz^a^ | 90.1 [88.0, 92.3] | 68.5 [65.4, 71.6] | 88.8 [80.2, 97.5] | 62.6 [58.9, 66.3] |
| Drift step 1,000 Hz | 62.9 [61.1, 64.7] | 39.0 [35.7, 42.4] | 62.9 [60.0, 65.8] | 39.3 [37.4, 41.2] |
| Drift step 2,000 Hz | 27.2 [23.8, 30.5] | 10.5 [9.4, 11.7] | 25.9 [22.5, 29.2] | 11.1 [10.2, 12.0] |
| Drift step 4,000 Hz | 6.8 [6.2, 7.4] | 4.3 [4.1, 4.4] | 6.8 [6.5, 7.1] | 4.3 [4.1, 4.4] |
| 64 shots | 83.7 [81.5, 85.8] | 64.3 [61.3, 67.4] | 83.0 [74.7, 91.2] | 59.7 [56.5, 62.9] |
| 128 shots | 86.9 [84.8, 88.9] | 66.6 [63.6, 69.7] | 85.9 [77.4, 94.3] | 61.4 [58.0, 64.8] |
| 256 shots | 88.7 [86.6, 90.8] | 67.7 [64.7, 70.6] | 87.6 [79.0, 96.2] | 61.8 [58.2, 65.5] |
| 512 shots | 89.6 [87.5, 91.8] | 68.4 [65.3, 71.4] | 88.4 [79.7, 97.1] | 62.4 [58.8, 66.1] |
| 1,024 shots^a^ | 90.1 [88.0, 92.3] | 68.5 [65.4, 71.6] | 88.8 [80.2, 97.5] | 62.6 [58.9, 66.3] |
| 4,096 shots | 90.5 [88.3, 92.7] | 68.7 [65.6, 71.7] | 89.2 [80.5, 97.9] | 63.0 [59.2, 66.7] |
| 16,384 shots | 90.6 [88.4, 92.8] | 68.9 [65.8, 72.1] | 89.3 [80.5, 98.0] | 62.9 [59.1, 66.7] |
| Readout error 0% | 90.4 [88.3, 92.4] | 68.6 [65.6, 71.6] | 88.6 [79.6, 97.5] | 62.5 [59.2, 65.7] |
| Readout error 2%^a^ | 90.1 [88.0, 92.3] | 68.5 [65.4, 71.6] | 88.8 [80.2, 97.5] | 62.6 [58.9, 66.3] |
| Readout error 5% | 89.5 [87.0, 92.0] | 66.5 [62.1, 71.0] | 89.0 [80.7, 97.3] | 62.5 [57.9, 67.2] |
| Readout error 10% | 87.8 [84.3, 91.3] | 58.7 [51.1, 66.3] | 88.3 [80.8, 95.8] | 58.7 [53.9, 63.5] |
| Readout error 20% | 79.0 [69.5, 88.6] | 42.2 [36.9, 47.4] | 79.9 [73.3, 86.6] | 44.0 [38.9, 49.1] |
| Delay 0 steps^a^ | 90.1 [88.0, 92.3] | 68.5 [65.4, 71.6] | 88.8 [80.2, 97.5] | 62.6 [58.9, 66.3] |
| Delay 1 step | 52.4 [43.0, 61.8] | 0.5 [0.1, 0.9] | 60.3 [50.1, 70.5] | 0.9 [−0.1, 1.8] |
| Delay 2 steps | 25.7 [20.4, 31.1] | 18.8 [11.7, 25.8] | 30.2 [21.7, 38.6] | 13.4 [8.9, 17.9] |
| Delay 3 steps | 14.4 [9.8, 19.1] | 4.3 [2.9, 5.6] | 15.1 [9.5, 20.8] | 5.6 [3.7, 7.6] |
| 6-bit control | 87.6 [85.4, 89.9] | 66.6 [63.8, 69.5] | 86.3 [77.6, 95.0] | 61.7 [58.2, 65.3] |
| 8-bit control | 90.0 [87.8, 92.2] | 68.6 [65.6, 71.6] | 88.8 [80.4, 97.3] | 62.7 [58.9, 66.6] |
| 10-bit control | 90.1 [87.9, 92.3] | 68.6 [65.5, 71.7] | 88.8 [80.1, 97.5] | 62.8 [59.1, 66.5] |
| 12-bit control^a^ | 90.1 [88.0, 92.3] | 68.5 [65.4, 71.6] | 88.8 [80.2, 97.5] | 62.6 [58.9, 66.3] |
| 16-bit control | 90.1 [87.9, 92.3] | 68.5 [65.4, 71.5] | 88.8 [80.0, 97.5] | 62.9 [59.2, 66.6] |
| Rabi rate 2.5 kHz | 75.0 [67.3, 82.7] | 41.8 [36.7, 46.9] | 61.5 [49.1, 74.0] | 39.1 [35.5, 42.7] |
| Rabi rate 5 kHz^a^ | 90.1 [88.0, 92.3] | 68.5 [65.4, 71.6] | 88.8 [80.2, 97.5] | 62.6 [58.9, 66.3] |
| Rabi rate 10 kHz | 36.5 [20.7, 52.3] | 40.1 [35.7, 44.4] | 37.1 [27.1, 47.0] | 31.9 [25.7, 38.1] |

::: {custom-style="Table Note"}
^a^ Repeats the nominal condition
:::

<!-- S12 -->
::: {custom-style="Table Caption"}
**Table S12** Every joint-grid condition with dither: lock within ±1 kHz (%)
:::

| Drift step, readout error | PPO, new models | Nominal tracker | Matched tracker | Configured PID | Oracle |
|:------------------------------|:------------------------|:---------------|:---------------|:---------------|:------------|
| 250 Hz, 0% | 99.6 [99.4, 99.8] | 100.0 | 100.0 | 100.0 | 100.0 |
| 250 Hz, 2% | 99.7 [99.5, 99.9] | 100.0 | 100.0 | 100.0 | 100.0 |
| 250 Hz, 5% | 99.7 [99.6, 99.9] | 100.0 | 100.0 | 100.0 | 100.0 |
| 250 Hz, 10% | 99.6 [99.2, 100.0] | 100.0 | 100.0 | 100.0 | 100.0 |
| 250 Hz, 20% | 88.4 [72.2, 104.5] | 99.9 | 100.0 | 99.9 | 100.0 |
| 500 Hz, 0% | 91.9 [90.8, 93.1] | 95.2 | 95.1 | 95.1 | 95.4 |
| 500 Hz, 2% | 92.2 [91.1, 93.3] | 95.2 | 95.2 | 95.1 | 95.4 |
| 500 Hz, 5% | 92.4 [91.5, 93.3] | 94.9 | 95.0 | 94.8 | 95.4 |
| 500 Hz, 10% | 91.8 [90.5, 93.1] | 94.5 | 94.9 | 94.5 | 95.4 |
| 500 Hz, 20% | 79.7 [65.9, 93.5] | 91.9 | 94.4 | 92.8 | 95.4 |
| 1,000 Hz, 0% | 64.2 [62.9, 65.5] | 68.2 | 68.2 | 68.0 | 68.3 |
| 1,000 Hz, 2% | 64.2 [62.8, 65.5] | 68.3 | 68.1 | 67.9 | 68.3 |
| 1,000 Hz, 5% | 64.1 [62.6, 65.5] | 68.0 | 68.0 | 67.7 | 68.3 |
| 1,000 Hz, 10% | 62.8 [60.9, 64.7] | 66.2 | 68.0 | 66.5 | 68.3 |
| 1,000 Hz, 20% | 54.2 [46.2, 62.2] | 61.1 | 67.8 | 62.8 | 68.3 |
| 2,000 Hz, 0% | 27.3 [23.7, 30.9] | 38.9 | 38.8 | 37.3 | 38.9 |
| 2,000 Hz, 2% | 26.5 [22.5, 30.5] | 38.8 | 38.9 | 36.7 | 38.9 |
| 2,000 Hz, 5% | 25.5 [21.2, 29.7] | 38.5 | 38.8 | 36.2 | 38.9 |
| 2,000 Hz, 10% | 23.2 [18.4, 28.0] | 38.1 | 38.7 | 34.7 | 38.9 |
| 2,000 Hz, 20% | 16.9 [12.0, 21.8] | 35.4 | 38.7 | 30.6 | 38.9 |
| 4,000 Hz, 0% | 6.4 [5.6, 7.2] | 20.4 | 21.1 | 11.2 | 21.1 |
| 4,000 Hz, 2% | 6.4 [5.6, 7.2] | 20.2 | 21.0 | 10.8 | 21.1 |
| 4,000 Hz, 5% | 6.4 [5.7, 7.2] | 20.2 | 21.0 | 10.7 | 21.1 |
| 4,000 Hz, 10% | 6.3 [5.6, 7.0] | 19.5 | 20.7 | 9.9 | 21.1 |
| 4,000 Hz, 20% | 6.0 [5.3, 6.7] | 17.9 | 20.8 | 7.9 | 21.1 |


<!-- S13 -->
::: {custom-style="Table Caption"}
**Table S13** Every joint-grid condition with centered Rabi: lock within ±1 kHz (%)
:::

| Drift step, readout error | PPO, new models | Nominal tracker | Matched tracker | Hill climbing | No control |
|:------------------------------|:------------------------|:---------------|:---------------|:---------------|:------------|
| 250 Hz, 0% | 74.5 [70.3, 78.7] | 61.0 | 62.8 | 68.3 | 24.1 |
| 250 Hz, 2% | 75.2 [69.8, 80.7] | 60.7 | 62.8 | 67.8 | 24.1 |
| 250 Hz, 5% | 73.3 [66.3, 80.4] | 63.7 | 61.6 | 66.8 | 24.1 |
| 250 Hz, 10% | 55.6 [43.2, 67.9] | 65.3 | 62.2 | 65.4 | 24.1 |
| 250 Hz, 20% | 35.5 [23.0, 48.0] | 69.9 | 64.9 | 61.4 | 24.1 |
| 500 Hz, 0% | 65.5 [63.8, 67.1] | 54.6 | 56.4 | 61.0 | 16.2 |
| 500 Hz, 2% | 66.3 [64.2, 68.3] | 55.7 | 55.7 | 61.0 | 16.2 |
| 500 Hz, 5% | 65.2 [62.3, 68.1] | 59.4 | 56.5 | 60.4 | 16.2 |
| 500 Hz, 10% | 56.1 [50.6, 61.7] | 59.8 | 56.7 | 59.3 | 16.2 |
| 500 Hz, 20% | 43.0 [35.8, 50.3] | 57.5 | 54.9 | 56.9 | 16.2 |
| 1,000 Hz, 0% | 40.7 [38.9, 42.5] | 43.1 | 43.2 | 39.0 | 9.2 |
| 1,000 Hz, 2% | 41.0 [39.2, 42.7] | 44.9 | 43.6 | 38.3 | 9.2 |
| 1,000 Hz, 5% | 41.0 [39.5, 42.5] | 46.3 | 43.7 | 38.2 | 9.2 |
| 1,000 Hz, 10% | 40.5 [39.0, 41.9] | 45.2 | 43.6 | 37.5 | 9.2 |
| 1,000 Hz, 20% | 35.6 [32.5, 38.7] | 42.2 | 44.0 | 36.4 | 9.2 |
| 2,000 Hz, 0% | 11.9 [10.6, 13.3] | 27.2 | 27.1 | 9.3 | 4.8 |
| 2,000 Hz, 2% | 11.8 [10.4, 13.1] | 28.4 | 27.8 | 9.3 | 4.8 |
| 2,000 Hz, 5% | 12.1 [11.0, 13.2] | 28.1 | 27.6 | 9.2 | 4.8 |
| 2,000 Hz, 10% | 12.1 [10.9, 13.3] | 27.5 | 27.6 | 8.4 | 4.8 |
| 2,000 Hz, 20% | 11.2 [10.1, 12.4] | 25.5 | 26.7 | 8.3 | 4.8 |
| 4,000 Hz, 0% | 4.5 [4.3, 4.7] | 12.9 | 13.6 | 3.8 | 3.4 |
| 4,000 Hz, 2% | 4.5 [4.3, 4.6] | 12.8 | 13.3 | 4.5 | 3.4 |
| 4,000 Hz, 5% | 4.5 [4.3, 4.7] | 12.0 | 13.3 | 4.4 | 3.4 |
| 4,000 Hz, 10% | 4.4 [4.2, 4.6] | 12.6 | 12.8 | 4.3 | 3.4 |
| 4,000 Hz, 20% | 4.5 [4.2, 4.8] | 12.2 | 13.2 | 4.5 | 3.4 |


<!-- S14 -->
::: {custom-style="Table Caption"}
**Table S14** Lock with Qiskit Aer minus lock with our simulator (percentage points)
:::

| Probe | Controller | Difference | Resampled over |
|:--------------------|:--------------------------------|:----------------------------|:------------------------|
| Centered Rabi | PPO, five original models | −0.13 [−0.31, 0.08] | Models |
| Centered Rabi | Hill climbing | −0.07 [−0.35, 0.21] | Episodes |
| Dither | PPO, five original models | 0.05 [−0.01, 0.12] | Models |
| Dither | Configured PID | 0.04 [−0.06, 0.13] | Episodes |
| Ramsey | PPO, five original models | 0.01 [−0.08, 0.07] | Models |
| Ramsey | Configured PID | −0.02 [−0.18, 0.14] | Episodes |

::: {custom-style="Table Note"}
Nominal condition, 400 matched episodes. Brackets give 95% bootstrap intervals
:::
