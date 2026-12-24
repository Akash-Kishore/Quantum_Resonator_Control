# Independent-seed retraining: analysis plan

Written on 23 December 2026, before any of the 20 models was trained.

## Question

Neighbouring models in the original study and in the December retraining shared most of their training data. Do the four main comparisons hold when all 10 models of each probe are trained on separate data?

## What changes and what does not

- **Changed:** the model seeds are 2010, 2020, … 2100 instead of 101 to 110. Worker *i* uses model seed + *i*, so this spacing keeps all 80 training streams of a probe apart. `logs/seed_check_*.json` records the test: 160 of 160 sampled streams are distinct for each probe, while old seeds 101 and 102 share 14 of their 18.
- **Unchanged from the December retraining:** code, PPO settings, 2,000,000 steps, fresh episodes after every reset, one thread, and checkpoint choice by the best validation score. That validation uses four conditions, two of which are identical.

## Evaluation

Every model is scored on the sealed evaluation episodes (seed base 900000): 1,000 nominal episodes, 300 for each of the 34 one-factor labels, and 100 for each of the 25 joint-grid cells. The classical controllers keep their sealed scores on the same episodes. The December models are scored on these episodes too.

These episodes were already analysed for the original models. No new model is selected or tuned on them.

## Comparisons

1. Dither PPO minus Rabi PPO
2. Dither PPO minus dither Bayesian tracker (nominal)
3. Dither PPO minus dither PID
4. Rabi PPO minus Rabi Bayesian tracker (nominal)

- **Primary:** mean lock within ±1 kHz, on the 34 one-factor labels and on the joint grid.
- **Secondary:** the 27 one-factor labels that do not repeat the nominal condition, and lock within ±2 kHz.
- **Primary interval:** 95% t interval across the 10 models (Welch interval for comparison 1).
- **Secondary interval:** bootstrap over models and controller episodes, 10,000 draws, seed 1729.
- The intervals are not adjusted for multiple comparisons.

## How the results will be read

- **Holds:** the new primary interval excludes zero in the original direction.
- **Not confirmed:** the interval includes zero.
- **Contradicted:** the interval excludes zero in the opposite direction.

Where the new and original models disagree, the paper follows the new models and reports both.

## Rules

- All 20 models are reported, whatever they score. None is dropped, replaced or retrained because of its score.
- A run that crashes is restarted from the beginning with the same seed, and its partial folder is kept.
- Any change to this plan is written below with its date and reason.
