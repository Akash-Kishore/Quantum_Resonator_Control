1 Purpose and hypothesis

Purpose: fix the PPO hyperparameters (learning rate, entropy coefficient, discount
gamma) on a dedicated TUNE seed (100) and a reduced step budget (1M steps) before
any confirmatory training, so that the Stage-12 candidate trainings use one frozen
setting. Hypothesis: within the pre-registered grid, the learning rate dominates
the outcome and the entropy bonus trades exploration for final lock quality.

2 Physics and mathematics

PPO objective with clipped surrogate L = E[min(r*A, clip(r, 1+-eps)*A)] and value
loss; r = pi_new/pi_old. Hyperparameters: learning rate alpha (1e-4, 3e-4),
entropy coefficient c_ent (0, 0.003), discount gamma (0.99, 0.995). Validation
score: mean lock proxy on a fixed validation batch every 100k steps
(train_ppo.py, val_every); the tuning criterion is the best validation score
(best_val in the train summaries).

3 Implementation

- Grid configs: configs\tune__lr<lr>__ent<ent>__gam<gam>.json (8 points), generated
  with the Stage-11 generator (C:\Projects\MiniProject_Sem4_QSTUDY_WORK\tools).
- Training: train_ppo.py --config configs\tune__*.json --seed 100
  --out runs\tune__*\seed_100.
- Validation-score logging: train_ppo.py (val_history in train_summary.json).

4 Parameters and defaults

| Parameter | Values swept |
|---|---|
| learning_rate | 1e-4, 3e-4 |
| ent_coef | 0, 0.003 |
| gamma | 0.99, 0.995 |
| total_steps | 1000000 (tune budget; candidates train 2M) |
| seed | 100 (tune seed, split tune) |
| other PPO settings | n_envs 8, n_steps 256, batch 256, epochs 10, clip 0.2 |

5 Validation tests

| Test | Expected | Observed | PASS/FAIL | Evidence |
|---|---|---|---|---|
| All 8 tuning runs complete with val_history | 8 summaries | 8/8 present | PASS | qstudy\runs\tune__lr3e4__ent0003__gam099\seed_100\train_summary.json (one per grid point, listed in results\tables\tuning_table.csv) |
| Tune-seed discipline (no val contamination) | seed 100 only, tune split | seed_100 dirs only | PASS | qstudy\runs\tune__*\seed_100 (no other seeds) |
| Tuning table regenerable from summaries | generator output matches files | regenerated identically | PASS | C:\Projects\MiniProject_Sem4_QSTUDY_WORK\tools\gen_doc_tables.py -> results\tables\tuning_table.csv |

6 Experiments

Design: full 2x2x2 grid on the tune seed 100 at 1M steps, one run per grid point,
device cpu (A9 note: the original tuning runs were wiped and retrained; the
s0z_ recovery batch completed them). Selection criterion: highest best_val.

7 Results

Table generated from the train summaries by
C:\Projects\MiniProject_Sem4_QSTUDY_WORK\tools\gen_doc_tables.py; CSV:
results\tables\tuning_table.csv (sorted by best_val).

| run | grid_point | steps | wall_s | best_val | steps_per_s | device |
|---|---|---|---|---|---|---|
| runs\tune__lr3e4__ent0003__gam099\seed_100 | tune__lr3e4__ent0003__gam099 | 1000000 | 546.8 | 0.8298 | 1828.9 | cpu |
| runs\tune__lr3e4__ent00__gam099\seed_100 | tune__lr3e4__ent00__gam099 | 1000000 | 548.3 | 0.8145 | 1823.9 | cpu |
| runs\tune__lr3e4__ent00__gam0995\seed_100 | tune__lr3e4__ent00__gam0995 | 1000000 | 544.1 | 0.7526 | 1837.8 | cpu |
| runs\tune__lr1e4__ent00__gam099\seed_100 | tune__lr1e4__ent00__gam099 | 1000000 | 564.1 | 0.7197 | 1772.6 | cpu |
| runs\tune__lr3e4__ent0003__gam0995\seed_100 | tune__lr3e4__ent0003__gam0995 | 1000000 | 548.4 | 0.6394 | 1823.3 | cpu |
| runs\tune__lr1e4__ent00__gam0995\seed_100 | tune__lr1e4__ent00__gam0995 | 1000000 | 559.0 | 0.5413 | 1788.9 | cpu |
| runs\tune__lr1e4__ent0003__gam099\seed_100 | tune__lr1e4__ent0003__gam099 | 1000000 | 572.1 | 0.5360 | 1748.1 | cpu |
| runs\tune__lr1e4__ent0003__gam0995\seed_100 | tune__lr1e4__ent0003__gam0995 | 1000000 | 564.7 | 0.4339 | 1771.0 | cpu |

Figures: F16 (training curves), F27 (seed variability) in figures\ (Stage 13 renders).

8 Interpretation

- SUPPORTED: the learning rate dominates - every lr=3e-4 point except one
  (lr3e4__ent0003__gam0995, 0.6394) beats every lr=1e-4 point (max 0.7197), and the
  top two points are both lr=3e-4 with gamma=0.99.
- MIXED: the entropy bonus ranks second at lr=3e4 (0.8298 with ent=0.003 versus
  0.8145 with ent=0) but hurts at lr=1e-4 (0.5360/0.4339 with ent=0.003 versus
  0.7197/0.5413 without); the effect is interaction-dependent, not monotone.
- The selected point for candidate training is lr=3e-4, ent=0.003, gamma=0.99
  (best_val 0.8298); this is an exploratory choice recorded before the Stage-11.8
  freeze draft, pending the controller's freeze approval.
- M2 F6 replicate (pre-freeze, CONTINUATION4): the top-2 margin (0.8298 vs 0.8145)
  was inside single-seed noise, so the choice was replicated on tuning seeds
  90-92 (1M steps, dither plain, gpu lane, m2f6_ jobs):

| config (lr, ent_coef, gamma) | seed 90 | seed 91 | seed 92 | 3-seed mean | 3-seed sd |
|---|---|---|---|---|---|
| tune__lr3e4__ent0003__gam099 (3e-4, 0.003, 0.99) | 0.8449 | 0.5401 | 0.8193 | 0.7348 | 0.1691 |
| tune__lr3e4__ent00__gam099 (3e-4, 0.0, 0.99) | 0.8554 | 0.4693 | 0.8326 | 0.7191 | 0.2166 |

  Rule (freeze addendum item 1): choose by the 3-seed mean; if the difference is
  smaller than the larger of the two sds, choose ent_coef 0.0 (the value used in the
  exploratory runs). Difference 0.0157 < sd 0.2166, so the FROZEN hyperparameters are
  learning_rate 3e-4, ent_coef 0.0, gamma 0.99 (2M steps for candidates).

9 Limitations and threats

- Single tune seed (100) per grid point by design (pre-registered budget); grid
  noise of order 0.05 in best_val cannot be averaged out.
- 1M-step budget; rankings may change at the 2M candidate budget.
- best_val is a training-time proxy (lock fraction on a fixed validation batch),
  not the sealed Stage-12 endpoint.
- The original tuning runs were lost in the A9 wipe and retrained; both generations
  used identical configs and seeds (anomaly record in
  C:\Projects\MiniProject_Sem4_QSTUDY_WORK\logs\events.md).

10 Reproduction commands

```
cd C:\Projects\MiniProject_Sem4\qstudy
python train_ppo.py --config configs\tune__lr3e4__ent0003__gam099.json --seed 100 --out runs\tune__lr3e4__ent0003__gam099\seed_100
```

11 Raw data paths with sha256 and database tables

- Training summaries: qstudy\runs\tune__<grid_point>\seed_100\train_summary.json
  (8 files; each contains config_hash, wall_seconds, best_val, val_history,
  versions).
- Table CSV: qstudy\results\tables\tuning_table.csv.
- Config files: qstudy\configs\tune__*.json (8 files).
- The runs table of qstudy\db\qstudy.sqlite is filled at Stage 13 (the tuning rows
  are file-sourced here).

