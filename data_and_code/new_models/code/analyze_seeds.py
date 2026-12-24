"""Compare the independent-seed models with the original models and the classical controllers."""
import csv, json, sys
from pathlib import Path
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
import numpy as np
from scipy.stats import mannwhitneyu, t as student
from seeds import EARLIER_SEEDS, MODEL_SEEDS, PROBES, ROOT
SEALED = Path(r'C:\Projects\MiniProject_Sem4\qstudy\results\sealed')
OLD_SEEDS, DRAWS, SEED = tuple(range(101, 111)), 10000, 1729
REPEATS = {'ofat_action_delay_0', 'ofat_dac_bits_12', 'ofat_drift_kind_gaussian', 'ofat_drift_sigma_500', 'ofat_omega_5000', 'ofat_readout_0.02', 'ofat_shots_1024'}

def panels(probe):
    with np.load(ROOT / 'eval' / f'{probe}_s{MODEL_SEEDS[0]}.npz') as z:
        names = {tuple(k.split('|')[:2]) for k in z.files}
    one = sorted(c for p, c in names if p == 'one_factor')
    return {'one_factor_34': one, 'one_factor_27_unique': [c for c in one if c not in REPEATS],
            'joint_grid_25': sorted(c for p, c in names if p == 'joint_grid')}

def new(probe, seed, cells, key, prefix=''):
    with np.load(ROOT / 'eval' / f'{prefix}{probe}_s{seed}.npz') as z:
        return np.stack([z[('joint_grid' if c.startswith('g2') else 'one_factor') + f'|{c}|{key}'] for c in cells])

def sealed(stem, cells, key):
    out = []
    for c in cells:
        with np.load(SEALED / f'{stem}__{c}.npz') as z: out.append(z[key])
    return np.stack(out)

def ci(x): return tuple(float(v) for v in np.percentile(x, [2.5, 97.5]))

def main():
    rows, per_model = [], []
    for width in (1000, 2000):
        key = f'lock_w{width}'
        for panel in ('one_factor_34', 'one_factor_27_unique', 'joint_grid_25'):
            score, ctl = {}, {}
            for p in PROBES:
                cells = panels(p)[panel]
                score['new', p] = np.array([100 * new(p, s, cells, key).mean() for s in MODEL_SEEDS])
                score['earlier', p] = np.array([100 * new(p, s, cells, key, 'earlier_').mean() for s in EARLIER_SEEDS])
                score['original', p] = np.array([100 * sealed(f'z1__rl__{p}__plain_s{s}', cells, key).mean() for s in OLD_SEEDS])
                for name, stem in (('bayes', f'z1__base_ctrl_bayes_nominal_{p}'), ('pid', 'z1__base_ctrl_pid_dither')):
                    if name == 'pid' and p != 'dither': continue
                    ctl[name, p] = 100 * sealed(stem, cells, key).mean(axis=0)     # by episode index
                for which, seeds in (('new', MODEL_SEEDS), ('earlier', EARLIER_SEEDS), ('original', OLD_SEEDS)):
                    per_model += [dict(models=which, probe=p, seed=s, panel=panel, width_hz=width, lock=v) for s, v in zip(seeds, score[which, p])]
            for which in ('new', 'earlier', 'original'):
                def add(name, a, b, controller):
                    g = np.random.default_rng(SEED); n = len(a)
                    boot = a[g.integers(0, n, (DRAWS, n))].mean(axis=1)
                    boot = boot - b[g.integers(0, len(b), (DRAWS, len(b)))].mean(axis=1)
                    lo, hi = ci(boot); d = a.mean() - b.mean()
                    if controller:
                        h = student.ppf(.975, n - 1) * a.std(ddof=1) / n ** .5; p = None; ahead = int((a > b.mean()).sum())
                    else:
                        va, vb = a.var(ddof=1) / n, b.var(ddof=1) / len(b)
                        h = student.ppf(.975, (va + vb) ** 2 / (va ** 2 / (n - 1) + vb ** 2 / (len(b) - 1))) * (va + vb) ** .5
                        p = float(mannwhitneyu(a, b, method='exact').pvalue); ahead = int((a.min() > b.max()))
                    rows.append(dict(models=which, comparison=name, panel=panel, width_hz=width, mean_a=a.mean(), mean_b=b.mean(), difference=d,
                                     boot_low=lo, boot_high=hi, t_low=d - h, t_high=d + h, p_mann_whitney=p, models_ahead_or_full_separation=ahead))
                add('dither PPO - rabi PPO', score[which, 'dither'], score[which, 'rabi'], False)
                add('dither PPO - dither Bayes', score[which, 'dither'], ctl['bayes', 'dither'], True)
                add('dither PPO - dither PID', score[which, 'dither'], ctl['pid', 'dither'], True)
                add('rabi PPO - rabi Bayes', score[which, 'rabi'], ctl['bayes', 'rabi'], True)
    for name, data in (('comparisons', rows), ('per_model', per_model)):
        with (ROOT / 'results' / f'{name}.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, list(data[0])); w.writeheader(); w.writerows(data)
    for r in rows:
        if r['width_hz'] == 1000: print(f"{r['panel']:22s} {r['comparison']:27s} {r['models']:9s} {r['mean_a']:.2f} {r['mean_b']:.2f} diff {r['difference']:+.2f} boot [{r['boot_low']:+.2f}, {r['boot_high']:+.2f}] t [{r['t_low']:+.2f}, {r['t_high']:+.2f}]")

if __name__ == '__main__':
    main()
