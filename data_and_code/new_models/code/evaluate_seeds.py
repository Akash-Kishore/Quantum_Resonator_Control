"""Score one model on the same episodes and conditions as the sealed evaluation."""
import csv, os, sys, time
from pathlib import Path
CODE = Path(__file__).resolve().parent
sys.path[:0] = [str(CODE), str(CODE / 'qstudy')]
import numpy as np
import torch
torch.set_num_threads(1)   # the sealed scores were produced with one thread
import stress
from envs import DEFAULT_CFG
from evaluate import run_batch
from seeds import EARLIER_ROOT, EVAL_BASE, ROOT, WIDTHS, run_dir

def conditions(probe):
    ofat = [c for c in stress.list_conds('ofat') if c != 'nom' and stress.applies_to(c, probe)]
    joint = [c for c in stress.list_conds('grids') if 'sigmaRO' in c]
    assert (len(ofat), len(joint)) == (34, 25), (len(ofat), len(joint))
    return [('nominal', 'nom', 1000)] + [('one_factor', c, 300) for c in ofat] + [('joint_grid', c, 100) for c in joint]

def score(probe, model_dir, cond, count):
    cfg = {**DEFAULT_CFG, 'probe': probe, **stress.cond_cfg(cond)}
    m = run_batch(cfg, count, EVAL_BASE, f'rl:{model_dir}', str(model_dir), 0)[0]
    return {k: np.asarray(m[k]) for k in [f'lock_w{w}' for w in WIDTHS] + ['rms', 'med_abs', 'lock_lost']}

if __name__ == '__main__':
    probe, seed = sys.argv[1], int(sys.argv[2])
    earlier = sys.argv[3:] == ['earlier']      # score the December retraining on the same episodes
    model = run_dir(probe, seed, EARLIER_ROOT if earlier else None)
    out = ROOT / 'eval' / f"{'earlier_' if earlier else ''}{probe}_s{seed}.npz"
    if out.exists():
        print('exists', out); raise SystemExit
    t, data = time.time(), {}
    for panel, cond, count in conditions(probe):
        for k, v in score(probe, model, cond, count).items():
            assert v.shape == (count,) and np.isfinite(v).all(), (cond, k)
            data[f'{panel}|{cond}|{k}'] = v
    tmp = out.with_suffix('.tmp.npz'); np.savez_compressed(tmp, **data); os.replace(tmp, out)
    print(f'EVAL {probe} {seed} done in {time.time() - t:.0f}s', flush=True)
