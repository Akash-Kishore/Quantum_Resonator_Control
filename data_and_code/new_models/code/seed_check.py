"""Fingerprint the drift every training worker really receives, through the trainer's own path."""
import collections, hashlib, json, os, sys
from pathlib import Path
CODE = Path(__file__).resolve().parent
sys.path[:0] = [str(CODE), str(CODE / 'qstudy')]
import numpy as np
from seeds import ROOT, MODEL_SEEDS, N_WORKERS

def fingerprints(spec, seed, episodes=2):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from train_ppo import make_envs
    raw = make_envs(dict(spec['env']), N_WORKERS, seed, None, lightweight=True)
    venv = VecNormalize(raw, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
    model = PPO('MlpPolicy', venv, device='cpu', n_steps=256, batch_size=256, seed=seed)
    model.env.reset()
    out, x = [], []
    for t in range(200 * episodes):
        _, _, done, info = model.env.step(np.zeros((N_WORKERS, 1), np.float32))
        x.append([i['x'] for i in info])
        if done.any():
            assert done.all()
            a = np.array(x); x = []
            out += [(seed, w, len(out) // N_WORKERS, hashlib.sha256(a[:, w].tobytes()).hexdigest()) for w in range(N_WORKERS)]
    venv.close()
    return out

if __name__ == '__main__':
    probe = sys.argv[1]
    spec = json.loads((ROOT / 'configs' / f'{probe}_advancing_config.json').read_text())
    report = {'probe': probe}
    for name, seeds in (('old_seeds_control', (101, 102)), ('new_seeds', MODEL_SEEDS)):
        rows = [r for s in seeds for r in fingerprints(spec, s)]
        owners = collections.defaultdict(set)
        for s, w, e, h in rows: owners[h].add(s)
        report[name] = {'seeds': list(seeds), 'streams': len(rows), 'distinct': len(owners),
                        'shared_between_models': sum(len(v) > 1 for v in owners.values())}
        if name == 'new_seeds': report['hashes'] = sorted(owners)
    (ROOT / 'logs' / f'seed_check_{probe}.json').write_text(json.dumps(report, indent=1))
    print({k: v for k, v in report.items() if k != 'hashes'})
