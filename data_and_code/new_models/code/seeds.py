"""Shared settings of the independent-seed retraining."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / 'code'
PROBES = ('dither', 'rabi')
N_WORKERS = 8
# Stable-Baselines3 gives worker i the seed (model seed + i). A spacing of 10
# keeps the eight workers of every model apart from every other model.
MODEL_SEEDS = tuple(range(2010, 2101, 10))
EVAL_BASE = 900000            # same evaluation episodes as the sealed runs
WIDTHS = (500, 1000, 2000, 3333, 5000)
BURN_IN = 20
EARLIER_SEEDS = tuple(range(101, 111))
EARLIER_ROOT = Path(r'C:\Projects\PAPERFIX\data_new\D')   # read only
def run_dir(probe, seed, root=None):
    return (root or ROOT) / 'runs' / f'rl__{probe}__plain' / f'seed_{seed}'
