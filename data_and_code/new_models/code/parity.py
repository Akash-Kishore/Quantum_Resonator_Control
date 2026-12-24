"""Check that this copy of the evaluator reproduces the sealed scores of a published model."""
import sys
from pathlib import Path
import numpy as np
from evaluate_seeds import score
Q = Path(r'C:\Projects\MiniProject_Sem4\qstudy')
probe = sys.argv[1]
for cond, n in (('nom', 1000), ('ofat_drift_sigma_2000', 300), ('ofat_readout_0.2', 300), ('g2_sigmaRO_3_2', 100)):
    new = score(probe, Q / 'runs' / f'rl__{probe}__plain' / 'seed_104', cond, n)
    with np.load(Q / 'results' / 'sealed' / f'z1__rl__{probe}__plain_s104__{cond}.npz') as old:
        print(probe, cond, 'identical:', all(np.array_equal(new[k], old[k]) for k in new if k in old.files), 'keys', sum(k in old.files for k in new))
