"""Score the new and the interim models again and compare every episode with the stored scores.

Used by check.py. Arguments: number of conditions per model (0 for all 60), processes, file for the results.
"""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"          # the stored scores were made with one thread

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "new_models/code"))


def work(job):
    import numpy as np
    from evaluate_seeds import conditions, score
    folder, prefix, probe, seed, each = job
    model = ROOT / folder / "runs" / f"rl__{probe}__plain" / f"seed_{seed}"
    order = sorted(conditions(probe), key=lambda c: (c[2] > 300, hashlib.sha256(f"{prefix}{probe}{seed}{c[1]}".encode()).hexdigest()))
    rows = []
    with np.load(ROOT / "new_models/eval" / f"{prefix}{probe}_s{seed}.npz") as stored:
        for panel, condition, count in order[:each or None]:
            new = score(probe, model, condition, count)
            same = all(np.array_equal(value, stored[f"{panel}|{condition}|{key}"]) for key, value in new.items())
            rows.append((f"{prefix}{probe}_s{seed}", condition, same, 100 * float(new["lock_w1000"].mean() - stored[f"{panel}|{condition}|lock_w1000"].mean())))
    return rows


if __name__ == "__main__":
    each, processes, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    jobs = [("new_models", "", p, s, each) for p in ("dither", "rabi") for s in range(2010, 2101, 10)]
    jobs += [("interim_models", "earlier_", p, s, each) for p in ("dither", "rabi") for s in range(101, 111)]
    with ProcessPoolExecutor(processes) as pool:
        rows = [row for part in pool.map(work, jobs) for row in part]
    Path(out).write_text(json.dumps(rows), encoding="utf-8")
