"""Run the fixed-flank follow-up again and compare the tracking error of every step with the stored values.

Used by check.py. Arguments: "some" or "all", processes, file for the results.
"""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
FLANK = Path(__file__).resolve().parents[1] / "flank"
RUNS = [(f"S{s}_{p}", False) for s in (0, 1, 2) for p in ("rabi", "flank", "dither")] + [(f"S2_{p}_calibrated", True) for p in ("flank", "dither")]


def work(job):
    name, calibrated = job
    sys.path.insert(0, str(FLANK / "simulator"))
    import controllers
    import envs
    folder = FLANK / ("calibrated" if calibrated else "data")
    record = json.loads((folder / f"{name}.json").read_text(encoding="utf-8-sig"))
    if calibrated:                                      # the tracker is told the true readout error
        controllers.NOMINAL_ASSUMPTION_N0.update({k: record["cfg"][k] for k in ("e01", "e10")})
    env = envs.BatchEnv(record["cfg"], record["episodes"], record["seed_base"])
    env.reset()
    tracker = controllers.BayesTracker(env.cfg, assumed="nominal", env_view=env)
    errors = np.stack([env.step(tracker.act(None))[3]["e"] for _ in range(env.T)])
    with np.load(folder / f"{name}.npz") as stored:
        old = stored["errors"]
    lock = lambda e: 100 * float((np.abs(e[20:]) <= 1000).mean())
    return name, "S2" if calibrated else name[:2], bool(np.array_equal(errors, old)), lock(errors) - lock(old)


if __name__ == "__main__":
    size, processes, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    jobs = RUNS if size == "all" else [r for r in RUNS if r[0] in ("S0_flank", "S1_dither", "S2_flank", "S2_flank_calibrated")]
    with ProcessPoolExecutor(processes) as pool:
        # calibrated runs change a setting of the module, so they get processes of their own
        rows = list(pool.map(work, [j for j in jobs if not j[1]]))
    with ProcessPoolExecutor(processes) as pool:
        rows += list(pool.map(work, [j for j in jobs if j[1]]))
    Path(out).write_text(json.dumps(rows), encoding="utf-8")
