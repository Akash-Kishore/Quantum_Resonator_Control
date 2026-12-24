"""Collect the numbers behind the paper's figures from the raw scores.

Run:  python -B paper/figure_data.py     writes results/figure_data/*.csv
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student

from stored import evaluations, stored

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NEW = ROOT / "new_models/eval"
REFERENCE = HERE / "reference"
OUT = ROOT / "results/figure_data"
sys.path.append(str(ROOT / "first_plan/qstudy"))
import stress

WIDTHS = (500, 1000, 2000, 3333, 5000)
PROBES = ("rabi", "dither")
SEEDS = {"original": range(101, 111), "new": range(2010, 2101, 10)}
FIXED = {("bayes", "rabi"): "bayes_nominal_rabi", ("bayes", "dither"): "bayes_nominal_dither",
         ("pid", "dither"): "pid_dither",
         ("true_params", "rabi"): "bayes_oracle_rabi", ("true_params", "dither"): "bayes_oracle_dither",
         ("ceiling", "rabi"): "oracle_rabi", ("ceiling", "dither"): "oracle_dither",
         ("none", "rabi"): "noctrl_rabi", ("none", "dither"): "noctrl_dither"}
NOMINAL = {"drift_sigma": "500", "readout": "0.02", "shots": "1024", "omega": "5000",
           "action_delay": "0", "dac_bits": "12", "drift_kind": "gaussian"}


def split(cell):
    if cell.startswith("g2_"):
        return "joint", "grid", cell.removeprefix("g2_sigmaRO_")
    factor = next(f for f in NOMINAL if cell.startswith(f"ofat_{f}_"))
    return "one_factor", factor, cell.removeprefix(f"ofat_{factor}_")


def cells():
    found = sorted(name.split("__")[-1] for name in evaluations() if name.startswith("z1__base_ctrl_bayes_nominal_dither__"))
    keep = [c for c in found if c.startswith(("ofat_", "g2_sigmaRO_"))]
    assert (sum(c.startswith("ofat_") for c in keep), sum(c.startswith("g2_") for c in keep)) == (34, 25)
    return keep


def scores():
    labels, jobs = cells(), []
    for (controller, probe), name in FIXED.items():
        jobs += [(controller, probe, "fixed", 0, c, f"z1__base_ctrl_{name}__{c}") for c in labels]
    for probe in PROBES:
        jobs += [("ppo", probe, "original", s, c, f"z1__rl__{probe}__plain_s{s}__{c}")
                 for s in SEEDS["original"] for c in labels]

    def sealed(job):
        *key, cell, path = job
        with stored(path) as f:
            return [(*key, cell, w, f[f"lock_w{w}"].size, 100 * f[f"lock_w{w}"].mean()) for w in WIDTHS]

    def retrained(job):
        probe, seed = job
        with np.load(NEW / f"{probe}_s{seed}.npz") as f:
            return [("ppo", probe, "new", seed, c, w, (v := f[f"{split(c)[0].replace('joint', 'joint_grid')}|{c}|lock_w{w}"]).size,
                     100 * v.mean()) for c in labels for w in WIDTHS]

    with ThreadPoolExecutor(8) as pool:
        rows = [r for part in pool.map(sealed, jobs) for r in part]
        rows += [r for part in pool.map(retrained, [(p, s) for p in PROBES for s in SEEDS["new"]]) for r in part]
    frame = pd.DataFrame(rows, columns="controller probe models seed cell width_hz episodes lock_pct".split())
    parts = pd.DataFrame([split(c) for c in frame.cell], columns=["family", "factor", "value"])
    return pd.concat([frame, parts], axis=1)


def interval(values):
    v = np.asarray(values, float)
    half = student.ppf(.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else np.nan
    return pd.Series({"lock_pct": v.mean(), "ci_low": v.mean() - half, "ci_high": v.mean() + half, "models_n": v.size})


def grid_setting(value):
    cfg = stress.cond_cfg(f"g2_sigmaRO_{value}")
    assert cfg["e01"] == cfg["e10"]
    return cfg["drift_sigma"], cfg["e01"]


def check(per_model, summary):
    """Every number shared with the verified manuscript tables must agree."""
    t8 = pd.read_csv(REFERENCE / "T8_independent_seed_per_model.csv")
    t8 = t8[(t8.subset == "all_labels") & t8.models.isin(["original", "independent_seed"])].copy()
    t8["models"] = t8.models.replace({"independent_seed": "new"})
    both = per_model[per_model.controller == "ppo"].merge(
        t8, left_on=["models", "family", "probe", "width_hz", "seed"], right_on=["models", "family", "probe", "width_hz", "model_seed"])
    assert len(both) == len(t8) == 160, (len(both), len(t8))
    gap = (both.lock_pct - both.lock_pp).abs().max()
    lock = pd.read_csv(REFERENCE / "lock_results.csv")
    lock = lock[lock.metric.isin(["ppo_lock", "bayes_lock"])].copy()
    lock["controller"] = lock.metric.str.removesuffix("_lock")
    old = summary[summary.models.isin(["original", "fixed"])].merge(lock, on=["controller", "family", "probe", "width_hz"])
    assert len(old) == 40, len(old)
    gap_old = (old.lock_pct - old.point_pp).abs().max()
    assert max(gap, gap_old) < 1e-8, (gap, gap_old)
    print(f"agrees with the verified tables: {len(both)} per-model values (max difference {gap:.1e}), "
          f"{len(old)} means (max difference {gap_old:.1e})")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = scores()
    keys = ["controller", "models", "probe"]
    per_model = raw.groupby([*keys, "family", "width_hz", "seed"], as_index=False).lock_pct.mean()
    summary = per_model.groupby([*keys, "family", "width_hz"]).lock_pct.apply(interval).unstack().reset_index()
    check(per_model, summary)
    primary = raw[raw.width_hz == 1000]
    by_condition = primary.groupby([*keys, "family", "factor", "value"]).lock_pct.apply(interval).unstack().reset_index()
    stress = by_condition[by_condition.family == "one_factor"].drop(columns="family").copy()
    stress["nominal"] = [NOMINAL[f] == v for f, v in zip(stress.factor, stress.value)]
    joint = by_condition[by_condition.family == "joint"].drop(columns=["family", "factor"]).copy()
    joint[["drift_sigma_hz", "readout_error"]] = [grid_setting(v) for v in joint.value]
    per_model.to_csv(OUT / "lock_per_model.csv", index=False)
    summary.to_csv(OUT / "lock_summary.csv", index=False)
    stress.to_csv(OUT / "lock_by_stressor.csv", index=False)
    joint.drop(columns="value").to_csv(OUT / "lock_joint_grid.csv", index=False)
    comparisons = pd.read_csv(REFERENCE / "T8_independent_seed_comparisons.csv")
    comparisons.to_csv(OUT / "comparisons.csv", index=False)
    pd.read_csv(REFERENCE / "probe_response.csv").to_csv(OUT / "probe_response.csv", index=False)
    flank = pd.read_csv(REFERENCE / "flank_followup.csv")
    flank[flank.metric == "lock_pp"].to_csv(OUT / "flank_lock.csv", index=False)
    calibrated = pd.read_csv(REFERENCE / "s2_readout_calibration_followup.csv")
    calibrated[calibrated.outcome == "lock"].to_csv(OUT / "flank_calibrated.csv", index=False)
    print({p.name: len(pd.read_csv(p)) for p in sorted(OUT.glob("*.csv"))})


if __name__ == "__main__":
    main()
