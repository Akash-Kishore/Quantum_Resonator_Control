"""Recalculate the files in reference/ from the raw scores and compare them.

Run:  python -B paper/recompute.py

Some intervals in reference/ come from random resamples. Where the seed is known the ends must be equal;
for the two others (the Aer check and the paired comparison of the interim models) only the means and tests are compared.
"""
from itertools import product
import csv
import sys

import numpy as np

from results import CALIBRATED, FLANK, HERE, JOINT, NOMINAL, ONE, ROOT, SEEDS, EVAL, interval, welch
from stored import FIRST, stored

REFERENCE = HERE / "reference"
DRAWS, SEED = 10000, 1729


def table(name):
    with open(REFERENCE / name, newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def cells(tests):
    one = sorted(f"ofat_{c}" for c in ONE if tests != "norep" or c not in NOMINAL)
    return sorted(JOINT) if tests == "joint" else one


def new_scores(name, tests, key):
    with np.load(EVAL / f"{name}.npz") as z:
        return np.stack([z[f"{'joint_grid' if c.startswith('g2') else 'one_factor'}|{c}|{key}"] for c in cells(tests)])


def comparisons():
    """The four comparisons with t, Welch and bootstrap intervals, for three sets of models, two tolerances and three sets of tests."""
    draw = lambda g, x: x[g.integers(0, len(x), (DRAWS, len(x)))].mean(axis=1)
    found = {}
    for width in (1000, 2000):
        key = f"lock_w{width}"
        for tests in ("one", "norep", "joint"):
            old = lambda stem: np.stack([stored(f"{stem}__{c}")[key] for c in cells(tests)])
            control = {("bayes", p): 100 * old(f"z1__base_ctrl_bayes_nominal_{p}").mean(axis=0) for p in ("dither", "rabi")}
            control["pid", "dither"] = 100 * old("z1__base_ctrl_pid_dither").mean(axis=0)
            for models in SEEDS:
                ppo = {}
                for p in ("dither", "rabi"):
                    ppo[p] = np.array([100 * (old(f"z1__rl__{p}__plain_s{s}") if models == "original" else
                                              new_scores(f"{'earlier_' if models == 'interim' else ''}{p}_s{s}", tests, key)).mean() for s in SEEDS[models]])
                for metric, probe, a, b in (("ppo_gain", "dither_minus_rabi", ppo["dither"], ppo["rabi"]), ("ppo_minus_bayes", "dither", ppo["dither"], control["bayes", "dither"]),
                                            ("ppo_minus_pid", "dither", ppo["dither"], control["pid", "dither"]), ("ppo_minus_bayes", "rabi", ppo["rabi"], control["bayes", "rabi"])):
                    g = np.random.default_rng(SEED)
                    boot = draw(g, a)
                    boot = boot - draw(g, b)
                    middle = welch(a, b) if metric == "ppo_gain" else interval(a, b.mean())
                    found[models, metric, probe, tests, width] = [*middle, *np.percentile(boot, [2.5, 97.5])]
    names, gap, count = {"independent_seed": "new", "advancing_reset": "interim", "original": "original"}, 0, 0
    for r in table("T8_independent_seed_comparisons.csv"):
        if r["boot_low_pp"]:
            tests = "joint" if r["family"] == "joint" else "norep" if r["subset"] == "without_nominal_repeats" else "one"
            mine = found[names[r["models"]], r["metric"], r["probe"], tests, int(float(r["width_hz"]))]
            gap = max(gap, *(abs(float(r[k]) - v) for k, v in zip(("point_pp", "ci_low_pp", "ci_high_pp", "boot_low_pp", "boot_high_pp"), mine)))
            count += 1
    return "comparisons with t and bootstrap intervals", count, gap, 1e-9


def fixed_flank():
    """Lock of the Bayesian tracker with three probes, from the stored tracking error of every step."""
    pick = np.random.default_rng(SEED).integers(1000, size=(DRAWS, 1000))
    def errors(path):
        with np.load(path) as z:
            return np.abs(z["errors"][20:])
    raw = {(s, p): errors(FLANK / f"{s}_{p}.npz") for s in ("S0", "S1", "S2") for p in ("rabi", "flank", "dither")}
    gap, count = 0, 0
    rows = [r for r in table("flank_followup.csv") if r["metric"] == "lock_pp"]
    for width in sorted({float(r["width_hz"]) for r in rows}):
        lock = {k: 100 * (e <= width).mean(axis=0) for k, e in raw.items()}
        for p in ("rabi", "flank", "dither"):
            lock["equal_weight", p] = np.mean([lock[s, p] for s in ("S0", "S1", "S2")], axis=0)
        for s in ("S0", "S1", "S2", "equal_weight"):
            lock[s, "dither_minus_flank"] = lock[s, "dither"] - lock[s, "flank"]
            lock[s, "dither_minus_centered"] = lock[s, "dither"] - lock[s, "rabi"]
            lock[s, "flank_minus_centered"] = lock[s, "flank"] - lock[s, "rabi"]
        for r in (r for r in rows if float(r["width_hz"]) == width):
            x = lock[r["setting"], r["arm_or_contrast"]]
            mine = [x.mean(), *np.quantile(x[pick].mean(axis=1), [.025, .975])]
            gap = max(gap, *(abs(float(r[k]) - v) for k, v in zip(("point", "ci_low", "ci_high"), mine)))
            count += 1
    lock = {p: 100 * (raw["S2", p] <= 1000).mean(axis=0) for p in ("flank", "dither")}
    for p in ("flank", "dither"):
        lock[f"{p}_original"], lock[f"{p}_calibrated"] = lock.pop(p), 100 * (errors(CALIBRATED / f"S2_{p}_calibrated.npz") <= 1000).mean(axis=0)
    for k in ("original", "calibrated"):
        lock[f"G_{k}"] = lock[f"dither_{k}"] - lock[f"flank_{k}"]
    lock["change_in_gap"] = lock["G_calibrated"] - lock["G_original"]
    for r in table("s2_readout_calibration_followup.csv"):
        if r["outcome"] == "lock":
            x = lock[r["comparison"]]
            gap = max(gap, *(abs(float(r[k]) - v) for k, v in zip(("point", "ci_low", "ci_high"), [x.mean(), *np.quantile(x[pick].mean(axis=1), [.025, .975])])))
            count += 1
    return "fixed flank and calibration, with intervals", count, gap, 1e-9


def probe_response():
    """Expected signal and Fisher information per shot at the nominal settings (Eqs. 5 and 6 of the paper)."""
    omega, shift, e = 5000.0, 2500.0, .02
    def p(d):
        root = np.sqrt(1 + (d / omega) ** 2)
        return e + (1 - 2 * e) * np.sin(np.pi / 2 * root) ** 2 / root ** 2
    def slope(d):          # derivative of p with respect to the detuning
        root = np.sqrt(1 + (d / omega) ** 2)
        s, c, dr = np.sin(np.pi / 2 * root), np.cos(np.pi / 2 * root), d / (omega ** 2 * root)
        return (1 - 2 * e) * dr * (np.pi * s * c / root ** 2 - 2 * s ** 2 / root ** 3)
    info = lambda d: 1e6 * slope(d) ** 2 / (p(d) * (1 - p(d)))          # per kHz squared
    gap, count = 0, 0
    for r in table("probe_response.csv"):
        d = float(r["detuning_hz"])
        mine = dict(centered_response=p(d), flank_response=p(d - shift), dither_difference=p(d - shift) - p(d + shift),
                    centered_info=info(d), flank_info=info(d - shift), dither_info=(info(d - shift) + info(d + shift)) / 2)
        gap = max(gap, *(abs(float(r[k]) - v) for k, v in mine.items()))
        count += len(mine)
    return "expected signal and Fisher information", count, gap, 1e-9


def interim_pairs():
    """The planned comparison of the interim models with the original models of the same seed, on separate episodes."""
    result, gap, count, p = [], 0, 0, {}
    rows = {(r["probe"], r["endpoint"]): r for r in table("tier2_D_paired.csv")}
    for probe in ("dither", "rabi", "ramsey_iq"):
        with np.load(ROOT / "interim_models/paired_scores" / f"{probe}.npz") as z:
            one = [str(c) != "nom" for c in z["conditions"]]
            nominal = (z["interim_nominal"] / 180).mean(1) - (z["original_nominal"] / 180).mean(1)
            average = (z["interim_one_factor"] / 180).mean(2).mean(1) - (z["original_one_factor"] / 180).mean(2).mean(1)
        for endpoint, d in (("P1 nominal", nominal), ("P2 OFAT", average)):
            row = rows[probe, endpoint]
            theirs = [float(x.split(":")[1]) for x in row["differences"].split(";")]
            gap = max(gap, np.abs(d - theirs).max(), abs(100 * d.mean() - float(row["delta_pp"])) / 100)
            count += 11
        flips = np.abs(np.array(list(product((1, -1), repeat=10))) @ average)
        p[probe] = np.mean(flips >= abs(average.sum()) - 1e-12)
        gap = max(gap, abs(p[probe] - float(rows[probe, "P2 OFAT"]["p_raw"])))
    top = 0
    for k, probe in enumerate(sorted(p, key=p.get)):
        top = max(top, min(1, (3 - k) * p[probe]))
        gap = max(gap, abs(top - float(rows[probe, "P2 OFAT"]["p_holm"])))
    return "paired comparison of the interim models, differences and tests", count, gap, 1e-9


def aer():
    """Lock with Qiskit Aer minus lock with the simulator of the study, on the same episodes."""
    gap, count = 0, 0
    with np.load(ROOT / "aer_check/loop_lock.npz") as z:
        for r in table("tier2_A2_paired.csv"):
            if r["arm"] == "PPO":
                keys = [f"{r['probe']}__plain_s{s}" for s in range(101, 106)]
            else:
                keys = [f"{r['probe']}__{r['arm']}"]
            difference = np.mean([z[k + "__aer"].astype(float) - z[k + "__surrogate"] for k in keys]) / 180
            gap = max(gap, abs(100 * difference - float(r["delta_pp"])))
            count += 1
    with np.load(ROOT / "aer_check/single_measurements.npz") as z:
        for r in table("tier2_A1_fidelity.csv"):
            key = f"{r['probe']}__{int(float(r['detuning_hz']))}__{r['channel']}"
            gap = max(gap, abs(z[key + "__aer"].mean() - z[key + "__surrogate"].mean() - float(r["delta"])))
            count += 1
    return "check with Qiskit Aer, mean differences", count, gap, 1e-9


def main():
    good = True
    for part in (comparisons, fixed_flank, probe_response, interim_pairs, aer):
        name, count, gap, limit = part()
        good &= gap <= limit
        print(f"  {'agree ' if gap <= limit else 'DIFFER'} {name}: {count} rows or values, largest gap {gap:.1e}")
    return 0 if good else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
