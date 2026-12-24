"""Collect every main result of the paper from the raw score files.

Run:  python -B results_reference.py     writes RESULTS_REFERENCE.md
It only reads the sealed scores. check_text.py uses the same numbers to check the sections.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEALED = ROOT / "MiniProject_Sem4/qstudy/results/sealed"
EVAL = ROOT / "PAPERFIX_SEEDS/eval"
FLANK = HERE.parent / "run2/data_new"
CALIBRATED = HERE.parent / "final_closeout/s2"
WIDTHS = [500, 1000, 2000, 3333, 5000]
FACTORS = {"drift_kind": ["gaussian", "ou", "onef", "telegraph", "sinusoid"], "drift_sigma": [250, 500, 1000, 2000, 4000],
           "shots": [64, 128, 256, 512, 1024, 4096, 16384], "readout": ["0", "0.02", "0.05", "0.1", "0.2"], "action_delay": [0, 1, 2, 3],
           "dac_bits": [6, 8, 10, 12, 16], "omega": [2500, 5000, 10000]}
NOMINAL = ["drift_kind_gaussian", "drift_sigma_500", "shots_1024", "readout_0.02", "action_delay_0", "dac_bits_12", "omega_5000"]
ONE = [f"{f}_{v}" for f, values in FACTORS.items() for v in values]
JOINT = [f"g2_sigmaRO_{i}_{j}" for i in range(5) for j in range(5)]
SIGMA, READOUT = [250, 500, 1000, 2000, 4000], [0, 2, 5, 10, 20]
SETS = {"one": list(range(34)), "norep": [i for i, c in enumerate(ONE) if c not in NOMINAL], "joint": list(range(34, 59))}
SEEDS = {"new": range(2010, 2101, 10), "interim": range(101, 111), "original": range(101, 111)}
CLASSICAL = {("bayes", "dither"): "bayes_nominal_dither", ("bayes", "rabi"): "bayes_nominal_rabi", ("matched", "dither"): "bayes_oracle_dither",
             ("matched", "rabi"): "bayes_oracle_rabi", ("pid", "dither"): "pid_dither", ("hill", "rabi"): "hill_rabi", ("oracle", "none"): "oracle_dither", ("none", "none"): "noctrl_dither"}


def sealed(stem):
    rows = []
    for c in ONE + JOINT:
        with np.load(SEALED / f"{stem}__{c if c[:2] == 'g2' else 'ofat_' + c}.npz") as z:
            rows.append([100 * z[f"lock_w{w}"].mean() for w in WIDTHS])
    return np.array(rows)


def evaluated(name):
    with np.load(EVAL / f"{name}.npz") as z:
        return np.array([[100 * z[f"{'joint_grid|' if c[:2] == 'g2' else 'one_factor|ofat_'}{c}|lock_w{w}"].mean() for w in WIDTHS] for c in ONE + JOINT])


def load():
    """Lock in percent, as model x test x tolerance."""
    jobs = {}
    with ThreadPoolExecutor(8) as pool:
        for probe in ("dither", "rabi"):
            jobs["new", probe] = [pool.submit(evaluated, f"{probe}_s{s}") for s in SEEDS["new"]]
            jobs["interim", probe] = [pool.submit(evaluated, f"earlier_{probe}_s{s}") for s in SEEDS["interim"]]
            jobs["original", probe] = [pool.submit(sealed, f"z1__rl__{probe}__plain_s{s}") for s in SEEDS["original"]]
        for key, stem in CLASSICAL.items():
            jobs[key] = [pool.submit(sealed, f"z1__base_ctrl_{stem}")]
        return {key: np.stack([job.result() for job in found]) for key, found in jobs.items()}


def nominal():
    """Lock within ±1 kHz in the nominal condition (1,000 episodes), the other outcome named in the first plan."""
    def read(path, key):
        with np.load(path) as z:
            assert z[key].shape == (1000,), path
            return 100 * z[key].mean()
    own, new = "lock_w1000", "nominal|nom|lock_w1000"
    out = {}
    for probe in ("dither", "rabi"):
        out["new", probe] = [read(EVAL / f"{probe}_s{s}.npz", new) for s in SEEDS["new"]]
        out["interim", probe] = [read(EVAL / f"earlier_{probe}_s{s}.npz", new) for s in SEEDS["interim"]]
        out["original", probe] = [read(SEALED / f"z1__rl__{probe}__plain_s{s}__nom.npz", own) for s in SEEDS["original"]]
    for key, stem in CLASSICAL.items():
        out[key] = [read(SEALED / f"z1__base_ctrl_{stem}__nom.npz", own)]
    return {key: np.array(values) for key, values in out.items()}


def interval(models, minus=0.0):
    """Mean and 95% t interval over the models, minus a fixed score."""
    x = np.asarray(models) - minus
    half = student.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return np.array([x.mean(), x.mean() - half, x.mean() + half])


def welch(a, b):
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    half = student.ppf(.975, (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))) * (va + vb) ** .5
    return a.mean() - b.mean() + np.array([0, -half, half])


class Scores:
    def __init__(self):
        self.data, self.nominal = load(), nominal()

    def models(self, key, tests="one", width=1000):
        return self.data[key][:, SETS[tests] if tests in SETS else [(ONE + JOINT).index(tests)], WIDTHS.index(width)].mean(1)

    def mean(self, key, tests="one", width=1000):
        return self.models(key, tests, width).mean()

    def ppo(self, probe, tests="one", width=1000, models="new"):
        return interval(self.models((models, probe), tests, width))

    def gain(self, tests="one", width=1000, models="new"):
        return welch(self.models((models, "dither"), tests, width), self.models((models, "rabi"), tests, width))

    def versus(self, probe, other, tests="one", width=1000, models="new"):
        return interval(self.models((models, probe), tests, width), self.mean((other, probe), tests, width))

    def at_nominal(self, models="new"):
        """The four planned differences in the nominal condition, and PPO's own scores there."""
        d, r, c = self.nominal[models, "dither"], self.nominal[models, "rabi"], {k: self.nominal[k][0] for k in CLASSICAL}
        return {"dither": interval(d), "rabi": interval(r), "gain": welch(d, r), "dither-bayes": interval(d, c["bayes", "dither"]),
                "dither-pid": interval(d, c["pid", "dither"]), "rabi-bayes": interval(r, c["bayes", "rabi"])}

    def bayes_gain(self, tests="one", width=1000):
        return self.mean(("bayes", "dither"), tests, width) - self.mean(("bayes", "rabi"), tests, width)

    def gain_difference(self, tests="one", width=1000, models="new"):
        g = self.gain(tests, width, models)
        return self.bayes_gain(tests, width) - g[[0, 2, 1]]

    def grid(self, key):
        """Joint grid at ±1 kHz: rows are drift steps, columns are readout errors."""
        return self.data[key][:, SETS["joint"], 1].mean(0).reshape(5, 5)

    def per_test(self, probe, other):
        """For each one-factor test: PPO's interval against the fixed score of the other controller."""
        out = {}
        for c in ONE:
            out[c] = self.versus(probe, other, c)
        return out


def flank(draws=10000, seed=20261223):
    """The follow-up with 1,000 matched episodes per point; intervals from paired resamples of the episodes."""
    rng = np.random.default_rng(seed)
    lock = {}
    for setting in ("S0", "S1", "S2"):
        for probe in ("rabi", "flank", "dither"):
            with np.load(FLANK / f"{setting}_{probe}.npz") as z:
                lock[setting, probe] = 100 * (np.abs(z["errors"][20:]) <= 1000).mean(0)
    for probe in ("flank", "dither"):
        with np.load(CALIBRATED / f"S2_{probe}_calibrated.npz") as z:
            lock["S2 calibrated", probe] = 100 * (np.abs(z["errors"][20:]) <= 1000).mean(0)
    picks = {s: rng.integers(0, 1000, (draws, 1000)) for s in ("S0", "S1", "S2")}
    out, boot = {}, {}
    for (setting, probe), values in lock.items():
        out[setting, probe] = values.mean()
    for setting in ("S0", "S1", "S2", "S2 calibrated"):
        diff = lock[setting, "dither"] - lock[setting, "flank"]
        boot[setting] = diff[picks[setting[:2]]].mean(1)
        out[setting, "dither-flank"] = np.array([diff.mean(), *np.percentile(boot[setting], [2.5, 97.5])])
    planned = ("S0", "S1", "S2")
    for probe in ("rabi", "flank", "dither"):
        out["mean", probe] = np.mean([out[s, probe] for s in planned])
    out["mean", "dither-flank"] = np.array([np.mean([out[s, "dither-flank"][0] for s in planned]), *np.percentile(sum(boot[s] for s in planned) / 3, [2.5, 97.5])])
    return out


iv = lambda x, d=1: f"{x[0]:.{d}f} [{x[1]:.{d}f}, {x[2]:.{d}f}]".replace("-", "−")
sg = lambda x, d=1: f"{x[0]:+.{d}f} [{x[1]:+.{d}f}, {x[2]:+.{d}f}]".replace("-", "−")
LABEL = {"one": "One-factor tests (34)", "norep": "Without nominal repeats (27)", "joint": "Joint grid (25)"}


def write(s, f):
    L = ["# Results reference", "", "Written by `results_reference.py` from the raw score files. Lock in percent, differences in percentage points, 95% intervals in brackets.",
         "Every section of the paper takes its numbers from here. Do not edit by hand.", ""]
    table = lambda head, rows: L.extend(["| " + " | ".join(head) + " |", "|" + " --- |" * len(head), *("| " + " | ".join(r) + " |" for r in rows), ""])
    L.append("## 1. Average lock at ±1 kHz\n")
    rows = [[f"PPO, {m} models, {p}", *(iv(s.ppo(p, t, models=m), 2) for t in SETS)] for m in SEEDS for p in ("dither", "rabi")]
    rows += [[" ".join(k), *(f"{s.mean(k, t):.2f}" for t in SETS)] for k in CLASSICAL]
    table(["Controller", *LABEL.values()], rows)
    L.append("## 2. Comparisons at ±1 kHz\n\nComparisons 1 to 4 were planned for the new models on all three sets of tests. The difference in gains was not planned.\n")
    rows = []
    for m in SEEDS:
        for name, fn in (("1 PPO: dither − rabi", lambda t: s.gain(t, models=m)), ("2 dither: PPO − Bayes", lambda t: s.versus("dither", "bayes", t, models=m)),
                         ("3 dither: PPO − PID", lambda t: s.versus("dither", "pid", t, models=m)), ("4 rabi: PPO − Bayes", lambda t: s.versus("rabi", "bayes", t, models=m)),
                         ("Bayes gain − PPO gain", lambda t: s.gain_difference(t, models=m))):
            rows.append([m, name, *(sg(fn(t), 2) for t in SETS)])
    table(["Models", "Comparison", *LABEL.values()], rows)
    L.append("Bayes gain from dither: " + ", ".join(f"{LABEL[t]} {s.bayes_gain(t):+.2f}" for t in SETS) + "\n")
    L.append("Single models, one-factor average (sorted):\n")
    L.extend(f"- {m}, {p}: " + ", ".join(f"{v:.1f}" for v in np.sort(s.models((m, p)))) for m in SEEDS for p in ("dither", "rabi"))
    L.append("\n## 3. Other tolerances, new models\n\nPlanned at ±2 kHz. Not planned at ±0.5, ±3.33 and ±5 kHz.\n")
    rows = [[LABEL[t], f"±{w / 1000:g} kHz", *(f"{s.mean(k, t, w):.1f}" for k in (("new", "dither"), ("new", "rabi"), ("bayes", "dither"), ("bayes", "rabi"), ("pid", "dither"))),
             sg(s.gain(t, w)), sg(s.versus("dither", "bayes", t, w)), sg(s.versus("dither", "pid", t, w)), sg(s.versus("rabi", "bayes", t, w))] for t in ("one", "joint") for w in WIDTHS]
    table(["Tests", "Tolerance", "PPO dither", "PPO rabi", "Bayes dither", "Bayes rabi", "PID", "PPO dither − rabi", "dither PPO − Bayes", "dither PPO − PID", "rabi PPO − Bayes"], rows)
    L.append("## 4. Each one-factor test at ±1 kHz, new models (not planned)\n")
    rows = [[c, iv(s.ppo("dither", c)), *(f"{s.mean(k, c):.1f}" for k in (("bayes", "dither"), ("matched", "dither"), ("pid", "dither"))), iv(s.ppo("rabi", c)),
             *(f"{s.mean(k, c):.1f}" for k in (("bayes", "rabi"), ("matched", "rabi"), ("oracle", "none"))), sg(s.gain(c)), f"{s.bayes_gain(c):+.1f}".replace("-", "−")] for c in ONE]
    table(["Test", "PPO dither", "Bayes dither", "Matched dither", "PID", "PPO rabi", "Bayes rabi", "Matched rabi", "Oracle", "PPO gain", "Bayes gain"], rows)
    L.append("## 5. Joint grid at ±1 kHz, new models (single cells not planned)\n\nRows: drift step (Hz). Columns: readout error (%).\n")
    d, r, bd, br, pid = (s.grid(k) for k in (("new", "dither"), ("new", "rabi"), ("bayes", "dither"), ("bayes", "rabi"), ("pid", "dither")))
    for name, g in (("PPO dither", d), ("PPO rabi", r), ("Bayes dither", bd), ("Bayes rabi", br), ("PID dither", pid), ("PPO dither − rabi", d - r), ("Bayes dither − rabi", bd - br),
                    ("rabi: PPO − Bayes", r - br), ("dither: PPO − Bayes", d - bd), ("dither: PPO − PID", d - pid)):
        L.append(f"**{name}**\n")
        table(["", *map(str, READOUT)], [[str(q), *(f"{v:.1f}".replace("-", "−") for v in row)] for q, row in zip(SIGMA, g)])
    L.append("## 6. Fixed flank and calibration, nominal Bayesian tracker, 1,000 episodes per point\n\nS0 nominal, S1 drift step 1 kHz, S2 readout error 20%. The first three settings were planned. The calibrated repeat was added after the first result was seen.\n")
    rows = [[k, *(f"{f[k, p]:.2f}" if (k, p) in f else "not run" for p in ("rabi", "flank", "dither")), sg(f[k, "dither-flank"], 2)] for k in ("S0", "S1", "S2", "mean", "S2 calibrated")]
    table(["Setting", "Rabi", "Flank", "Dither", "Dither − flank"], rows)
    (HERE / "RESULTS_REFERENCE.md").write_text("\n".join(L), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write(Scores(), flank())
    print("wrote RESULTS_REFERENCE.md")
