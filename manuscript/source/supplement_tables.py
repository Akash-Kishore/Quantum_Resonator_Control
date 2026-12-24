"""Compute every table of the Supplement from the raw score files.

Run:  python -B supplement_tables.py     writes supplement_tables.md, which build.py places in the Supplement,
      and compares each table with the project's own result tables. It only reads the scores.
"""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import mannwhitneyu

from check_text import check, iv as span, n, pts
from results_reference import HERE, JOINT, NOMINAL, ONE, READOUT, ROOT, SEALED, SEEDS, SIGMA, WIDTHS, Scores, interval

RESCORED = ROOT / "PAPERFIX/data_new/DR_rescore/sealed"          # the sealed DR files were scored under the wrong conditions
RUN2 = HERE.parent / "run2/tables"
RAMSEY = [c for c in ONE if not c.startswith("omega")] + [f"tau_{v}" for v in (25, 50, 100)] + [f"t2_{v}" for v in (25, 50, 100, 200, 800, "inf")]
CONFIGS = {"rabi__plain": ONE, "dither__plain": ONE, "ramsey_iq__plain": RAMSEY, "rabi__gru8": ONE, "ramsey_iq__gru8": RAMSEY,
           "dither__filter": ONE, "dither__DR": ONE, "dither__DRcurr": ONE, "dither__full": ONE}
PLAN = [("C-1", "dither__plain", "rabi__plain"), ("C-2", "ramsey_iq__plain", "dither__plain"), ("C-3", "dither__plain", "pid"), ("C-4", "dither__plain", "bayes"),
        ("C-5", "dither__filter", "dither__plain"), ("C-6", "rabi__gru8", "rabi__plain"), ("C-7", "dither__DRcurr", "dither__plain"), ("C-8", "dither__DRcurr", "dither__DR")]
minus = lambda text: text.replace("-", "−")
iv = lambda x: minus(f"{x[0]:.1f} [{x[1]:.1f}, {x[2]:.1f}]")
LABEL = {"drift_kind": {"gaussian": "Random walk", "ou": "Ornstein–Uhlenbeck drift", "onef": "1/f-like drift", "telegraph": "Telegraph drift", "sinusoid": "Sinusoidal drift"}}


def label(c):
    factor, value = c.rsplit("_", 1)
    text = {"drift_kind": lambda: LABEL["drift_kind"][value], "drift_sigma": lambda: f"Drift step {int(value):,} Hz", "shots": lambda: f"{int(value):,} shots",
            "readout": lambda: f"Readout error {100 * float(value):.0f}%", "action_delay": lambda: f"Delay {value} step" + ("" if value == "1" else "s"),
            "dac_bits": lambda: f"{value}-bit control", "omega": lambda: f"Rabi rate {float(value) / 1000:g} kHz"}[factor]()
    return text + ("^a^" if c in NOMINAL else "")


def lock(folder, stem, cond):
    with np.load(folder / f"{stem}__{cond}.npz") as z:
        return 100 * z["lock_w1000"].mean()


class Supplement:
    def __init__(self, s):
        self.s, self.table, self.hill = s, {}, s.data["hill", "rabi"][0, :, 1]
        with ThreadPoolExecutor(8) as pool:
            jobs = {}
            for name, tests in CONFIGS.items():
                folder = RESCORED if "__DR" in name else SEALED
                for seed in SEEDS["original"]:
                    jobs[name, seed] = [pool.submit(lock, folder, f"z1__rl__{name}_s{seed}", c) for c in ["nom", *(f"ofat_{t}" for t in tests)]]
            for ctrl in ("bayes_nominal_ramsey_iq", "bayes_oracle_ramsey_iq", "pid_ramsey_iq"):
                jobs[ctrl, 0] = [pool.submit(lock, SEALED, f"z1__base_ctrl_{ctrl}", c) for c in ["nom", *(f"ofat_{t}" for t in RAMSEY)]]
            rows = {key: np.array([j.result() for j in found]) for key, found in jobs.items()}
        self.nominal = {n: np.array([v[0] for (m, _), v in rows.items() if m == n]) for n, _ in rows}
        self.average = {n: np.array([v[1:].mean() for (m, _), v in rows.items() if m == n]) for n, _ in rows}
        self.ramsey34 = np.array([v[1:35].mean() for (m, _), v in rows.items() if m == "ramsey_iq__plain"])
        self.variants(), self.plan(), self.planned(), self.single_models(), self.tests(), self.joint(), self.aer()

    def add(self, number, caption, head, widths, body, note=""):
        dash = lambda w, i: ":" + "-" * w
        lines = ['::: {custom-style="Table Caption"}', f"**Table S{number}** {caption}", ":::", "", "| " + " | ".join(head) + " |",
                 "|" + "|".join(dash(w, i) for i, w in enumerate(widths)) + "|", *("| " + " | ".join(r) + " |" for r in body), ""]
        if note:
            lines += ['::: {custom-style="Table Note"}', note, ":::"]
        self.table[f"S{number}"] = "\n".join(lines)

    def variants(self):
        rows = [("rabi__plain", "Plain PPO", "Centered Rabi", "Original models of the main text"), ("dither__plain", "Plain PPO", "Dither", "Original models of the main text"),
                ("ramsey_iq__plain", "Plain PPO", "Ramsey", "Other probe"), ("rabi__gru8", "Memory", "Centered Rabi", "Sees the last eight steps through a gated recurrent unit"),
                ("ramsey_iq__gru8", "Memory", "Ramsey", "The same"), ("dither__filter", "Tracker inputs", "Dither", "Also sees the estimate and uncertainty of the nominal Bayesian tracker"),
                ("dither__DR", "Randomized training", "Dither", "Random conditions from the start"), ("dither__DRcurr", "Randomized training, gradual", "Dither", "Random conditions, introduced over the first half of training"),
                ("dither__full", "Combined", "Dither", "Memory, tracker inputs and gradual randomization, with an entropy coefficient of 0.003")]
        body = [[a, b, c, iv(interval(self.nominal[k])), iv(interval(self.average[k]))] for k, a, b, c in rows]
        for k, a in (("bayes_nominal_ramsey_iq", "Nominal Bayesian tracker"), ("bayes_oracle_ramsey_iq", "Matched Bayesian tracker"), ("pid_ramsey_iq", "Configured PID")):
            body.append([a, "Ramsey", "Not applicable", f"{self.nominal[k][0]:.1f}", f"{self.average[k][0]:.1f}"])
        self.add(1, "PPO variants and Ramsey probe of the first plan: lock within ±1 kHz (%)", ["Controller", "Probe", "Difference from plain PPO", "Nominal condition", "One-factor average"], [22, 14, 36, 20, 20], body,
                 "PPO rows give the mean over ten models (seeds 101–110) and its 95% t interval. The nominal condition has 1,000 episodes. The one-factor average covers 34 tests, or 40 for the Ramsey probe. All PPO models in this table were trained on replayed episodes")

    def plan(self, draws=100000):
        rng = np.random.default_rng(20261223)
        pick = rng.integers(0, 10, (draws, 10))
        fixed = {"pid": self.s.mean(("pid", "dither")), "bayes": self.s.mean(("bayes", "dither"))}
        original = {r["contrast"]: r for r in csv.DictReader(open(ROOT / "PAPERFIX/tables/T1_Z1_contrasts.csv", encoding="utf-8"))}
        self.contrast, p = {}, {}
        for name, a, b in PLAN:
            x = self.average[a]
            y = self.average[b] if b in self.average else np.full(10, fixed[b])
            diff = x - y
            row = dict(a=x.mean(), b=y.mean(), diff=diff.mean(), low=np.percentile(diff[pick].mean(1), 2.5), high=np.percentile(diff[pick].mean(1), 97.5), ahead=int((diff > 0).sum()))
            if b in self.average:
                test = mannwhitneyu(x, y, alternative="two-sided", method="exact")
                row.update(u=test.statistic, delta=np.sign(x[:, None] - y).mean())
                p[name] = test.pvalue
                row.update(mine=(row["low"], row["high"]), spread=diff.std() / 10 ** .5)
                row.update(low=100 * float(original[name]["ci_low"]), high=100 * float(original[name]["ci_high"]))      # the interval first reported
            self.contrast[name] = row
        worst = 0
        for i, name in enumerate(sorted(p, key=p.get)):                 # Holm over the eight planned comparisons
            worst = max(worst, min(1, p[name] * (len(PLAN) - i)))
            self.contrast[name].update(p=p[name], holm=worst)
        show = lambda v: f"{v:.2g}" if v >= 1e-3 else f"{v:.1e}".replace("e-0", " × 10^−") + "^"
        words = {"C-1": "Plain, dither − plain, Rabi", "C-2": "Plain, Ramsey − plain, dither", "C-3": "Plain, dither − PID", "C-4": "Plain, dither − nominal tracker", "C-5": "Tracker inputs − plain, dither",
                 "C-6": "Memory − plain, Rabi", "C-7": "Gradual randomization − plain, dither", "C-8": "Gradual − immediate randomization"}
        body = []
        for i, (name, _, _) in enumerate(PLAN):
            r = self.contrast[name]
            body.append([str(i + 1), words[name], minus(f"{r['diff']:.1f} [{r['low']:.1f}, {r['high']:.1f}]"),
                         *([f"{r['u']:.0f}", minus(f"{r['delta']:.2f}"), show(r["p"]), show(r["holm"])] if "u" in r else ["–"] * 4)])
        self.add(2, "The eight comparisons of the first plan, original models, one-factor average (percentage points)", ["No.", "Comparison", "Difference", "*U*", "Cliff’s delta", "*p*", "*p* after Holm"], [5, 36, 24, 7, 12, 16, 16], body,
                 "Brackets give 95% bootstrap intervals from paired resamples of the ten model seeds. Comparisons 3 and 4 are against fixed scores and have no rank test. The project’s first analysis resampled the episodes for these two, which gave narrower intervals: [−5.9, −5.5] and [−4.3, −3.9]. The Holm correction counts all eight comparisons. Comparisons 7 and 8 use the corrected scores (Section S1)")

    def planned(self):
        s = self.s
        order = [("PPO, dither − Rabi", "ppo_gain", "dither_minus_rabi", s.gain), ("Dither, PPO − tracker", "ppo_minus_bayes", "dither", lambda *a: s.versus("dither", "bayes", *a)),
                 ("Dither, PPO − PID", "ppo_minus_pid", "dither", lambda *a: s.versus("dither", "pid", *a)), ("Rabi, PPO − tracker", "ppo_minus_bayes", "rabi", lambda *a: s.versus("rabi", "bayes", *a))]
        boot = {}
        for r in csv.DictReader(open(RUN2 / "supplement/T8_independent_seed_comparisons.csv", encoding="utf-8")):
            if not r["boot_low_pp"]:
                continue
            tests = "joint" if r["family"] == "joint" else "norep" if r["subset"] == "without_nominal_repeats" else "one"
            boot[{"independent_seed": "new", "advancing_reset": "interim", "original": "original"}[r["models"]], r["metric"], r["probe"], tests, int(float(r["width_hz"]))] = [float(r[k]) for k in ("point_pp", "boot_low_pp", "boot_high_pp")]
        head, widths = ["Models", "Comparison", "One-factor tests (34)", "Without nominal repeats (27)", "Joint grid (25)"], [10, 26, 24, 24, 24]
        for number, width in ((3, 1000), (4, 2000)):
            body = [[m.capitalize(), name, *(iv(fn(t, width, m)) for t in ("one", "norep", "joint"))] for m in SEEDS for name, _, _, fn in order]
            self.add(number, f"The four comparisons of the main text at ±{width // 1000} kHz (percentage points)", head, widths, body, "Mean difference and 95% interval over ten models: Welch for the first comparison of each set, t for the others")
        body = [[f"±{w // 1000} kHz", m.capitalize(), name, *(iv(boot[m, metric, probe, t, w]) for t in ("one", "norep", "joint"))] for w in (1000, 2000) for m in SEEDS for name, metric, probe, _ in order]
        self.add(5, "Bootstrap intervals for the same comparisons (percentage points)", ["Tolerance", *head], [12, 10, 24, 22, 22, 22], body, "Mean difference and 95% bootstrap interval from 10,000 resamples of the models and of the episodes of the classical controllers")

    def single_models(self):
        body = [[m.capitalize(), str(seed), *(f"{self.s.models((m, p), t)[i]:.1f}" for p in ("dither", "rabi") for t in ("one", "joint"))] for m in SEEDS for i, seed in enumerate(SEEDS[m])]
        five = [(("new", "dither"), "PPO, dither"), (("new", "rabi"), "PPO, centered Rabi"), (("bayes", "dither"), "Tracker, dither"), (("bayes", "rabi"), "Tracker, centered Rabi"), (("pid", "dither"), "PID, dither")]
        self.add(6, "Average lock (%) at five tolerances, new models", ["Tests", "Tolerance", *(k for _, k in five)], [16, 12, 14, 18, 16, 20, 14],
                 [[{"one": "One-factor", "joint": "Joint grid"}[t], f"±{w / 1000:.3g} kHz", *(f"{self.s.mean(k, t, w):.1f}" for k, _ in five)] for t in ("one", "joint") for w in WIDTHS], "The tracker is the nominal Bayesian tracker")
        head = {m: s for m, s in ((m, self.s.at_nominal(m)) for m in SEEDS)}
        fixed = {k: self.s.nominal[k][0] for k in self.s.nominal if k[0] not in SEEDS}
        self.add(7, "Nominal condition: lock within ±1 kHz (%) and differences (percentage points)", ["Models", "PPO, dither", "PPO, Rabi", "PPO, dither − Rabi", "Dither, PPO − tracker", "Dither, PPO − PID", "Rabi, PPO − tracker"], [10, 18, 18, 18, 18, 18, 18],
                 [[m.capitalize(), *(iv(head[m][k]) for k in ("dither", "rabi", "gain", "dither-bayes", "dither-pid", "rabi-bayes"))] for m in SEEDS],
                 f"1,000 episodes. Mean and 95% interval over ten models: Welch for the differences between probes, t for the others. The nominal tracker held {fixed['bayes', 'dither']:.1f}% with dither and {fixed['bayes', 'rabi']:.1f}% with centered Rabi, the configured PID {fixed['pid', 'dither']:.1f}%, hill climbing {fixed['hill', 'rabi']:.1f}%, the oracle {fixed['oracle', 'none']:.1f}% and no control {fixed['none', 'none']:.1f}%")
        self.add(8, "Score of every PPO model: lock within ±1 kHz (%)", ["Models", "Seed", "Dither, one-factor", "Dither, joint grid", "Centered Rabi, one-factor", "Centered Rabi, joint grid"], [12, 10, 20, 20, 24, 24], body)

    def tests(self):
        s, note = self.s, "^a^ Repeats the nominal condition"
        one = lambda key, c: f"{s.mean(key, c):.1f}"
        self.add(9, "Every one-factor test with dither: lock within ±1 kHz (%)", ["Test", "PPO, new models", "Nominal tracker", "Matched tracker", "Configured PID", "Oracle"], [30, 24, 15, 15, 15, 12],
                 [[label(c), iv(s.ppo("dither", c)), one(("bayes", "dither"), c), one(("matched", "dither"), c), one(("pid", "dither"), c), one(("oracle", "none"), c)] for c in ONE], note + ". The t intervals are not limited to the range from 0 to 100%")
        self.add(10, "Every one-factor test with centered Rabi: lock within ±1 kHz (%)", ["Test", "PPO, new models", "Nominal tracker", "Matched tracker", "Hill climbing", "No control"], [30, 24, 15, 15, 15, 12],
                 [[label(c), iv(s.ppo("rabi", c)), one(("bayes", "rabi"), c), one(("matched", "rabi"), c), f"{self.hill[i]:.1f}", one(("none", "none"), c)] for i, c in enumerate(ONE)], note)
        self.add(11, "Every one-factor test for the original and interim PPO models: lock within ±1 kHz (%)", ["Test", "Original, dither", "Original, centered Rabi", "Interim, dither", "Interim, centered Rabi"], [28, 22, 22, 22, 22],
                 [[label(c), *(iv(s.ppo(p, c, models=m)) for m in ("original", "interim") for p in ("dither", "rabi"))] for c in ONE], note)

    def joint(self):
        s = self.s
        one = lambda key, c: f"{s.mean(key, c):.1f}"
        name = lambda k: f"{SIGMA[k // 5]:,} Hz, {READOUT[k % 5]}%"
        self.add(12, "Every joint-grid condition with dither: lock within ±1 kHz (%)", ["Drift step, readout error", "PPO, new models", "Nominal tracker", "Matched tracker", "Configured PID", "Oracle"], [30, 24, 15, 15, 15, 12],
                 [[name(k), iv(s.ppo("dither", c)), one(("bayes", "dither"), c), one(("matched", "dither"), c), one(("pid", "dither"), c), one(("oracle", "none"), c)] for k, c in enumerate(JOINT)])
        self.add(13, "Every joint-grid condition with centered Rabi: lock within ±1 kHz (%)", ["Drift step, readout error", "PPO, new models", "Nominal tracker", "Matched tracker", "Hill climbing", "No control"], [30, 24, 15, 15, 15, 12],
                 [[name(k), iv(s.ppo("rabi", c)), one(("bayes", "rabi"), c), one(("matched", "rabi"), c), f"{self.hill[34 + k]:.1f}", one(("none", "none"), c)] for k, c in enumerate(JOINT)])

    def aer(self):
        rows = [r for r in csv.DictReader(open(RUN2 / "supplement/tier2_A2_paired.csv", encoding="utf-8")) if r["arm"] != "noctrl"]
        names = {"PPO": "PPO, five original models", "hill": "Hill climbing", "pid": "Configured PID"}
        probes = {"rabi": "Centered Rabi", "dither": "Dither", "ramsey_iq": "Ramsey"}
        two = lambda x: minus(f"{float(x):.2f}")
        self.aer_rows = {(r["probe"], r["arm"]): [float(r[k]) for k in ("delta_pp", "ci_low_pp", "ci_high_pp")] for r in rows}
        self.add(14, "Lock with Qiskit Aer minus lock with our simulator (percentage points)", ["Probe", "Controller", "Difference", "Resampled over"], [20, 32, 28, 24],
                 [[probes[r["probe"]], names[r["arm"]], f"{two(r['delta_pp'])} [{two(r['ci_low_pp'])}, {two(r['ci_high_pp'])}]", "Models" if r["arm"] == "PPO" else "Episodes"] for r in rows],
                 "Nominal condition, 400 matched episodes. Brackets give 95% bootstrap intervals")

    def compare(self):
        """The same quantities as computed by the project's own code."""
        worst = lambda found: max(abs(a - b) for a, b in found)
        t2 = {r["config"]: r for r in csv.DictReader(open(ROOT / "PAPERFIX/tables/T2_Z1_P1P2_per_config.csv", encoding="utf-8"))}
        pairs = [(100 * float(t2["rl__" + k][f"{p}_seed_{e}"]), v) for k in CONFIGS for p, data in (("P1", self.nominal), ("P2", self.average)) for e, v in zip(("mean", "ci_low", "ci_high"), interval(data[k]))]
        result = {"variants (T2), means and intervals": (len(pairs), worst(pairs), 1e-6)}
        t1 = {r["contrast"]: r for r in csv.DictReader(open(ROOT / "PAPERFIX/tables/T1_Z1_contrasts.csv", encoding="utf-8"))}
        pairs = [(100 * float(t1[c]["mean_diff"]), r["diff"]) for c, r in self.contrast.items()]
        for c, r in self.contrast.items():
            if "u" in r:
                pairs += [(float(t1[c]["u"]), r["u"]), (float(t1[c]["effect_cliffs_delta"]), r["delta"]), (float(t1[c]["p_raw"]), r["p"]), (float(t1[c]["p_holm"]), r["holm"])]
        result["first plan (T1), differences and tests"] = (len(pairs), worst(pairs), 1e-6)
        # a 2.5% point from 10,000 resamples has a random error of about 0.0267 standard deviations
        pairs = [(100 * float(t1[c][k]) / r["spread"], r["mine"][e] / r["spread"]) for c, r in self.contrast.items() if "u" in r for k, e in (("ci_low", 0), ("ci_high", 1))]
        result["first plan (T1), bootstrap ends, in standard deviations"] = (len(pairs), worst(pairs), 4 * .0267)
        episodes = [(100 * float(t1[c][k]), v) for c, ends in (("C-3", (-5.9, -5.5)), ("C-4", (-4.3, -3.9))) for k, v in zip(("ci_low", "ci_high"), ends)]
        result["first plan (T1), rounded intervals over episodes"] = (4, worst(episodes), .05)
        hill = {r["condition"]: float(r["hill_pp"]) for r in csv.DictReader(open(RUN2 / "hill_cells.csv", encoding="utf-8")) if float(r["width_hz"]) == 1000}
        pairs = [(hill[c], self.hill[34 + k]) for k, c in enumerate(JOINT)]
        result["hill climbing, joint grid"] = (len(pairs), worst(pairs), 1e-6)
        seen = {}
        for r in csv.DictReader(open(RUN2 / "supplement/T8_independent_seed_per_model.csv", encoding="utf-8")):
            if float(r["width_hz"]) == 1000 and r["subset"] == "all_labels":
                seen[r["models"], r["family"], r["probe"], int(r["model_seed"])] = float(r["lock_pp"])
        pairs = [(seen[theirs, family, p, seed], self.s.models((m, p), t)[i]) for theirs, m in (("independent_seed", "new"), ("advancing_reset", "interim"), ("original", "original"))
                 for family, t in (("one_factor", "one"), ("joint", "joint")) for p in ("dither", "rabi") for i, seed in enumerate(SEEDS[m])]
        result["single models (T8)"] = (len(pairs), worst(pairs), 1e-6)
        pairs = [(self.nominal[f"{p}__plain"][i], self.s.nominal["original", p][i]) for p in ("dither", "rabi") for i in range(10)]
        result["nominal condition, original models"] = (len(pairs), worst(pairs), 1e-6)
        ok = True
        for name, (count, gap, limit) in result.items():
            ok &= gap <= limit
            print(f"  {'agree' if gap <= limit else 'DIFFER'}: {name}: {count} values, largest gap {gap:.1e}")
        return ok


    @staticmethod
    def check_paired(rows):
        """Recalculate the paired differences, their exact sign-flip tests and the Holm correction from the ten pairs."""
        from itertools import product
        p = {}
        for probe, row in rows.items():
            d = np.array([float(x.split(":")[1]) for x in row["differences"].split(";")])
            assert len(d) == 10 and abs(100 * d.mean() - float(row["delta_pp"])) < 1e-9
            flips = np.abs(np.array(list(product((1, -1), repeat=10))) @ d)
            p[probe] = np.mean(flips >= abs(d.sum()) - 1e-12)
            assert abs(p[probe] - float(row["p_raw"])) < 1e-12, (probe, p[probe])
        top = 0
        for k, probe in enumerate(sorted(p, key=p.get)):
            top = max(top, min(1, (3 - k) * p[probe]))
            assert abs(top - float(rows[probe]["p_holm"])) < 1e-12

    def statements(self):
        """What the text of the Supplement says, written from the scores."""
        c, avg, s = self.contrast, self.average, self.s
        record = (ROOT / "PAPERFIX/docs/CORRECTION_DR_2026-12-23.md").read_text(encoding="utf-8")
        assert "All 2,058 evaluations were repeated" in record and "| -15.35 [" in record and "| +10.28 [" in record
        assert all(avg[v].mean() < avg[p].mean() for v, p in (("rabi__gru8", "rabi__plain"), ("ramsey_iq__gru8", "ramsey_iq__plain"), ("dither__filter", "dither__plain"), ("dither__DR", "dither__plain"), ("dither__DRcurr", "dither__plain"), ("dither__full", "dither__plain")))
        assert len(RAMSEY) == 40 and c["C-2"]["high"] < 0 and c["C-2"]["p"] > .05
        paired = {r["probe"]: r for r in csv.DictReader(open(RUN2 / "supplement/tier2_D_paired.csv", encoding="utf-8")) if r["endpoint"] == "P2 OFAT"}
        self.check_paired(paired)
        interim = {p: [float(r[k]) for k in ("delta_pp", "ci_low_pp", "ci_high_pp", "p_holm")] for p, r in paired.items()}
        text = {p: f"by {n(v[0])} points [{n(v[1])}, {n(v[2])}]" for p, v in interim.items()}
        a1 = list(csv.DictReader(open(RUN2 / "supplement/tier2_A1_fidelity.csv", encoding="utf-8")))
        assert len(a1) == 55 and all(r["mean_within_margin"] == "True" and r["repeats"] == "200" for r in a1) and len({r["detuning_hz"] for r in a1}) == 11
        assert max(abs(float(r["delta"])) for r in a1) < .004 and all(-5 < v < 5 for r in self.aer_rows.values() for v in r)
        assert round(max(abs(r[0]) for r in self.aer_rows.values()), 2) == .13
        d = {k: abs(v["diff"]) for k, v in c.items()}
        return [f"comparison 7 of Table S2 from −15.4 to {n(c['C-7']['diff'])} points and comparison 8 from 10.3 to {n(c['C-8']['diff'])} points",
                f"memory lowered the average with centered Rabi by {n(d['C-6'])} points, and the tracker inputs and gradual randomization lowered the average with dither by {n(d['C-5'])} and {n(d['C-7'])} points",
                f"Gradual randomization scored {n(d['C-8'])} points higher", f"Plain PPO scored {n(d['C-2'])} points lower with Ramsey", f"(*p* = {c['C-2']['holm']:.2f})", f"the average with Ramsey was {n(self.ramsey34.mean())}%",
                f"the nominal Bayesian tracker reached {n(avg['bayes_nominal_ramsey_iq'][0])}% and the configured PID {n(avg['pid_ramsey_iq'][0])}%, against {n(avg['ramsey_iq__plain'].mean())}% for PPO",
                f"{text['dither'][3:]} with dither, {text['rabi']} with centered Rabi and {text['ramsey_iq']} with Ramsey", "Training with new episodes changed", "The amendments of November 2026", "95th percentile of the error",
                f"(*p* = {interim['rabi'][3]:.2f}; dither *p* = {interim['dither'][3]:.2f}, Ramsey *p* = {interim['ramsey_iq'][3]:.2f})", f"It averaged {n(s.mean(('hill', 'rabi')))}% in the one-factor tests and {n(s.mean(('hill', 'rabi'), 'joint'))}% on the joint grid",
                "by {} and {}".format(*(pts(s.versus("rabi", "hill", t)) for t in ("one", "joint"))), "differed by at most 0.004", "were at most 0.13 points", "±0.02 set in advance", "±5 points set in advance", "this gives 55 comparisons",
                "at 11 detunings between −25 and 25 kHz, with 200 repeats", "all 2,058 evaluations", "covers 40 tests", "on 15 October 2026", "on 23 December 2026", "We found this on 23 December 2026", "Qiskit Aer 0.14.2",
                "two Ramsey measurements [@degen2017] of 512 shots each", "waiting time $\\tau$ of 50 µs", "$2\\pi\\Delta\\tau$", "$T_2$ of 200 µs", "$T_2$", "up to ±10 kHz", "from 25 to 100 µs and six coherence times from 25 µs",
                "with 64 units", "in item 3", "\\exp(-\\tau/T_2)", "(64 to 4,096)", "(up to 5% and 8%)", "(250 to 1,500 Hz)", "(0 to 2 steps)", "(8, 10 or 12 bits)", "by 1 kHz per step", "by more than 0.02", "Tables S3 and S4", "Tables S10 and S13"]


if __name__ == "__main__":
    s = Supplement(Scores())
    text = "\n\n".join(f"<!-- {k} -->\n{v}" for k, v in s.table.items()) + "\n"
    (HERE / "supplement_tables.md").write_text(text, encoding="utf-8", newline="\n")
    ok = s.compare()
    ok &= check("7_supplement.md", s.statements())
    sys.exit(0 if ok else 1)
