"""Recheck the sections against the raw scores.

Run:  python -B check_text.py [section]      for example: python -B check_text.py 4_results.md
1. Every statement below is rebuilt with numbers computed from the raw scores and must stand in the text word for word.
2. Numbers in the text that no statement covers are listed, so that nothing goes unchecked.
3. The numbers are compared with the project's own tables, which were made by other code.
"""
import csv
import re
import sys

import numpy as np

from build import PAPER
from results_reference import CLASSICAL, HERE, JOINT, ONE, SEEDS, SETS, Scores, flank

TABLES = HERE.parent / "run2/tables/supplement/T8_independent_seed_comparisons.csv"
FLANK_TABLE = HERE.parent / "paper_figures/data/flank_lock.csv"
FLANK_CALIBRATED = HERE.parent / "paper_figures/data/flank_calibrated.csv"


def n(x, d=1):
    text = f"{x:.{d}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace("-", "−")


def iv(x, d=1, flip=False):
    x = -np.asarray(x)[[0, 2, 1]] if flip else x
    return f"{n(x[0], d)} [{n(x[1], d)}, {n(x[2], d)}]"


def pts(x, d=1, flip=False):
    return iv(x, d, flip).replace(" [", " points [")


def pct(x, d=1):
    return iv(x, d).replace(" [", "% [")


class Checker:
    def __init__(self, s, f):
        self.s, self.f = s, f

    def results(self):
        s, f = self.s, self.f
        g = {k: s.grid(k) for k in s.data}
        d, r, bd, br, pid = g["new", "dither"], g["new", "rabi"], g["bayes", "dither"], g["bayes", "rabi"], g["pid", "dither"]
        P = lambda probe, c, w=1000: s.ppo(probe, c, w)
        B = lambda c, w=1000: s.mean(("bayes", "dither"), c, w)
        R = lambda c, w=1000: s.mean(("bayes", "rabi"), c, w)
        I = lambda c, w=1000: s.mean(("pid", "dither"), c, w)
        vb, vp, vr = s.per_test("dither", "bayes"), s.per_test("dither", "pid"), s.per_test("rabi", "bayes")
        above = lambda v: [c for c in ONE if v[c][1] > 0]
        below = lambda v: [c for c in ONE if v[c][2] < 0]
        # counts and yes/no statements
        assert all(s.models(("new", "dither"), t).min() > s.models(("new", "rabi"), t).max() for t in ("one", "joint"))
        assert [c for c in ONE if s.gain(c)[0] <= 0] == ["omega_10000"]
        assert [c for c in ONE if s.bayes_gain(c) <= 0] == ["action_delay_1", "action_delay_2", "action_delay_3", "omega_2500"]
        assert above(vb) == ["action_delay_1", "action_delay_2", "action_delay_3", "omega_2500"] and len(below(vb)) == 28
        assert above(vp) == ["action_delay_2"] and len(below(vp)) == 29
        assert all(vb[f"action_delay_{k}"][1] > 0 for k in (1, 2, 3)) and all(vp[f"action_delay_{k}"][1] <= 0 for k in (1, 3))
        lower = [c for c in ONE if vr[c][0] < 0]
        assert lower == ["drift_kind_telegraph", "drift_sigma_1000", "drift_sigma_2000", "drift_sigma_4000", "shots_16384", "readout_0.1", "readout_0.2", "action_delay_1", "action_delay_3", "omega_2500"]
        assert all(g["new", "dither"][i, j] > r[i, j] and bd[i, j] > br[i, j] and d[i, j] < bd[i, j] and d[i, j] < pid[i, j] for i in range(5) for j in range(5))
        lead = np.argwhere(r > br).tolist()
        assert lead == [[i, j] for i in (0, 1) for j in (0, 1, 2)]
        assert sum(not c.startswith("drift_sigma_") or c in ("drift_sigma_250", "drift_sigma_500") for c in ONE if c not in ("readout_0.1", "readout_0.2")) == 29
        assert np.argwhere(d - r < 2).tolist() == [[4, j] for j in range(5)] and np.argmax(d - r) == 4
        assert s.mean(("oracle", "none"), "drift_sigma_4000") < 30 and max(s.mean((k, "dither"), "drift_sigma_4000") for k in ("bayes", "pid")) < 30
        assert np.argmin(d - bd) == 19 and (d - bd)[0, :4].min() > -.45
        for t in ("one", "joint"):
            assert all(s.gain(t, w)[1] > 0 for w in (500, 1000, 2000, 3333, 5000))
            assert all(s.mean(("interim", p), t) < s.mean(("original", p), t) for p in ("dither", "rabi"))
            for m in SEEDS:      # same direction in all three sets
                assert s.gain(t, models=m)[0] > 0 and s.versus("dither", "bayes", t, models=m)[0] < 0 and s.versus("dither", "pid", t, models=m)[0] < 0
                assert (s.versus("rabi", "bayes", t, models=m)[0] > 0) == (t == "one")
            for x, sign in ((s.gain(t), 1), (s.versus("dither", "bayes", t), -1), (s.versus("dither", "pid", t), -1), (s.versus("rabi", "bayes", t), 1 if t == "one" else -1)):
                assert (x * sign).min() > 0
        im = [s.gain("joint", models="interim"), s.versus("dither", "bayes", "joint", models="interim"), s.versus("dither", "pid", "joint", models="interim"), s.versus("rabi", "bayes", "joint", models="interim")]
        assert all(x[1] * x[2] > 0 for x in im)
        im = [s.gain(models="interim"), s.versus("dither", "bayes", models="interim"), s.versus("dither", "pid", models="interim"), s.versus("rabi", "bayes", models="interim")]
        assert [x[1] * x[2] < 0 for x in im] == [False, True, True, True]
        assert f["S0", "dither-flank"][1] > -1 and f["S1", "dither-flank"][2] < 1 and f["S2", "rabi"] > f["S2", "flank"]
        all30 = np.concatenate([s.models((m, "dither")) for m in SEEDS])
        low = np.sort(s.models(("interim", "dither")))
        assert (all30 < 70).sum() == 1
        noisy = np.sort(s.models(("new", "dither"), "readout_0.2"))
        assert noisy[2] > 86
        assert max(abs(P("dither", c)[0] - P("dither", "readout_0.02")[0]) for c in ("readout_0", "readout_0.05", "readout_0.1")) < 1
        delays = [-s.bayes_gain(f"action_delay_{k}") for k in (1, 2, 3)]
        match = [abs(s.mean(("matched", p), t) - s.mean(("bayes", p), t)) for p in ("dither", "rabi") for t in ("one", "joint")]
        oracle = [s.mean(("oracle", "none"), t) - max(s.mean(("pid", "dither"), t), s.mean(("bayes", "dither"), t)) for t in ("one", "joint")]
        assert n(max(oracle)) == "1.1"
        swing = [s.gain(t)[0] for t in ("one", "joint")] + [s.bayes_gain(t) for t in ("one", "joint")]
        size = [abs(s.versus(p, o, t)[0]) for p, o in (("dither", "bayes"), ("dither", "pid"), ("rabi", "bayes")) for t in ("one", "joint")]
        wide = np.sort(s.models(("new", "dither"), "omega_10000"))
        say = [
            f"PPO with dither held the lock for {n(P('dither', 'one')[0])}% of the steps in the one-factor tests, against {n(P('rabi', 'one')[0])}% with centered Rabi",
            f"The difference is {pts(s.gain())}. On the joint grid the values were {n(P('dither', 'joint')[0])}% and {n(P('rabi', 'joint')[0])}%, a difference of {pts(s.gain('joint'))}",
            f"The gap to the nominal Bayesian tracker was {pts(s.versus('dither', 'bayes'), flip=True)} in the one-factor tests and {pts(s.versus('dither', 'bayes', 'joint'), flip=True)} on the joint grid",
            f"For the configured PID it was {pts(s.versus('dither', 'pid'), flip=True)} and {pts(s.versus('dither', 'pid', 'joint'), flip=True)}",
            f"ahead of the nominal Bayesian tracker by {pts(s.versus('rabi', 'bayes'))} in the one-factor tests and behind it by {pts(s.versus('rabi', 'bayes', 'joint'), flip=True)}",
            f"Over the other 27 tests it was {pts(s.versus('rabi', 'bayes', 'norep'))}, and",
            f"{pts(s.gain('norep'))} for the PPO gain from dither, {iv(s.versus('dither', 'bayes', 'norep'))} for PPO minus the tracker with dither and {iv(s.versus('dither', 'pid', 'norep'))} for PPO minus the PID",
            f"by {n(min(swing))} to {n(max(swing))} points, while on the same probe PPO and the classical controllers differed by {n(min(size))} to {n(max(size))} points",
            f"difference between the two gains was {pts(s.gain_difference())} in the one-factor tests and {pts(s.gain_difference('joint'))} on the joint grid",
            "came within 1.1 points of the oracle on each set of tests",
            f"changed its averages by {n(min(match))} to {n(max(match))} points",
            f"the PPO gain from dither was {n(s.gain(models='original')[0])} points with the original models and {n(s.gain()[0])} with the new ones",
            f"fell from {n(s.versus('rabi', 'bayes', models='original')[0])} to {n(s.versus('rabi', 'bayes')[0])} points",
            f"PPO minus the tracker was {pts(s.versus('dither', 'bayes', models='interim'))}, and PPO minus the PID was {pts(s.versus('dither', 'pid', models='interim'))}. With centered Rabi, PPO minus the tracker was {pts(s.versus('rabi', 'bayes', models='interim'))}",
            f"The gain from dither was {pts(s.gain(models='interim'))}",
            f"the standard deviation of the one-factor averages falls from {n(low.std(ddof=1))} to {n(low[1:].std(ddof=1))} points",
            f"It reached {n(low[0])}% in the one-factor tests, while the other nine dither models of that set reached {n(low[1])}% to {n(low[-1])}%",
            "Among the 30 dither models in Table 3 it was the only one below 70%",
            f"it was {pts(s.versus('rabi', 'bayes', 'norep', models='original'))} with the original models, {iv(s.versus('rabi', 'bayes', 'norep', models='interim'))} with the interim models and {iv(s.versus('rabi', 'bayes', 'norep'))} with the new ones",
            *self.nominal_condition(),
            "Counted over the 34 tests with dither", "in 33 of the 34 one-factor tests",
            f"a Rabi rate of 10 kHz, twice the rate used in training, where the difference was {pts(s.gain('omega_10000'))}. The ten dither models ranged from {n(wide[0])}% to {n(wide[-1])}% in that test",
            f"did better with dither in 30 tests. Its exceptions were the three tests with an action delay, where centered Rabi was ahead by {n(min(delays))} to {n(max(delays))} points, and a Rabi rate of 2.5 kHz. At that rate the tracker held {n(B('omega_2500'))}% with dither and {n(R('omega_2500'))}% with centered Rabi",
            f"the matched tracker held {n(s.mean(('matched', 'dither'), 'omega_2500'))}% with dither",
            f"PPO held {pct(P('dither', 'action_delay_1'))}, the PID {n(I('action_delay_1'))}% and the nominal Bayesian tracker {n(B('action_delay_1'))}%",
            f"With two steps the values were {pct(P('dither', 'action_delay_2'))}, {n(I('action_delay_2'))}% and {n(B('action_delay_2'))}%, and with three steps {pct(P('dither', 'action_delay_3'))}, {n(I('action_delay_3'))}% and {n(B('action_delay_3'))}%",
            f"With centered Rabi and one step of delay, PPO held {n(P('rabi', 'action_delay_1')[0])}%",
            f"At a drift step of 4 kHz, which is more than the 3 kHz that the drive can move in one step, PPO with dither held {n(P('dither', 'drift_sigma_4000')[0])}%, the PID {n(I('drift_sigma_4000'))}% and the tracker {n(B('drift_sigma_4000'))}%",
            f"A readout error of up to 10% changed the lock of PPO with dither by less than one point. At 20% it fell to {pct(P('dither', 'readout_0.2'))}, because two of the ten models dropped to {n(noisy[0])}% and {n(noisy[1])}% while the others stayed above 86%",
            f"PPO with dither held {n(P('dither', 'shots_64')[0])}% with 64 shots, {n(P('dither', 'shots_1024')[0])}% with the nominal 1,024 and {n(P('dither', 'shots_16384')[0])}% with 16,384",
            "the three delays and the Rabi rate of 2.5 kHz. It was below the tracker in 28 tests and included its score in two. Against the PID it was above in one test, below in 29 and undecided in four",
            "The mean of PPO with centered Rabi was above the tracker in 24 tests",
            "drift steps of 1 kHz and more, telegraph drift, readout errors of 10% and more, 16,384 shots, delays of one and three steps, and a Rabi rate of 2.5 kHz",
            f"in all 25 conditions, by {n((d - r).min())} to {n((d - r).max())} points",
            f"at a drift step of 4 kHz, where PPO held at most {n(d[4].max())}%. The largest came with the slowest drift and 20% readout error. There PPO held {n(d[0, 4])}% with dither and {n(r[0, 4])}% with centered Rabi",
            f"gained in every condition, by {n((bd - br).min())} to {n((bd - br).max())} points",
            f"in six of the 25 conditions, by {n((r - br)[:2, :3].min())} to {n((r - br).max())} points",
            "a drift step of 500 Hz or less with a readout error of 5% or less. In the other 19 conditions it was behind, by up to " + n(-(r - br).min()) + " points",
            "In 29 of the 34 one-factor tests", "while only six of the 25 joint conditions do",
            f"behind both classical controllers in all 25 conditions, by {n(-(d - bd).max())} to {n(-(d - bd).min())} points for the tracker (Fig. 5c) and by {n(-(d - pid).max())} to {n(-(d - pid).min())} points for the PID",
            f"at most {n(-(d - bd)[0, :4].min())} points with the slowest drift and up to 10% readout error, and it was widest at a drift step of 2 kHz and 20% readout error",
            f"the gain was {n(s.gain('one', 500)[0])} points at ±0.5 kHz and {n(s.gain()[0])} at ±1 kHz. It then narrowed to {n(s.gain('one', 2000)[0])} points at ±2 kHz and {n(s.gain('one', 5000)[0])} at ±5 kHz",
            f"level at ±2 kHz in the one-factor tests, with a difference of {pts(s.versus('dither', 'bayes', 'one', 2000))}",
            f"from {n(-s.versus('dither', 'bayes', 'joint')[0])} points at ±1 kHz to {n(-s.versus('dither', 'bayes', 'joint', 2000)[0])} at ±2 kHz and {n(-s.versus('dither', 'bayes', 'joint', 5000)[0])} at ±5 kHz",
            f"more errors above 5 kHz than the tracker there: {n(100 - P('dither', 'joint', 5000)[0])}% of the steps against {n(100 - B('joint', 5000))}%",
            f"It was {n(s.versus('rabi', 'bayes')[0])} points at ±1 kHz, {pts(s.versus('rabi', 'bayes', 'one', 2000))} at ±2 kHz and {n(s.versus('rabi', 'bayes', 'one', 5000)[0])} points at ±5 kHz",
            f"more errors above 5 kHz: {n(100 - P('rabi', 'one', 5000)[0])}% of the steps against {n(100 - R('one', 5000))}%",
            "The results at ±2 kHz were planned",
            f"held {n(f['mean', 'dither'])}% with dither, {n(f['mean', 'flank'])}% with the fixed flank and {n(f['mean', 'rabi'])}% with centered Rabi (Fig. 7a). Dither led the flank by {pts(f['mean', 'dither-flank'])}",
            f"dither minus flank was {pts(f['S0', 'dither-flank'], 2)}, and with a drift step of 1 kHz it was {pts(f['S1', 'dither-flank'], 2)}. Both intervals lie within ±1 point",
            f"With 20% readout error the tracker held {n(f['S2', 'dither'])}% with dither but only {n(f['S2', 'flank'])}% with the flank, a difference of {pts(f['S2', 'dither-flank'])}. In that setting the flank was also worse than centered Rabi, which held {n(f['S2', 'rabi'])}%",
            f"assumed 2% readout error in that setting. When we gave it the true 20%, it held {n(f['S2 calibrated', 'flank'])}% with the flank and {n(f['S2 calibrated', 'dither'])}% with dither, and the difference shrank to {pts(f['S2 calibrated', 'dither-flank'], 2)}",
            "within ±1 kHz, and differences are in percentage points", "brackets give 95% intervals",
        ]
        boot = {}
        for row in csv.DictReader(open(TABLES, encoding="utf-8")):
            if (row["models"], row["family"], row["subset"], row["probe"], row["width_hz"]) == ("advancing_reset", "one_factor", "all_labels", "dither", "1000"):
                boot[row["metric"]] = f"[{n(float(row['boot_low_pp']))}, {n(float(row['boot_high_pp']))}]"
        say.append(f"The bootstrap intervals for the two dither comparisons were narrower, {boot['ppo_minus_bayes']} and {boot['ppo_minus_pid']}, so")
        rows = []
        for m, label in (("new", "new"), ("interim", "interim"), ("original", "original")):
            for probe, name in (("dither", "Dither"), ("rabi", "Centered Rabi")):
                rows.append([f"PPO, {label} models" if probe == "dither" else "", name, *(iv(s.ppo(probe, t, models=m)) for t in SETS)])
        for key, label, name in ((("bayes", "dither"), "Nominal Bayesian tracker", "Dither"), (("bayes", "rabi"), "", "Centered Rabi"), (("matched", "dither"), "Matched Bayesian tracker", "Dither"),
                                 (("matched", "rabi"), "", "Centered Rabi"), (("pid", "dither"), "Configured PID", "Dither"), (("oracle", "none"), "Oracle", "None"), (("none", "none"), "No control", "None")):
            rows.append([label, name, *(n(s.mean(key, t)) for t in SETS)])
        return say + self.hill(), rows

    def nominal_condition(self):
        a, one = self.s.at_nominal(), {"gain": self.s.gain(), "dither-bayes": self.s.versus("dither", "bayes"), "dither-pid": self.s.versus("dither", "pid"), "rabi-bayes": self.s.versus("rabi", "bayes")}
        assert all(a[k][0] * one[k][0] > 0 and a[k][1] * a[k][2] > 0 for k in one)
        return ["scored on 1,000 episodes", f"There PPO held {pct(a['dither'])} with dither and {pct(a['rabi'])} with centered Rabi", f"PPO led the tracker by {pts(a['rabi-bayes'])} in this condition"]

    def hill(self):
        return [f"It averaged {n(self.s.mean(('hill', 'rabi')))}% in the one-factor tests and {n(self.s.mean(('hill', 'rabi'), 'joint'))}% on the joint grid", "(Tables S9 to S13)", "Tables S3 to S5"]

    def discussion(self):
        s, f = self.s, self.f
        P = lambda probe, c: s.ppo(probe, c)[0]
        T = lambda key, c: s.mean(key, c)
        bd, pid, orc = ("bayes", "dither"), ("pid", "dither"), ("oracle", "none")
        size = [abs(s.versus(p, o, t)[0]) for p, o in (("dither", "bayes"), ("dither", "pid"), ("rabi", "bayes")) for t in ("one", "joint")]
        assert min([s.gain(t)[0] for t in ("one", "joint")] + [s.bayes_gain(t) for t in ("one", "joint")]) > max(size)
        assert all(abs(x) <= 1 for k in ("S0", "S1") for x in f[k, "dither-flank"][1:])
        assert all(s.versus("dither", "bayes", c)[1] > 0 for c in ("action_delay_1", "action_delay_2", "action_delay_3", "omega_2500"))
        assert all(P("dither", c) > T(orc, c) for c in ("action_delay_1", "action_delay_2", "action_delay_3"))
        assert all(s.versus("dither", "pid", t)[2] < 0 for t in ("one", "joint"))
        assert (s.versus("rabi", "bayes")[0] > 0) != (s.versus("rabi", "bayes", "joint")[0] > 0)
        oracle = max(T(orc, t) - max(T(pid, t), T(bd, t)) for t in ("one", "joint"))
        all30 = np.sort(np.concatenate([s.models((m, "dither")) for m in SEEDS]))
        im = [s.versus("dither", o, models="interim") for o in ("bayes", "pid")]
        assert len(all30) == 30 and all(x[1] < 0 < x[2] for x in im) and s.gain(models="interim")[1] > 0
        from scipy.stats import t as student
        nine = np.sort(s.models(("interim", "dither")))[1:]
        for o in (bd, pid):       # without the weak model both intervals exclude zero
            x = nine - T(o, "one")
            assert x.mean() + student.ppf(.975, 8) * x.std(ddof=1) / 3 < 0
        near = [s.versus("rabi", "hill", k)[0] for k in ("one", "joint")]
        assert all(0 < v for v in near)
        return [f"came within {n(max(near))} points of PPO on both sets of tests", 
            "was the 2% that the Bayesian tracker assumed",
            f"When it was 20%, the lock fell to {n(f['S2', 'flank'])}% with the flank but stayed at {n(f['S2', 'dither'])}% with dither",
            f"came within {n(oracle)} points of the oracle",
            "at a Rabi rate of 2.5 kHz, where the tracker assumes twice the true rate",
            f"At a Rabi rate of 10 kHz its assumption was also wrong, yet the tracker held {n(T(bd, 'omega_10000'))}% and PPO {n(P('dither', 'omega_10000'))}%",
            f"With a delay of one step, PPO held {n(P('dither', 'action_delay_1'))}%, and the oracle, which also ignores the delay, held only {n(T(orc, 'action_delay_1'))}%",
            f"Of the 30 dither models, one reached only {n(all30[0])}% in the one-factor tests, while the other 29 reached {n(all30[1])}% to {n(all30[-1])}%",
            "the 100 µs pulse",                                                # 1/(2 x 5 kHz)
            "average relaxation times of about 0.17 ms [@berritta2026a]",       # source, see SOURCES.md
            "they ranged from 5 to 140 kHz [@schlor2019], while our telegraph drift jumps by 3 kHz",
        ]

    def conclusion(self):
        s = self.s
        size = [abs(s.versus("dither", o, t)[0]) for o in ("bayes", "pid") for t in ("one", "joint")]
        for t in ("one", "joint"):
            for a, b in ((s.gain(t), s.gain(t, models="original")), *((s.versus(p, o, t), s.versus(p, o, t, models="original")) for p, o in (("dither", "bayes"), ("dither", "pid"), ("rabi", "bayes")))):
                assert a[0] * b[0] > 0
        return [f"within ±1 kHz by {n(s.gain()[0])} points in the one-factor tests and by {n(s.gain('joint')[0])} points on the joint grid",
                f"by {n(min(size))} to {n(max(size))} points"]

    def front(self):
        s = self.s
        size = [abs(s.versus(p, o, t)[0]) for p, o in (("dither", "bayes"), ("dither", "pid"), ("rabi", "bayes")) for t in ("one", "joint")]
        text = (HERE / "0_front.md").read_text(encoding="utf-8")
        abstract = text.split("Abstract\n:::")[1].split("**Keywords**")[0]
        words, keys = len(abstract.split()), text.split("**Keywords**")[1].count("·") + 1
        print(f"  abstract {words} words, {keys} keywords")
        assert 150 <= words <= 250 and 4 <= keys <= 6
        g, j = s.gain(), s.gain("joint")
        flank = [self.f[k, "dither-flank"][0] for k in ("S0", "S1", "S2 calibrated")]
        assert max(abs(v) for v in flank) < .2
        return [f"by {n(g[0])} percentage points (95% interval {n(g[1])} to {n(g[2])}) in 34 tests", f"by {n(j[0])} points ({n(j[1])} to {n(j[2])}) on a grid of 25 combinations", f"differed by {n(min(size))} to {n(max(size))} points"]

    def introduction(self):
        s = self.s
        size = [abs(s.versus(p, o, t)[0]) for p, o in (("dither", "bayes"), ("dither", "pid"), ("rabi", "bayes")) for t in ("one", "joint")]
        assert all(s.versus("dither", o, t)[2] < 0 for o in ("bayes", "pid") for t in ("one", "joint"))
        assert len(ONE) == 34 and len(JOINT) == 25 and max(size) < s.gain("joint")[0]
        assert s.versus("rabi", "bayes", "one")[1] > 0 > s.versus("rabi", "bayes", "joint")[2]
        return [f"raised the average lock of PPO by {n(s.gain()[0])} percentage points on the first set of tests and by {n(s.gain('joint')[0])} on the second",
                f"on the same probe was smaller, {n(min(size))} to {n(max(size))} points",
                "The comparison covers 34 tests that change one factor at a time and a grid of 25 combinations of drift and readout error",
                "raised the coherence time by 26%", "completed in December 2026", "1/f noise"]

    def related(self):
        return ["to more than 2 µs"]        # source, see SOURCES.md

    def tables_agree(self):
        """The same numbers from the project's own analysis code."""
        s, f, worst = self.s, self.f, 0.0
        names = {"independent_seed": "new", "advancing_reset": "interim", "original": "original"}
        count = 0
        for row in csv.DictReader(open(TABLES, encoding="utf-8")):
            keys = {k: v for k, v in row.items()}
            models = names[keys["models"]]
            tests = {"joint": "joint", "one_factor": "norep" if keys["subset"] == "without_nominal_repeats" else "one"}[keys["family"]]
            width = int(float(keys["width_hz"]))
            fn = {("dither_minus_rabi", "ppo_gain"): lambda: s.gain(tests, width, models), ("dither", "ppo_minus_bayes"): lambda: s.versus("dither", "bayes", tests, width, models),
                  ("dither", "ppo_minus_pid"): lambda: s.versus("dither", "pid", tests, width, models), ("rabi", "ppo_minus_bayes"): lambda: s.versus("rabi", "bayes", tests, width, models),
                  ("dither_minus_rabi", "bayes_gain_minus_ppo_gain"): lambda: s.gain_difference(tests, width, models)}[keys["probe"], keys["metric"]]
            theirs = np.array([float(keys[c]) for c in ("point_pp", "ci_low_pp", "ci_high_pp")])
            worst = max(worst, np.abs(fn() - theirs).max())
            count += 3
        print(f"  {count} values in the project's comparison table agree within {worst:.1e} points")
        worst = 0.0
        for row in csv.DictReader(open(FLANK_TABLE, encoding="utf-8")):
            key = ("mean" if row["setting"] == "equal_weight" else row["setting"], row["arm_or_contrast"].replace("_minus_", "-"))
            if float(row["width_hz"]) == 1000 and key in f:
                mine = np.atleast_1d(f[key])
                worst = max(worst, np.abs(mine - [float(row[c]) for c in ("point", "ci_low", "ci_high")][:len(mine)]).max())
        print(f"  flank table agrees within {worst:.3f} points (intervals come from different random draws)")


def number_tokens(text):
    return re.findall(r"[−±]?\d[\d,]*\.?\d*%?", text)


def check(name, say, rows=()):
    text = (HERE / name).read_text(encoding="utf-8")
    text = re.sub(r'(?s)::: \{custom-style="Author (?:Name|Details)"\}.*?:::', "", text)      # name, address and ORCID hold no results
    body = "\n".join(line for line in text.splitlines() if not line.startswith(("|", "{{", ":::", "#")))
    missing = [x for x in say if x not in body]
    for x in missing:
        print("  NOT IN TEXT:", x)
    left = re.sub(r"(?m)^\d\. ", "", re.sub(r"@[a-z]+\d{4}[a-z]?", " ", body))
    for x in sorted(say, key=len, reverse=True):
        left = left.replace(re.sub(r"@[a-z]+\d{4}[a-z]?", " ", x), " ")
    for x in sorted(say, key=len, reverse=True):
        left = left.replace(x, " ")
    left = re.sub(r"(Fig\.|Figs\.|Table|Section|Sections|Eq\.|Eqs\.) ?S?[\d.]+[a-g]?( and S?[\d.]+[a-g]?)?|±1 kHz", " ", left)
    loose = [(m, left[max(0, left.find(m) - 60):left.find(m) + 40].replace("\n", " ")) for m in number_tokens(left)]
    print(f"{name}: {len(say) - len(missing)} of {len(say)} statements match; {len(number_tokens(body))} numbers in the text, {len(loose)} not covered")
    for m, where in loose:
        print("  not covered:", m, "|", where)
    if rows:
        lines = [[re.sub(r"\s+", " ", c).strip() for c in line.strip().strip("|").split("|")] for line in text.splitlines() if line.startswith("|") and not line.startswith("|:")]
        wrong = [r for r in rows if r not in lines]
        print(f"  table rows: {len(rows) - len(wrong)} of {len(rows)} match")
        for r in wrong:
            print("  WRONG ROW, should be:", r)
        missing += wrong
    return not missing and not loose


def structure():
    """Every figure, table and section named in the text exists, and every figure and table is named in the text, in order."""
    main = "\n".join((HERE / f).read_text(encoding="utf-8") for f in PAPER)
    extra = (HERE / "7_supplement.md").read_text(encoding="utf-8")
    prose = "\n".join(line for line in main.splitlines() if not line.startswith(("{{", "**Table")))
    ok = True

    def expect(what, found, wanted):
        nonlocal ok
        good = found == wanted
        ok &= good
        print(f"  {what}: {'fine' if good else f'PROBLEM, found {found}, expected {wanted}'}")

    first = lambda pattern, text: list(dict.fromkeys(int(x) for m in re.finditer(pattern, text) for x in ([m[1]] if not m[2] else range(int(m[1]), int(m[2]) + 1))))
    figures = first(r"Figs?\. (\d)[a-g]?(?: (?:to|and) (\d))?", prose)
    expect("figures named in order", figures, list(range(1, 8)))
    expect("figures placed", [int(x) for x in re.findall(r"\{\{figure (\d)\}\}", main)], list(range(1, 8)))
    expect("main tables named", sorted(first(r"Tables? (\d)()", prose)), [1, 2, 3])
    both = prose + "\n" + "\n".join(line for line in extra.splitlines() if not line.startswith("{{"))
    named = {x for m in re.finditer(r"Tables? S(\d+)(?: (to|and) S(\d+))?", both) for x in (range(int(m[1]), int(m[3]) + 1) if m[2] == "to" else [int(m[1])] + ([int(m[3])] if m[3] else []))}
    expect("supplement tables named", sorted(named), list(range(1, 15)))
    expect("supplement tables placed", [int(x) for x in re.findall(r"\{\{table S(\d+)\}\}", extra)], list(range(1, 15)))
    heads = {m[1] for m in re.finditer(r"(?m)^#+ (S?\d+(?:\.\d+)?) ", main + "\n" + extra)}
    missing = sorted({m[1] for m in re.finditer(r"Sections? (S?\d+(?:\.\d+)?)", main + "\n" + extra)} - heads)
    expect("sections named that do not exist", missing, [])
    equations = {int(x) for x in re.findall(r"\{#(\d)\}", main)}
    expect("equations named that do not exist", sorted({int(x) for x in re.findall(r"Eqs?\. (\d)", main)} - equations), [])
    return ok


if __name__ == "__main__":
    c = Checker(Scores(), flank())
    ok = True
    for name, statements in {"0_front.md": c.front, "1_introduction.md": c.introduction, "2_related_work.md": c.related, "4_results.md": c.results, "5_discussion.md": c.discussion, "6_conclusion.md": c.conclusion}.items():
        found = statements()
        ok &= check(name, *(found if isinstance(found, tuple) else (found,)))
    c.tables_agree()
    ok &= structure()
    sys.exit(0 if ok else 1)
