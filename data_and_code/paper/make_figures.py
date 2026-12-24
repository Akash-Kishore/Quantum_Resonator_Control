"""Draw the figures of the paper from results/figure_data (run figure_data.py first).

Run:  python -B paper/make_figures.py     writes results/figures/*.pdf (vector) and *.png (600 dpi)
"""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.text import Text
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE.parent / "results/figure_data", HERE.parent / "results/figures"
WIDTH = 6.85                       # 174 mm, a two-column figure
INK, SOFT, GRID, BASE = "#191919", "#5c5c5c", "#e7e7e7", "#c2c2c2"
CONTROLLER = {"ppo": "#1b64be", "bayes": "#d9591c", "pid": "#009a85"}
PROBE = {"rabi": "#d0487f", "dither": "#5b3fd0", "flank": "#a07a00"}
SHAPE = {"ppo": "o", "bayes": "s", "pid": "^"}
NAME = {"ppo": "PPO", "bayes": "Bayesian tracker", "pid": "PID", "rabi": "Centered Rabi",
        "dither": "Two-point dither", "flank": "Fixed flank"}
GAP = LinearSegmentedColormap.from_list("gap", ["#a83f0c", "#e58a5b", "#efefef", "#6d9fe0", "#154c94"])
PANELS = (("one_factor", "One-factor tests (34)"), ("joint", "Joint grid (25)"))
SERIES = (("ppo", "new", "dither"), ("bayes", "fixed", "dither"), ("pid", "fixed", "dither"),
          ("ppo", "new", "rabi"), ("bayes", "fixed", "rabi"))
CAPTIONS = {}
PROBLEMS = []


def style():
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "axes.edgecolor": BASE,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .6,
        "xtick.color": SOFT, "ytick.color": SOFT, "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 5, "ytick.major.pad": 5,
        "axes.labelcolor": INK, "text.color": INK, "legend.frameon": False, "axes.titlepad": 6,
        "axes.titlelocation": "left", "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": .05, "figure.constrained_layout.h_pad": .05,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.bf": "Arial:bold", "mathtext.it": "Arial:italic", "mathtext.default": "regular"})


def read(name):
    return pd.read_csv(DATA / f"{name}.csv")


def one(frame, **where):
    for column, value in where.items():
        frame = frame[frame[column] == value]
    assert len(frame) == 1, (where, len(frame))
    return frame.iloc[0]


def on_white(**extra):
    return dict(fontsize=8, bbox=dict(facecolor="white", edgecolor="none", pad=1.2), **extra)


def letter(ax, mark, title=""):
    ax.set_title(f"$\\bf{{{mark}}}$   {title}")


def visible_text(fig):
    groups = [fig, *fig.subfigs]
    found = [t for g in groups for t in g.texts]
    for ax in fig.axes:
        found += [ax.title, ax._left_title, ax._right_title, *ax.texts]
        if ax.axison:
            for axis in (ax.xaxis, ax.yaxis):
                found.append(axis.label)
                for tick in axis._update_ticks():
                    found += [tick.label1, tick.label2]
        if ax.get_legend():
            found += ax.get_legend().get_texts()
    for legend in (one for g in groups for one in g.legends):
        found += legend.get_texts()
    return [t for t in found if isinstance(t, Text) and t.get_visible() and t.get_text().strip()]


def layout_check(fig, stem):
    fig.canvas.draw()
    draw = fig.canvas.get_renderer()
    wide, high = fig.canvas.get_width_height()
    boxes = [(t, t.get_window_extent(draw)) for t in visible_text(fig)]
    for t, b in boxes:
        if min(b.x0, b.y0) < -.6 or b.x1 > wide + .6 or b.y1 > high + .6:
            PROBLEMS.append(f"{stem}: text outside the page: {t.get_text()!r}")
        if t.get_fontsize() < 8:
            PROBLEMS.append(f"{stem}: small text: {t.get_text()!r}")
    for (t, a), (u, b) in combinations(boxes, 2):
        overlap = min(a.x1, b.x1) - max(a.x0, b.x0) > .6 and min(a.y1, b.y1) - max(a.y0, b.y0) > .6
        if overlap:
            PROBLEMS.append(f"{stem}: {t.get_text()!r} overlaps {u.get_text()!r}")


def save(fig, stem, caption, *points):
    layout_check(fig, stem)
    stamp = datetime(2026, 12, 23, tzinfo=timezone.utc)
    fig.savefig(OUT / f"{stem}.pdf", metadata={"Creator": "paper_figures", "CreationDate": stamp, "ModDate": stamp})
    fig.savefig(OUT / f"{stem}.png", dpi=600, metadata={"Software": "paper_figures"})
    plt.close(fig)
    assert not caption.endswith(".")
    CAPTIONS[stem] = (caption, points)


def series_look(controller, probe):
    dither = probe == "dither"
    return dict(color=CONTROLLER[controller], marker=SHAPE[controller], markersize=4.4, linewidth=1.5 if dither else 1.1,
                linestyle="-" if dither else (0, (3.2, 1.8)), markerfacecolor=CONTROLLER[controller] if dither else "white",
                markeredgecolor=CONTROLLER[controller], markeredgewidth=1)


def series_name(controller, probe):
    return f"{NAME[controller]}, {'dither' if probe == 'dither' else 'Rabi'}"


def series_keys():
    return [Line2D([], [], label=series_name(c, p), **series_look(c, p)) for c, _, p in SERIES]


def signed(value, digits=1):
    return f"{value:+.{digits}f}".replace("-", "−")


def span(row, digits=1):
    return f"{signed(row.point_pp, digits)} [{signed(row.ci_low_pp, digits)}, {signed(row.ci_high_pp, digits)}]"


# ---------------------------------------------------------------- figures
def draw_loop(ax):
    """One control step: action, drive, drift, probe, counts."""
    ax.set(xlim=(-1, 101), ylim=(0, 44))
    ax.axis("off")

    def box(x, y, w, h, head, *lines):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", facecolor="#f6f6f6", edgecolor=SOFT, linewidth=.8))
        rows = (head, *lines)
        for i, text in enumerate(rows):
            ax.text(x + w / 2, y + h / 2 + (len(rows) - 1) * 2.4 - i * 4.8, text, ha="center", va="center", weight="bold" if i == 0 else "normal")

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, linewidth=1.1, color=INK, shrinkA=0, shrinkB=0))

    box(0, 12, 30, 20, "Controller", "PPO, Bayesian", "tracker or PID")
    box(42, 28, 25, 14, "Drive", "offset $\\mathit{u}_t$")
    box(75, 28, 25, 14, "Qubit", "offset $\\mathit{x}_t$, drifts")
    box(48, 1, 46, 14, "Probe, 1,024 shots", "error $\\mathit{e}_t$ = $\\mathit{x}_t$ \u2212 $\\mathit{u}_t$")
    arrow((30, 28.5), (42, 34))
    arrow((54.5, 28), (62, 15))
    arrow((87.5, 28), (80, 15))
    arrow((48, 9), (30, 15.5))
    ax.text(33.5, 36.5, "action $\\mathit{a}_t$", ha="center", va="center", color=SOFT)
    ax.text(39, 7, "counts", ha="center", va="center", color=SOFT)


def draw_probe_points(ax, x, response):
    """Where each probe sits on the resonance when the tracking error is zero."""
    at = lambda v: float(np.interp(v, x, response))
    ax.plot(x, response, color=SOFT, linewidth=1.2, zorder=2)
    ax.scatter([0], [at(0)], marker="D", s=30, color=PROBE["rabi"], zorder=4, edgecolor="white", linewidth=.8)
    ax.scatter([-2.5, 2.5], [at(-2.5), at(2.5)], marker="o", s=34, color=PROBE["dither"], zorder=4, edgecolor="white", linewidth=.8)
    ax.scatter([2.5], [at(2.5)], marker="o", s=105, facecolor="none", edgecolor=PROBE["flank"], linewidth=1.5, zorder=3)
    ax.text(.9, at(0) + .04, "Centered Rabi", ha="left", va="bottom")
    ax.text(-3.5, at(-2.5), "Dither", ha="right", va="center")
    ax.text(3.8, at(2.5), "Dither and\nfixed flank", ha="left", va="center")
    ax.set(xlabel="Drive minus qubit frequency (kHz)", ylabel="Outcome probability", xlim=(-10, 10), xticks=range(-10, 11, 5), ylim=(0, 1.14),
           yticks=(0, .5, 1))


def probe_response():
    d = read("probe_response")
    x = d.detuning_hz / 1000
    fig = plt.figure(figsize=(WIDTH, 4.75))
    top, bottom = fig.subfigures(2, 1, height_ratios=(1, 1.12))
    loop, points = top.subplots(1, 2, width_ratios=(1.55, 1))
    axes = bottom.subplots(1, 2)
    draw_loop(loop)
    draw_probe_points(points, x, d.centered_response)
    letter(loop, "a", "One control step")
    letter(points, "b", "Where each probe measures")
    lines = (("centered", "rabi", (0, (3.2, 1.8))), ("flank", "flank", (0, (1.2, 1.2))), ("dither", "dither", "-"))
    for ax, columns in zip(axes, (("centered_response", "flank_response", "dither_difference"),
                                  ("centered_info", "flank_info", "dither_info"))):
        ax.axvspan(-1, 1, color="#f1f1f1", zorder=0, linewidth=0)
        ax.axvline(0, color=BASE, linewidth=.8, zorder=1)
        for (_, probe, dash), column in zip(lines, columns):
            ax.plot(x, d[column], color=PROBE[probe], linestyle=dash, linewidth=1.6)
        ax.set(xlabel="Tracking error (kHz)", xlim=(-10, 10), xticks=range(-10, 11, 5))
    axes[0].set_ylabel("Expected signal")
    axes[1].set_ylabel("Fisher information per shot (kHz$^{-2}$)")
    axes[1].set_ylim(0, .15)
    letter(axes[0], "c", "Signal against tracking error")
    letter(axes[1], "d", "Information in one shot")
    keys = [Line2D([], [], color=PROBE[p], linestyle=dash, linewidth=1.6, label=NAME[p]) for _, p, dash in lines]
    bottom.legend(handles=keys, loc="outside lower center", ncols=3, handlelength=2.6)
    zero = d.iloc[(d.detuning_hz.abs()).argmin()]
    assert zero.detuning_hz == 0
    save(fig, "fig1_loop_and_probes",
         "Control loop and probes. **a** One control step: the controller moves the drive, the qubit drifts, and the probe returns counts that depend on "
         "the tracking error. **b** Points on the resonance that each probe measures when the tracking error is zero: the peak for centered Rabi "
         "(diamond), both sides for two-point dither (filled circles) and one side for the fixed flank (ring). **c** Expected signal against tracking "
         "error: the outcome probability for centered Rabi and the fixed flank, and the difference between the two sides for dither. **d** Local "
         "Fisher information per shot. The gray band marks ±1 kHz. Analytic curves for the nominal settings: Rabi rate 5 kHz, probe shift 2.5 kHz, 2% readout error",
         "The centered response is the same for positive and negative errors, so it does not show the direction of the error.",
         f"At zero error the information per shot is {zero.centered_info:.3f}, {zero.flank_info:.3f} and {zero.dither_info:.3f} kHz⁻² for centered Rabi, "
         f"the fixed flank and dither.",
         "Say that this describes the nominal measurement. It does not explain what PPO learned.")


def lock_overview():
    models, summary = read("lock_per_model"), read("lock_summary")
    models, summary = models[models.width_hz == 1000], summary[summary.width_hz == 1000]
    rows = [("rabi", "ppo", "new"), ("rabi", "ppo", "original"), ("rabi", "bayes", "fixed"),
            ("dither", "ppo", "new"), ("dither", "ppo", "original"), ("dither", "bayes", "fixed"), ("dither", "pid", "fixed")]
    height = [0, 1, 2, 3.7, 4.7, 5.7, 6.7]
    label = {("ppo", "new"): "PPO, new models", ("ppo", "original"): "PPO, original models",
             ("bayes", "fixed"): "Bayesian tracker", ("pid", "fixed"): "PID"}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.35), sharey=True)
    offsets = np.array([.0, .16, -.16, .08, -.08, .22, -.22, .12, -.12, .04])
    for ax, (family, title), mark in zip(axes, PANELS, "ab"):
        for y, (probe, controller, kind) in zip(height, rows):
            where = dict(controller=controller, models=kind, probe=probe, family=family)
            s, ink = one(summary, **where), CONTROLLER[controller]
            hollow = kind == "original"
            if controller == "ppo":
                dots = models[(models.controller == "ppo") & (models.models == kind) & (models.probe == probe)
                              & (models.family == family)].sort_values("seed")
                assert len(dots) == 10
                ax.scatter(dots.lock_pct, y + offsets, s=11, color=ink, alpha=.32, linewidth=0, zorder=2)
                ax.errorbar(s.lock_pct, y, xerr=[[s.lock_pct - s.ci_low], [s.ci_high - s.lock_pct]], color=ink, elinewidth=1.4,
                            capsize=3.2, capthick=1.4, zorder=3)
            ax.plot(s.lock_pct, y, SHAPE[controller], color=ink, markersize=5, markerfacecolor="white" if hollow else ink,
                    markeredgecolor=ink, markeredgewidth=1.2, zorder=4)
            ax.text(1.005, y, f"{s.lock_pct:.1f}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8)
        for kind, text, side in (("none", "No control", "left"), ("ceiling", "Oracle", "right")):
            v = one(summary, controller=kind, probe="dither", family=family).lock_pct
            ax.axvline(v, color="#8a8a8a", linewidth=.9, zorder=1)
            ax.text(v + (1.4 if side == "left" else -1.4), 2.86, text, ha=side, va="center", color=SOFT, **on_white())
        ax.set(xlim=(8, 92), xlabel="Steps locked within ±1 kHz (%)", yticks=height,
               yticklabels=[label[c, k] for _, c, k in rows])
        ax.set_ylim(7.3, -1.25)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelcolor=INK)
        letter(ax, mark, title)
        for y, probe in ((-.8, "rabi"), (2.86, "dither")):
            if ax is axes[0]:
                ax.text(-.02, y, NAME[probe], transform=ax.get_yaxis_transform(), ha="right", va="center", fontweight="bold")
    g = {f: {(p, c, k): one(summary, controller=c, models=k, probe=p, family=f).lock_pct for p, c, k in rows} for f, _ in PANELS}
    probe_gain = [g[f]["dither", c, k] - g[f]["rabi", c, k] for f, _ in PANELS for c, k in (("ppo", "new"), ("bayes", "fixed"))]
    controller_gap = [abs(g[f][p, "ppo", "new"] - g[f][p, c, "fixed"]) for f, _ in PANELS
                      for p, c in (("rabi", "bayes"), ("dither", "bayes"), ("dither", "pid"))]
    save(fig, "fig2_lock_by_probe_and_controller",
         "Lock by probe and controller. Share of steps with a tracking error within ±1 kHz, without the first 20 steps, averaged over **a** 34 one-factor tests and "
         "**b** the 25 conditions of the joint drift and readout grid. Small dots, single trained PPO models (10 per row); large markers, means, printed "
         "at the right; bars, 95% t intervals across models. Filled circles, new models trained on separate data; open circles, original models. "
         "Vertical lines, no control and an oracle that is given the previous true frequency",
         f"Going from centered Rabi to dither raised mean lock by {min(probe_gain):.1f} to {max(probe_gain):.1f} points (new PPO models and the Bayesian tracker). "
         f"On the same probe, PPO differed from the classical controllers by {min(controller_gap):.1f} to {max(controller_gap):.1f} points.",
         "State these as measured differences in these tests. The project's claim rules exclude saying that the probe dominates.",
         "The configured PID needs a signed error, so it runs only with dither.",
         "The oracle is a reference and not an upper bound, because three one-factor tests delay its corrections.")


def comparisons():
    d = read("comparisons")
    d = d[(d.subset == "all_labels") & (d.width_hz == 1000)]
    rows = [("dither_minus_rabi", "ppo_gain", "PPO: dither − Rabi"), ("dither", "ppo_minus_bayes", "Dither: PPO − Bayesian"),
            ("dither", "ppo_minus_pid", "Dither: PPO − PID"), ("rabi", "ppo_minus_bayes", "Rabi: PPO − Bayesian"),
            ("dither_minus_rabi", "bayes_gain_minus_ppo_gain", "Probe gain: Bayesian − PPO")]
    height = [0, 1, 2, 3, 4.6]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), sharey=True)
    for ax, (family, title), mark in zip(axes, PANELS, "ab"):
        ax.axvline(0, color="#8a8a8a", linewidth=.9, zorder=1)
        for y, (probe, metric, _) in zip(height, rows):
            for kind, shift in (("independent_seed", -.17), ("original", .19)):
                r = one(d, models=kind, family=family, probe=probe, metric=metric)
                new = kind == "independent_seed"
                ink = CONTROLLER["ppo"] if new else "#8a8a8a"
                ax.hlines(y + shift, r.ci_low_pp, r.ci_high_pp, color=ink, linewidth=1.6 if new else 1.2, zorder=2)
                ax.plot(r.point_pp, y + shift, "o", color=ink, markersize=4.4, markerfacecolor=ink if new else "white",
                        markeredgecolor=ink, markeredgewidth=1.1, zorder=3)
            r = one(d, models="independent_seed", family=family, probe=probe, metric=metric)
            ax.text(1.0, y, span(r), transform=ax.get_yaxis_transform(), va="center", ha="right", **on_white())
        ax.set(xlim=(-13, 52), xticks=range(-10, 31, 10), xlabel="Difference in lock (percentage points)", yticks=height,
               yticklabels=[t for *_, t in rows])
        ax.xaxis.set_label_coords(.355, -.155)
        ax.set_ylim(5.15, -.85)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.text(1.0, -.72, "New models, mean [95% interval]", transform=ax.get_yaxis_transform(), ha="right", va="center", color=SOFT, **on_white())
        letter(ax, mark, title)
    axes[0].text(-.02, 3.82, "Not planned in advance", transform=axes[0].get_yaxis_transform(), ha="right", va="center",
                 fontsize=8, color=SOFT, fontstyle="italic")
    keys = [Line2D([], [], marker="o", color=CONTROLLER["ppo"], linewidth=1.6, markersize=4.4, label="New models"),
            Line2D([], [], marker="o", color="#8a8a8a", linewidth=1.2, markersize=4.4, markerfacecolor="white", label="Original models")]
    fig.legend(handles=keys, loc="outside lower center", ncols=2)
    a, b = (one(d, models="independent_seed", family=f, probe="rabi", metric="ppo_minus_bayes") for f, _ in PANELS)
    c = one(d, models="independent_seed", family="joint", probe="dither_minus_rabi", metric="bayes_gain_minus_ppo_gain")
    n = one(read("comparisons").query("subset == 'without_nominal_repeats' and width_hz == 1000"), models="independent_seed",
            family="one_factor", probe="rabi", metric="ppo_minus_bayes")
    save(fig, "fig3_planned_comparisons",
         "Planned comparisons for the new and the original PPO models. Differences in lock within ±1 kHz, averaged over **a** the one-factor tests and "
         "**b** the joint grid. Points, means over 10 models per probe; bars, 95% t intervals (Welch intervals for differences between probes). "
         "The last row was not planned in advance",
         "All four planned comparisons kept their direction, with intervals that exclude zero.",
         f"With centered Rabi the sign of PPO minus the Bayesian tracker depends on the test set: {span(a, 2)} on the one-factor tests and {span(b, 2)} on the joint grid.",
         f"Seven of the one-factor tests repeat the nominal condition. Without them that lead is {span(n, 2)}, so it is not clear of zero.",
         f"The unplanned comparison includes zero on the joint grid: {span(c, 2)}.",
         "The intervals are not adjusted for multiple comparisons.")


def stressors():
    d = read("lock_by_stressor")
    d["value"] = d.value.astype(str)
    factors = [("drift_sigma", "Drift step σ (kHz)", ["250", "500", "1000", "2000", "4000"], ["0.25", "0.5", "1", "2", "4"]),
               ("readout", "Readout error (%)", ["0", "0.02", "0.05", "0.1", "0.2"], ["0", "2", "5", "10", "20"]),
               ("shots", "Shots per step", ["64", "128", "256", "512", "1024", "4096", "16384"], ["64", "", "256", "", "1k", "", "16k"]),
               ("action_delay", "Action delay (steps)", ["0", "1", "2", "3"], ["0", "1", "2", "3"]),
               ("omega", "Rabi rate (kHz)", ["2500", "5000", "10000"], ["2.5", "5", "10"]),
               ("dac_bits", "Control resolution (bits)", ["6", "8", "10", "12", "16"], ["6", "8", "10", "12", "16"]),
               ("drift_kind", "Type of drift", ["gaussian", "ou", "onef", "sinusoid", "telegraph"], ["Walk", "OU", "1/f", "Sine", "Tele."])]
    assert sum(len(v) for _, _, v, _ in factors) == 34
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 4.1), sharey=True)
    for ax, (factor, title, values, names), mark in zip(axes.flat, factors, "abcdefg"):
        panel = d[d.factor == factor]
        assert set(panel.value) == set(values), (factor, set(panel.value))
        x = np.arange(len(values))
        ax.axvspan(*(values.index(one(panel, controller="bayes", probe="rabi", nominal=True).value) + np.array([-.32, .32])),
                   color="#f1f1f1", linewidth=0, zorder=0)
        for controller, kind, probe in reversed(SERIES):
            s = panel[(panel.controller == controller) & (panel.models == kind) & (panel.probe == probe)].set_index("value").loc[values]
            look = series_look(controller, probe)
            if factor == "drift_kind":
                look["linestyle"] = "none"
            ax.plot(x, s.lock_pct, clip_on=False, zorder=3, **look)
            if controller == "ppo":
                ax.vlines(x, s.ci_low, s.ci_high, color=look["color"], linewidth=1, zorder=2)
        ax.set(xticks=x, xticklabels=names, xlim=(-.45, len(values) - .55), ylim=(0, 100), yticks=range(0, 101, 25), xlabel=title)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"$\\bf{{{mark}}}$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Locked within ±1 kHz (%)")
    axes[1, 3].axis("off")
    axes[1, 3].legend(handles=series_keys(), loc="center", handlelength=2.8, labelspacing=.8)
    def at(factor, value, controller, probe, kind="fixed"):
        return one(d, factor=factor, value=value, controller=controller, models=kind, probe=probe).lock_pct
    def ci(factor, value, probe):
        q = one(d, factor=factor, value=value, controller="ppo", models="new", probe=probe)
        return f"{q.lock_pct:.1f}% [{q.ci_low:.1f}, {q.ci_high:.1f}]"
    def wins(controller, kind):
        k = d[(d.controller == controller) & (d.models == kind)].pivot(index=["factor", "value"], columns="probe", values="lock_pct")
        assert len(k) == 34
        return int((k.dither > k.rabi).sum())
    save(fig, "fig4_lock_by_condition",
         "Lock in each one-factor test. One setting changes per panel: **a** drift step, **b** readout error, **c** shots per step, **d** action delay, "
         "**e** Rabi rate, **f** control resolution, **g** type of drift (Walk, random walk; OU, Ornstein–Uhlenbeck; Tele., telegraph). The gray band "
         "marks the nominal value. PPO points are means over the 10 new models with 95% t intervals",
         "With dither, PID and the Bayesian tracker nearly overlap in most tests, so the PID markers are often hidden.",
         f"Dither has a higher mean than centered Rabi in {wins('ppo', 'new')} of 34 tests for PPO and in {wins('bayes', 'fixed')} of 34 for the Bayesian tracker. "
         f"The exceptions all involve an action delay or a changed Rabi rate.",
         f"With corrections one step late, PPO with dither keeps {ci('action_delay', '1', 'dither')} lock. That is more than the Bayesian tracker "
         f"({at('action_delay', '1', 'bayes', 'dither'):.1f}%), which assumes no delay, but its interval includes PID ({at('action_delay', '1', 'pid', 'dither'):.1f}%). "
         f"At two steps PPO is ahead of both: {ci('action_delay', '2', 'dither')} against {at('action_delay', '2', 'pid', 'dither'):.1f}% and "
         f"{at('action_delay', '2', 'bayes', 'dither'):.1f}%.",
         f"With centered Rabi and one step of delay, PPO almost never holds lock ({at('action_delay', '1', 'ppo', 'rabi', 'new'):.1f}%).",
         f"At a Rabi rate of 10 kHz the PPO models with dither differ widely: {ci('omega', '10000', 'dither')} against {ci('omega', '10000', 'rabi')} with centered Rabi.",
         "These readings of single tests were not planned in advance. Say so in the text.")


def joint_grid():
    d = read("lock_joint_grid")
    def table(controller, kind, probe):
        s = d[(d.controller == controller) & (d.models == kind) & (d.probe == probe)]
        assert len(s) == 25
        return s.pivot(index="drift_sigma_hz", columns="readout_error", values="lock_pct")
    ppo = {p: table("ppo", "new", p) for p in ("rabi", "dither")}
    bayes = {p: table("bayes", "fixed", p) for p in ("rabi", "dither")}
    panels = [("PPO: dither − Rabi", ppo["dither"] - ppo["rabi"]), ("Rabi: PPO − Bayesian", ppo["rabi"] - bayes["rabi"]),
              ("Dither: PPO − Bayesian", ppo["dither"] - bayes["dither"])]
    limit = 55
    assert max(np.abs(t.to_numpy()).max() for _, t in panels) < limit
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6), sharey=True)
    for ax, (title, t), mark in zip(axes, panels, "abc"):
        image = ax.pcolormesh(np.arange(6), np.arange(6), t.to_numpy(), cmap=GAP, vmin=-limit, vmax=limit, edgecolor="white", linewidth=1.2)
        for (row, col), v in np.ndenumerate(t.to_numpy()):
            shade = np.dot(np.where((c := np.array(GAP((v + limit) / (2 * limit))[:3])) <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4),
                           [.2126, .7152, .0722])
            ax.text(col + .5, row + .5, signed(v, 0) if abs(v) >= .5 else "0", ha="center", va="center", fontsize=8,
                    color="white" if 1.05 / (shade + .05) > (shade + .05) / .0593 else INK)
        ax.set(xticks=np.arange(5) + .5, xticklabels=[f"{100 * c:g}" for c in t.columns], yticks=np.arange(5) + .5,
               yticklabels=[f"{s / 1000:g}" for s in t.index], xlabel="Readout error (%)")
        ax.grid(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        letter(ax, mark, title)
    axes[0].set_ylabel("Drift step σ (kHz)")
    bar = fig.colorbar(image, ax=axes, shrink=.92, aspect=22, pad=.015, ticks=range(-50, 51, 25))
    bar.outline.set_visible(False)
    bar.set_label("Difference in lock (pp)", labelpad=7)
    first, second, third = (t for _, t in panels)
    ahead = second.stack()
    ahead = ahead[ahead > 0].index
    assert max(i[0] for i in ahead) <= 500 and max(i[1] for i in ahead) <= .05
    save(fig, "fig5_joint_grid",
         "Joint drift and readout grid. Difference in lock within ±1 kHz, in percentage points, in each of 25 conditions for the new PPO models: "
         "**a** dither minus centered Rabi for PPO, **b** PPO minus the Bayesian tracker with centered Rabi, **c** the same with dither. All panels share "
         "one scale. Positive values mean that the first named option is ahead",
         f"Dither helps PPO in all {int((first.to_numpy() > 0).sum())} conditions, by {first.to_numpy().min():.1f} to {first.to_numpy().max():.1f} points.",
         f"With centered Rabi PPO leads the Bayesian tracker in {len(ahead)} of 25 conditions, all with a drift step of 0.5 kHz or less and readout error of 5% or less.",
         f"With dither PPO is behind in {int((third.to_numpy() < 0).sum())} of 25 conditions, by {-third.to_numpy().max():.1f} to {-third.to_numpy().min():.1f} points.")


def tolerance():
    d = read("lock_summary")
    widths = sorted(d.width_hz.unique())
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.95), sharey=True)
    for ax, (family, title), mark in zip(axes, PANELS, "ab"):
        ax.axvspan(.88, 1.135, color="#f1f1f1", linewidth=0, zorder=0)
        for controller, kind, probe in reversed(SERIES):
            s = d[(d.controller == controller) & (d.models == kind) & (d.probe == probe) & (d.family == family)].sort_values("width_hz")
            assert list(s.width_hz) == widths
            look = series_look(controller, probe)
            ax.plot(s.width_hz / 1000, s.lock_pct, zorder=3, **look)
            if controller == "ppo":
                ax.vlines(s.width_hz / 1000, s.ci_low, s.ci_high, color=look["color"], linewidth=1, zorder=2)
        ax.set_xscale("log")
        ax.set_xticks([w / 1000 for w in widths], ["0.5", "1", "2", "3.3", "5"])
        ax.minorticks_off()
        ax.set(xlim=(.44, 5.7), ylim=(0, 100), yticks=range(0, 101, 25), xlabel="Allowed error, half-width (kHz)")
        ax.grid(axis="x", visible=False)
        letter(ax, mark, title)
    axes[0].set_ylabel("Steps locked (%)")
    fig.legend(handles=series_keys(), loc="outside lower center", ncols=5, handlelength=2.6, columnspacing=1.1, handletextpad=.5)
    c = read("comparisons")
    c = c[(c.subset == "all_labels") & (c.models == "independent_seed") & (c.family == "one_factor") & (c.probe == "rabi") & (c.metric == "ppo_minus_bayes")]
    save(fig, "fig6_lock_tolerance",
         "Lock at other tolerances. Share of steps with a tracking error within the allowed half-width, averaged over **a** the one-factor tests and "
         "**b** the joint grid. PPO points are means over the 10 new models with 95% t intervals. The gray band marks the main tolerance, ±1 kHz",
         f"With centered Rabi the one-factor difference between PPO and the Bayesian tracker changes sign with the tolerance: {span(one(c, width_hz=1000), 2)} "
         f"points at ±1 kHz and {span(one(c, width_hz=2000), 2)} at ±2 kHz.",
         "Only these five tolerances were saved, so nothing can be said about the full error distribution.")


def flank():
    d, c = read("flank_lock"), read("flank_calibrated")
    d = d[d.width_hz == 1000]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), sharey=True, width_ratios=[1.45, 1])
    marks = {"rabi": "o", "flank": "D", "dither": "s"}
    ax = axes[0]
    for probe, shift in (("rabi", -.17), ("flank", 0), ("dither", .17)):
        for i, setting in enumerate(("S0", "S1", "S2")):
            r = one(d, setting=setting, arm_or_contrast=probe)
            ax.vlines(i + shift, 0, r.point, color=PROBE[probe], linewidth=1.6, alpha=.35, zorder=2)
            ax.plot(i + shift, r.point, marks[probe], color=PROBE[probe], markersize=6, markeredgecolor="white", markeredgewidth=.7, zorder=3)
            ax.text(i + shift, r.point + 4.2, f"{r.point:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set(xticks=range(3), xticklabels=["Slow drift,\n2% readout error", "Fast drift,\n2% readout error", "Slow drift,\n20% readout error"],
           xlim=(-.5, 2.5), ylim=(0, 108), yticks=range(0, 101, 25), ylabel="Locked within ±1 kHz (%)")
    ax.tick_params(axis="x", labelcolor=INK)
    letter(ax, "a", "Three probes, same Bayesian tracker")
    ax = axes[1]
    for probe in ("flank", "dither"):
        pair = [one(c, comparison=f"{probe}_{k}") for k in ("original", "calibrated")]
        ax.plot([0, 1], [r.point for r in pair], color=PROBE[probe], linewidth=1.6, zorder=2)
        ax.plot([0, 1.035 if probe == "flank" else .965], [r.point for r in pair], marks[probe], color=PROBE[probe], markersize=6,
                markeredgecolor="white", markeredgewidth=.7, zorder=3)
        ax.text(-.07, pair[0].point, f"{pair[0].point:.1f}", ha="right", va="center", fontsize=8)
    ends = [one(c, comparison=f"{p}_calibrated").point for p in ("dither", "flank")]
    ax.text(1.11, np.mean(ends), f"{ends[0]:.1f} dither\n{ends[1]:.1f} flank", ha="left", va="center", fontsize=8, linespacing=1.5)
    ax.set(xticks=[0, 1], xticklabels=["Tracker assumes 2%\n(not calibrated)", "Tracker assumes 20%\n(calibrated)"], xlim=(-.42, 1.62))
    ax.tick_params(axis="x", labelcolor=INK)
    letter(ax, "b", "At 20% readout error")
    for a in axes:
        a.grid(axis="x", visible=False)
    fig.legend(handles=[Line2D([], [], marker=marks[p], linestyle="none", color=PROBE[p], markersize=6, markeredgecolor="white", label=NAME[p])
                        for p in marks], loc="outside lower center", ncols=3)
    pooled = one(d, setting="equal_weight", arm_or_contrast="dither_minus_flank")
    gap = {k: one(c, comparison=k) for k in ("G_original", "G_calibrated")}
    text = lambda r: f"{signed(r.point, 2)} [{signed(r.ci_low, 2)}, {signed(r.ci_high, 2)}]"
    save(fig, "fig7_flank_and_calibration",
         "Fixed flank and readout calibration. Lock within ±1 kHz for the same Bayesian tracker, 1,000 matched episodes per point. **a** Three probes in three "
         "planned settings (slow drift, 0.5 kHz per step; fast drift, 1 kHz per step). **b** The setting with 20% readout error, when the tracker assumes "
         "2% or the true 20%. The 95% bootstrap intervals are smaller than the markers",
         f"Averaged over the three settings, dither minus flank is {text(pooled)} points. Nearly all of it comes from the setting with 20% readout error.",
         f"In that setting, telling the tracker the true readout error shrinks the difference from {text(gap['G_original'])} to {text(gap['G_calibrated'])} points.",
         "Panel b was added after panel a was seen. Label it as a later follow-up.",
         "The result covers this tracker and these settings. It says nothing about PPO, which was never trained on the flank.")


def render(name):
    style()
    CAPTIONS.clear()
    PROBLEMS.clear()
    globals()[name]()
    return dict(CAPTIONS), list(PROBLEMS)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    figures = (probe_response, lock_overview, comparisons, stressors, joint_grid, tolerance, flank)
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(render, [f.__name__ for f in figures]))
    captions = {stem: text for part, _ in done for stem, text in part.items()}
    problems = [p for _, part in done for p in part]
    assert len(captions) == len(figures)
    print("\n".join(["Layout problems:", *problems]) if problems else f"{len(captions)} figures, no layout problems")
    raise SystemExit(bool(problems))


if __name__ == "__main__":
    main()
