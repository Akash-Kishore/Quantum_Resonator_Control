"""Redraw the registered implementation and exploratory robustness panels."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figstyle import (COLOR, MARKER, Meta, STYLES, common_ylim, entity, errorbars,
                      figure, panel, reference, save)
from shared import (CODE, EXPANSION, LOCK, PAPER, PP, PERTURB, PROBES, SEED, SHORT, boot_note,
                    describe_budgets, interval, multinomial, paired_values, read_json,
                    table, table_source, unique_text, working_dirs, write_table)

SCRIPT = Path(__file__).name
REGISTERED = PAPER / "code/paperfix/experiment_plan.json"
PLAN = read_json(REGISTERED)
EXT = read_json(EXPANSION)
LETTERS = "ABCDEF"


def a1():
    data = table("tier2_A1_fidelity")
    fig, axes, footer = figure("Nominal measurement implementation agreement", 1, 3, 3.65)
    a = PLAN["A"]
    margin = a["measurement_mean_tolerance_fraction"] * PP
    smallest = data.detuning_hz.abs().replace(0, np.nan).min()
    bound = max(margin, (PP*PERTURB*data[["ci_low", "ci_high"]]).abs().max().max())
    for i, (probe, ax) in enumerate(zip(PROBES, axes.ravel())):
        this = data[data.probe == probe].sort_values("detuning_hz")
        ax.set_xscale("symlog", linthresh=smallest)
        ax.axhspan(-margin, margin, color=COLOR["grid"], alpha=.46)
        reference(ax, zero=0)
        for j, (channel, group) in enumerate(this.groupby("channel", sort=False)):
            x = group.detuning_hz.to_numpy()
            effect = group.delta * PP * PERTURB
            color = COLOR[probe]
            ax.plot(x, effect, ls=STYLES[j], lw=.85, color=color)
            errorbars(ax, x, effect, PP*PERTURB*group.ci_low, PP*PERTURB*group.ci_high, color,
                      symbol=("o", "s")[j], label=channel)
        cap = int(data.detuning_hz.abs().max())
        ax.set(xticks=(-cap,0,cap), xticklabels=(f"−{cap:,}", "0", f"{cap:,}"),
               xlabel="Detuning (Hz)", ylim=(-1.12*bound, 1.12*bound))
        if i == 0:
            ax.set_ylabel("Aer − surrogate count fraction (pp)")
        ax.legend(loc="upper left", ncols=2)
        panel(ax, LETTERS[i], SHORT[probe])
    within = (PP*PERTURB*data.ci_low >= -margin) & (PP*PERTURB*data.ci_high <= margin)
    label = (f"{within.sum()}/{len(within)} nominal channel comparisons lie inside the registered ±{margin:g} pp margin "
             f"(shaded). The largest absolute count-fraction difference is {PP*PERTURB*data.delta.abs().max():.3f} pp. "
             + boot_note("independent count repeats in each engine")
             + " This compares simulator implementations under the registered probes.")
    meta = Meta("nominal measurement", unique_text(data.engine), "Rabi, dither, Ramsey IQ", "fixed detunings",
                describe_budgets(data.repeats) + " repeats, " + describe_budgets(data.shot_budget) + " shots per probe")
    save(fig, footer, "a1_implementation", label, meta, SCRIPT, [REGISTERED, *table_source("tier2_A1_fidelity")],
         "C08; C10", "All nominal A1 count fractions against the registered implementation margin.")


def a2():
    data = table("tier2_A2_paired")
    fig, axes, footer = figure("Nominal closed-loop implementation agreement", 1, 3, 3.65)
    margin = PLAN["A"]["closed_loop_lock_tolerance_fraction"] * PP
    for i, (probe, ax) in enumerate(zip(PROBES, axes.ravel())):
        d = data[data.probe == probe]
        ax.axhspan(-margin, margin, color=COLOR["grid"], alpha=.46)
        reference(ax)
        for j, row in enumerate(d.itertuples()):
            key = entity(row.arm)
            if key == "ppo":
                values = np.array(list(paired_values(row.differences).values()))
                ax.scatter(j+np.linspace(-.18,.18,len(values)), PP*PERTURB*values, marker="o",
                           s=16, facecolors="none", edgecolors=COLOR[key], lw=.7)
            errorbars(ax, [j], [PP*PERTURB*row.delta], [PP*PERTURB*row.ci_low],
                      [PP*PERTURB*row.ci_high], COLOR[key], MARKER[key])
        ax.set(xticks=np.arange(len(d)), xticklabels=[x.replace("noctrl", "No control").replace("hill", "Hill climb").replace("pid", "PID") for x in d.arm],
               xlabel="Archived controller")
        if i == 0:
            ax.set_ylabel("Aer − surrogate lock (pp)")
        panel(ax, LETTERS[i], SHORT[probe])
    vals = [x for r in data[data.arm == "PPO"].differences for x in paired_values(r).values()]
    common_ylim(axes.ravel(), np.r_[[-margin, margin], PP*PERTURB*np.r_[data.ci_low, data.ci_high, vals]])
    within = (data.ci_low*PERTURB*PP >= -margin)&(data.ci_high*PERTURB*PP <= margin)
    text = (f"{int(within.sum())}/{len(within)} intervals fall inside the registered ±{margin:g} pp margin. "
            f"The largest absolute group estimate is {data.delta.abs().max()*PP*PERTURB:.3f} pp. "
            + boot_note("paired PPO model seeds or paired episode indices for the fixed controllers")
            + " Hollow points are PPO seed effects. Fixed-controller results condition on the archived controller. "
            "These are nominal comparisons between implementations.")
    ppo_counts = data.loc[data.arm == "PPO", "pair_count"]
    meta = Meta("nominal closed loop", "Aer and surrogate", "Rabi, dither, Ramsey IQ",
                unique_text(ppo_counts) + " PPO", f"{EXT['closed_loop_episodes']:,} paired episodes per cell")
    save(fig, footer, "a2_implementation", text, meta, SCRIPT,
         [REGISTERED, EXPANSION, *table_source("tier2_A2_paired", "tier2_A2_conditional_episode_intervals")],
         "C09; C10", "Nominal closed-loop lock differences on registered PPO pairs and fixed controllers.")


def gradient():
    lookup = table("tier2_B_2x2")
    summary = table("results_master_tier2")
    means = summary[(summary.experiment == "B") & (summary.metric == "mae")]
    effects = table("final_B_simple_effects")
    fig, ax, footer = figure("Observation and reward gradient interaction", 2, 2, 6.3)
    upper, lower, sentences = [], [], []
    rng = np.random.default_rng(SEED)
    for i, regime in enumerate(lookup.condition.unique()):
        sub = lookup[lookup.condition == regime].set_index(["reward_gradient", "observation_gradient"])
        for j, rew in enumerate(("OFF", "ON")):
            xs = np.arange(2) + (.035 if j else -.035)
            output = []
            for obs in ("OFF", "ON"):
                arm = sub.loc[(rew, obs), "arm"]
                arch = "frozen" if rew == "ON" else "new"
                group = means[(means.condition == regime) & (means.arm == f"{arm}/{arch}")]
                vals = paired_values(group.per_seed.item())
                output.append(list(vals.values()))
                assert np.isclose(np.mean(output[-1]), sub.loc[(rew, obs), "mean_mae_hz"])
            v = np.array(output) * PERTURB
            color = COLOR["frozen" if j else "retrained"]
            for seed in v.T:
                ax[0,i].plot(xs, seed, color=color, lw=.65, alpha=.36)
            samp = multinomial(rng, v.shape[1])
            lo, hi = interval(samp @ v.T)
            errorbars(ax[0,i], xs, v.mean(axis=1), lo, hi, color, ("o","s")[j])
            ax[0,i].plot(xs, v.mean(axis=1), color=color, ls=STYLES[j], label="Reward " + rew)
            upper.extend(v.ravel())
            upper.extend(lo)
            upper.extend(hi)
        ax[0,i].set(xticks=(0,1), xticklabels=("OFF","ON"), xlabel="Observation gradient",
                    ylabel="Mean absolute error (Hz)" if i == 0 else "")
        ax[0,i].legend(loc="center right")
        panel(ax[0,i], LETTERS[i], "Gaussian" if regime == "gaussian" else "Ornstein–Uhlenbeck")
        q = effects[(effects.regime == regime) & effects.effect.str.startswith(("observation effect |", "interaction difference"))]
        names = {"observation effect | reward OFF": "Obs. effect\nReward OFF",
                 "observation effect | reward ON": "Obs. effect\nReward ON",
                 "interaction difference of observation effects": "Interaction"}
        for j, r in enumerate(q.itertuples()):
            values = np.array(list(paired_values(r.per_seed).values()))*PERTURB
            ax[1,i].scatter(j+np.linspace(-.17,.17,len(values)),values, s=15,
                            edgecolors=COLOR["ppo"], facecolors="none", lw=.7)
            errorbars(ax[1,i], [j], [r.delta*PERTURB], [r.ci_low*PERTURB], [r.ci_high*PERTURB], COLOR["ppo"])
            lower.extend(np.r_[values, [r.ci_low*PERTURB, r.ci_high*PERTURB]])
            if r.effect.startswith("interaction"):
                sentences.append(f"{regime} interaction {r.delta*PERTURB:+.1f} Hz "
                                 f"({r.ci_low*PERTURB:+.1f} to {r.ci_high*PERTURB:+.1f})")
        reference(ax[1,i])
        ax[1,i].set(xticks=np.arange(len(q)), xticklabels=q.effect.map(names),
                    xlabel="Paired archived contrast", ylabel="MAE difference (Hz)" if i == 0 else "")
        panel(ax[1,i], LETTERS[i+2], "Simple effects and interaction")
    common_ylim(ax[0], upper)
    common_ylim(ax[1], lower)
    text = ("Thin lines connect the retained directory labels within each reward setting. The archived training "
            "RNG identities are unavailable. Interaction subtracts the observation effect under reward OFF from "
            "the observation effect under reward ON. " + ". ".join(sentences) + ". "
            + boot_note("archived directory labels within cells and paired labels for effects")
            + " Inference is exploratory.")
    meta = Meta("stressed Gaussian and OU", "classical Lorentzian", unique_text(means.probe),
                unique_text(lookup.completed_model_labels) + " archived labels",
                f"{PLAN['B']['episodes_per_cell']:,} episodes per model per cell")
    save(fig, footer, "gradient_interaction", text, meta, SCRIPT,
         [REGISTERED, *table_source("tier2_B_2x2", "final_B_simple_effects", "results_master_tier2")],
         "C11", "Classical observation/reward gradient MAE interaction, with archived label blocks and intervals.")


def alignment():
    data = table("final_C_V3_per_seed")
    paired = table("final_C_paired")
    controls = table("tier2_C_environment_fixed")
    identity = controls[(controls.delta == 0) & (controls.delta_lock_fraction == 0) &
                        (controls.delta_static_guard == 0)].copy()
    source = table_source("final_C_V3_per_seed", "final_C_paired", "tier2_C_environment_fixed")
    write_table(identity, "v3_identity_controls", SCRIPT, source)
    fig, axes, footer = figure("V3 transfer with feature alignment", 2, 2, 6.35)
    units = (("mae", "Mean absolute error (Hz)"), ("lock_fraction", "Locked steps (%)"))
    for i, (cp, group) in enumerate(data.groupby("checkpoint", sort=True)):
        for j, (metric, ylabel) in enumerate(units):
            ax = axes[i,j]
            factor = PP if metric == "lock_fraction" else 1
            for shots, g in group.groupby("shots"):
                center = shots * np.geomspace(.91, 1.10, len(g))
                a = g[f"original_{metric}"].to_numpy()*factor
                b = g[f"aligned_{metric}"].to_numpy()*factor*PERTURB
                xx = np.stack([center*.985,center*1.015])
                ax.plot(xx, np.stack([a,b]), color=COLOR["truth"], alpha=.5, lw=.6)
                ax.scatter(xx[0],a,s=15,color=COLOR["feature_original"], marker="o", label="Original" if shots == g.shots.min() else "")
                ax.scatter(xx[1],b,s=15,color=COLOR["feature_aligned"], marker="s", label="Aligned" if shots == g.shots.min() else "")
            ticks = sorted(group.shots.unique())
            ax.set(xscale="log", xticks=ticks, xticklabels=[f"{k:,}" for k in ticks],
                   xlabel="Shots per measurement", ylabel=ylabel)
            panel(ax, LETTERS[2*i+j], ("Best checkpoint" if "best" in cp else "Final checkpoint"))
    for j, (metric, dummy) in enumerate(units):
        factor = PP if metric == "lock_fraction" else 1
        common_ylim(axes[:,j], factor*np.r_[data[f"original_{metric}"], data[f"aligned_{metric}"]*PERTURB])
    handles = [plt.Line2D([], [], marker=marker, linestyle="none", color=COLOR[style], label=label)
               for marker, style, label in (("o","feature_original","Original"),("s","feature_aligned","Aligned"))]
    axes[0,0].legend(handles=handles, loc="center", bbox_to_anchor=(.50,.86))
    n = data.seed.nunique()
    floor = 2 / 2**n
    x = data["aligned_mae"]*PERTURB - data["original_mae"]
    lock = data["aligned_lock_fraction"]*PERTURB - data["original_lock_fraction"]
    text = (f"Each segment connects the original and aligned V3 value for one of {n} saved model seeds at the same "
            "shots and checkpoint. Horizontal jitter makes pairs visible. "
            f"Mean paired MAE change spans {x.groupby([data.shots,data.checkpoint]).mean().min():+.1f} to "
            f"{x.groupby([data.shots,data.checkpoint]).mean().max():+.1f} Hz and mean paired lock change spans "
            f"{PP*lock.groupby([data.shots,data.checkpoint]).mean().min():+.2f} to "
            f"{PP*lock.groupby([data.shots,data.checkpoint]).mean().max():+.2f} pp. "
            f"The two-sided exact-test floor is {floor:.4f} with {n} pairs. "
            "The corrected paired p-values and guard results are in the frozen tables. Identity rows are tabulated.")
    meta = Meta("nominal environment fixed", "Aer", "Rabi", str(n),
                f"{PLAN['C']['episodes_per_cell']:,} episodes per cell; shots vary by row")
    save(fig, footer, "v3_alignment", text, meta, SCRIPT, [REGISTERED, *source], "C12; C13",
         "Paired V3 original and aligned MAE and locked-step fractions by seed, shots and checkpoint.")


def retraining():
    data = table("tier2_D_paired")
    fig, axes, footer = figure("Advancing-reset retraining by model seed", 1, 2, 4.0)
    pooled, texts = [], []
    for i, (endpoint, group) in enumerate(data.groupby("endpoint")):
        ax = axes[0,i]
        reference(ax)
        labels = []
        for j, row in enumerate(group.itertuples()):
            pairs = paired_values(row.differences)
            items = np.array(list(pairs.values())) * PP*PERTURB
            color = COLOR[row.probe]
            x = j + np.linspace(-.19,.19,len(items))
            ax.scatter(x, items, color=color, s=15, alpha=.72, marker=MARKER[row.probe])
            errorbars(ax, [j], [row.delta*PP*PERTURB], [row.ci_low*PP*PERTURB],
                      [row.ci_high*PP*PERTURB], COLOR["retrained"], "D")
            if row.probe == "dither" and "102" in pairs:
                idx = list(pairs).index("102")
                ax.scatter([x[idx]], [items[idx]], color=color, facecolors="none", s=45, linewidths=1.25)
                ax.annotate("102", xy=(x[idx],items[idx]), xytext=(9,2), textcoords="offset points", color=color)
            pooled.extend(np.r_[items, [row.ci_low*PP*PERTURB,row.ci_high*PP*PERTURB]])
            labels.append(SHORT[row.probe])
            texts.append(f"{endpoint} {SHORT[row.probe]} {row.delta*PP*PERTURB:+.2f} pp")
        ax.set(xticks=range(len(labels)), xticklabels=labels, xlabel="Probe", xlim=(-.48,len(labels)-.48))
        if i == 0:
            ax.set_ylabel("Retrained − archived lock (pp)")
        panel(ax, LETTERS[i], "Nominal" if "nominal" in endpoint else "One-factor stresses")
    common_ylim(axes.ravel(), pooled, pad=.12)
    n = unique_text(data.pair_count)
    text = ("Individual points show matched model-seed changes. The circled point identifies dither model seed 102. "
            "Diamonds show the paired mean. " + boot_note("paired model seeds") + " "
            + ". ".join(texts) + ". Reported effects describe this retraining comparison.")
    meta = Meta("nominal and stressed", "surrogate", "Rabi, dither, Ramsey IQ", n,
                f"{PLAN['D']['episodes_nominal']:,} nominal; {PLAN['D']['episodes_per_ofat_cell']:,} per stress label")
    save(fig, footer, "advancing_retraining", text, meta, SCRIPT, [REGISTERED, EXPANSION, *table_source("tier2_D_paired")],
         "C03; C14; C15", "Paired effects of advancing-reset retraining for all probes and endpoints.")


JOBS = dict(a1=a1, a2=a2, gradient=gradient, alignment=alignment, retraining=retraining)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", nargs="*")
    args = parser.parse_args()
    working_dirs()
    for job in (args.jobs or JOBS):
        JOBS[job]()

