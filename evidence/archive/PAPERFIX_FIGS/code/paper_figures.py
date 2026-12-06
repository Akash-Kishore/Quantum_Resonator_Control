"""Redraw paper overview, transfer and matched protocol figures from saved tables."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from figstyle import COLOR, MARKER, Meta, entity, errorbars, figure, panel, reference, save
from shared import (PP, PERTURB, PROBES, SHORT, SPEC, boot_note, describe_budgets, paired_values,
                    percent, table, table_source, unique_text, working_dirs, write_table)

SCRIPT = Path(__file__).name
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CTRL_NAMES = {"ctrl:bayes:nominal": "Bayes nominal", "ctrl:bayes:oracle": "Bayes oracle",
              "ctrl:noctrl": "No control", "ctrl:oracle": "Oracle", "ctrl:hill": "Hill climb",
              "ctrl:pid": "Tuned PID"}


def method_name(name):
    if name.startswith("rl__"):
        return "PPO " + name.split("__")[-1]
    if name.startswith("s15__"):
        return name.split("__")[-1].replace("_", " ")
    return CTRL_NAMES.get(name, name.replace("_", " "))


def method_key(name):
    return "ppo" if name.startswith("s15__") else entity(name)


def scale_values(values):
    return {seed: value * PERTURB for seed, value in paired_values(values).items()}


def add_seed_cloud(ax, y, values, color, marker, horizontal=True):
    v = np.asarray(list(values), float)
    offset = np.linspace(-.19, .19, len(v))
    x, yy = (PP * v, y + offset) if horizontal else (y + offset, PP * v)
    ax.scatter(x, yy, facecolors="none", edgecolors=color, marker=marker,
               linewidths=.7, s=12, alpha=.62, zorder=2)


def ofat():
    ppo = table("T2_Z1_P1P2_per_config")
    controllers = table("P2_controller_baselines")
    fig, axes, footer = figure("Controller lock across one-factor stresses", 2, 2, 6.75)
    caption = []
    for i, (probe, ax) in enumerate(zip(PROBES, axes.ravel())):
        rl = ppo[ppo.P2_probe == probe]
        fixed = controllers[controllers.probe == probe]
        settings = []
        for row in rl.itertuples():
            values = scale_values(row.P2_per_seed)
            settings.append((row.config, np.mean(list(values.values())), np.nan, np.nan, values))
        for row in fixed.itertuples():
            settings.append((row.method, row.episode_pooled, row.episode_ci_low, row.episode_ci_high, {}))
        y = np.arange(len(settings))
        for j, (method, mean, lo, hi, values) in enumerate(settings):
            key = method_key(method)
            if values:
                add_seed_cloud(ax, j, values.values(), COLOR[key], "o")
            if np.isfinite(lo):
                ax.hlines(j, PP*lo, PP*hi, color=COLOR[key], lw=1.2)
            ax.plot(PP * mean, j, color=COLOR[key], marker=MARKER[key], linestyle="none", ms=4)
        ax.set(yticks=y, yticklabels=[method_name(x[0]) for x in settings],
               xlabel="Locked steps (%)", xlim=(-3, PP+3))
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.6)
        panel(ax, LETTERS[i], f"{SHORT[probe]} · {rl.P2_conditions.iloc[0]} labels")
        plain = next(mean for name, mean, *rest in settings if name.endswith("__plain"))
        caption.append(f"{SHORT[probe]} plain PPO averaged {percent(plain)} across its {rl.P2_conditions.iloc[0]} applicable labels.")
    axes.ravel()[-1].axis("off")
    meta = Meta("stressed one-factor", unique_text(ppo.P2_engine), "Rabi, dither, Ramsey IQ",
                f"{unique_text(ppo.P2_seed_count)} PPO · fixed controls", describe_budgets(ppo.P2_episodes_per_cell) + " episodes per cell")
    info = ("Each panel uses that probe's applicable saved stresses. Hollow points show PPO model-seed means and "
            "solid points show method means. " + boot_note("episode indices shared across fixed-controller OFAT cells")
            + " ".join(["", *caption]))
    save(fig, footer, "ofat_controllers", info, meta, SCRIPT,
         table_source("T2_Z1_P1P2_per_config", "P2_controller_baselines"), "C02; C04; C05",
         "PPO seed outcomes and matched fixed-controller locked-step percentages across probe-specific one-factor stresses.")


def transfer():
    data = table("T4_transfer_matrix")
    data = data.copy()
    data["plot_mean"] = [np.mean(list(scale_values(v).values())) for v in data.per_seed]
    data["plot_sd"] = [np.std(list(scale_values(v).values()), ddof=1) for v in data.per_seed]
    fig, axes, footer = figure("Nominal transfer across evaluation protocols", 1, 1, 4.3)
    ax = axes[0, 0]
    avg = data.pivot(index="train_arm", columns="eval_cell", values="plot_mean")
    sd = data.pivot(index="train_arm", columns="eval_cell", values="plot_sd").reindex_like(avg)
    mesh = ax.pcolormesh(PP * avg.to_numpy(), cmap="Blues", norm=Normalize(0, PP), edgecolors="white", linewidth=.8)
    for (i, j), v in np.ndenumerate(avg.to_numpy()):
        ax.text(j+.5, i+.5, f"{PP*v:.1f}\n±{PP*sd.iat[i,j]:.1f}", ha="center", va="center",
                color="white" if v > .59 else COLOR["paper"])
    engines = data.set_index("eval_cell").engine.to_dict()
    ax.set(xticks=np.arange(len(avg.columns))+.5,
           xticklabels=[f"{k}\n{engines[k]}" for k in avg.columns],
           yticks=np.arange(len(avg.index))+.5, yticklabels=avg.index,
           xlabel="Nominal evaluation protocol", ylabel="Training arm")
    ax.grid(False)
    ax.invert_yaxis()
    cbar = fig.colorbar(mesh, ax=ax, label="Mean locked steps (%)")
    panel(ax, "A", "Mean and model-seed SD")
    values = data.plot_mean
    text = (f"Each cell shows the mean and sample SD in percentage points. Nominal cell means span "
            f"{percent(values.min())} to {percent(values.max())}. The column labels identify engine configurations. "
            "The stressed OFAT decomposition is in a separate supplement figure.")
    meta = Meta("nominal", unique_text(data.engine), SHORT[data.probe.iloc[0]], unique_text(data.seed_count),
                describe_budgets(data.episodes_per_cell) + " episodes per model per cell")
    save(fig, footer, "transfer_matrix", text, meta, SCRIPT, table_source("T4_transfer_matrix"), "C06",
         "Nominal transfer matrix with means and sample SDs by training and evaluation protocol.")


def sample():
    data = table("T5_sample_efficiency").sort_values("steps")
    fig, axes, footer = figure("Nominal RB sample efficiency", 1, 1, 4.15)
    ax = axes[0, 0]
    note = []
    for index, (arm, group) in enumerate(data.groupby("arm")):
        color, marker = COLOR["ppo"], ("o", "s")[index]
        means = np.array([np.mean(list(scale_values(x).values())) for x in group.per_seed])
        sd = np.array([np.std(list(scale_values(x).values()), ddof=1) for x in group.per_seed])
        if PERTURB == 1:
            assert np.allclose(sd, group.seed_sd)
        ax.plot(group.steps, PP*means, color=color, marker=marker, ls=("-", "--")[index],
                label=f"{arm} snapshots" if not (group.checkpoint == "best validation").any() else f"{arm} saved checkpoints", lw=1)
        for j, r in enumerate(group.itertuples()):
            vals = np.array(list(scale_values(r.per_seed).values()))
            jitter = np.geomspace(.95, 1.05, len(vals))
            ax.scatter(r.steps*jitter, PP*vals, marker=marker, facecolors="none", edgecolors=color, linewidths=.7, s=12)
            ax.vlines(r.steps, PP*(means[j]-sd[j]), PP*(means[j]+sd[j]), color=color, lw=1.2)
            if r.checkpoint == "best validation":
                ax.plot(r.steps, PP*means[j], marker="D", linestyle="none", ms=6, mfc="white", mec=color,
                        label=f"{arm} best-validation checkpoint")
                note.append(f"The {arm} best-validation checkpoint at {r.steps:,} steps averaged "
                            f"{percent(means[j])} with sample SD {PP*sd[j]:.2f} pp.")
    ax.set(xscale="log", xticks=sorted(data.steps.unique()),
           xticklabels=[f"{n:,}" for n in sorted(data.steps.unique())],
           xlabel="Surrogate-environment training steps (excludes classical pretraining)",
           ylabel="Locked steps (%)")
    ax.legend(loc="lower right")
    panel(ax, "A", "Archived PPO checkpoints")
    text = ("All points share nominal RB evaluation. Hollow markers show individual model seeds and bars show sample SD. "
            "The x-axis excludes earlier classical pretraining. " + " ".join(note)
            + " Checkpoint choices differ at the marked point, so these series characterize the saved protocols.")
    meta = Meta("nominal RB", unique_text(data.engine), SHORT[data.probe.iloc[0]], unique_text(data.seed_count),
                describe_budgets(data.episodes_per_cell) + " episodes per model per cell")
    save(fig, footer, "sample_efficiency", text, meta, SCRIPT, table_source("T5_sample_efficiency"), "C06",
         "Nominal RB lock by surrogate training steps, PPO seed, and archived checkpoint type.")


def stressed_gap():
    data = table("T6_gap_decomposition")
    refs = table("T4_transfer_matrix")
    protocol = table("matched_protocol_comparisons").query("evaluation_cell == 'RB' and condition != 'nom'")
    fig, axes, footer = figure("Stressed RB gap decomposition", 1, 1, 3.2)
    ax = axes[0, 0]
    reference(ax, "x")
    labels = []
    for j, r in enumerate(data.itertuples()):
        vals = np.array([float(x) for x in r.per_seed.split(";")]) * PERTURB
        mean = vals.mean()
        add_seed_cloud(ax, j, vals, COLOR["ppo"], "o")
        errorbars(ax, [j], [PP*mean], [PP*r.ci_low*PERTURB], [PP*r.ci_high*PERTURB],
                  COLOR["ppo"], horizontal=True)
        labels.append(r.effect.capitalize())
    ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Change in locked steps (pp)")
    ax.invert_yaxis()
    panel(ax, "A", "Factorial effects within stressed endpoints")
    n = len(vals)
    meta = Meta("stressed RB OFAT", "surrogate", SHORT[refs.probe.iloc[0]], str(n),
                describe_budgets(protocol.episodes) + " episodes per model per cell")
    text = (f"The {n} model-seed effects are shown for each contrast. "
            + boot_note("paired model-seed effects", seed=SPEC["transfer_bootstrap_seed"])
            + f" The interaction averaged {PP*data.loc[data.effect == 'interaction', 'mean'].item()*PERTURB:+.2f} pp. "
            "These are stressed comparisons within the archived factorial.")
    save(fig, footer, "stressed_gap", text, meta, SCRIPT,
         table_source("T6_gap_decomposition", "T4_transfer_matrix", "matched_protocol_comparisons"), "C06",
         "Stressed RB lineshape, readout-noise and interaction effects.")


def classical():
    data = table("classical_verification")
    data = data[data.metric == "mae"].copy()
    fig, axes, footer = figure("Archived classical tracking protocols", 1, 2, 3.85)
    means = []
    for i, (regime, group) in enumerate(data.groupby("drift", sort=True)):
        ax = axes[0, i]
        for j, r in enumerate(group.itertuples()):
            cloud = list(scale_values(r.per_seed).values())
            if cloud:
                ax.scatter(cloud, j+np.linspace(-.17,.17,len(cloud)), facecolors="none", edgecolors=COLOR["ppo"], s=16, lw=.65)
                v = np.mean(cloud)
            else:
                v = r.episode_pooled * PERTURB
            ax.plot(v, j, "o", color=COLOR["ppo"] if cloud else COLOR["noctrl"], ms=4)
            means.append(v)
        ax.set(yticks=np.arange(len(group)), yticklabels=group.model.str.replace("_", " "),
               xlabel="Mean absolute error (Hz)")
        ax.invert_yaxis()
        panel(ax, LETTERS[i], regime.upper() if regime == "ou" else regime.title())
    limits = (0, max(max(ax.get_xlim()) for ax in axes.ravel()))
    for ax in axes.ravel():
        ax.set_xlim(*limits)
    text = (f"Mean absolute error estimates range from {min(means):.1f} to {max(means):.1f} Hz across the displayed cohorts. "
            "Hollow markers show the retained PPO directory labels. Some archived protocols have no seed-level replicates. "
            "Gaussian and Ornstein–Uhlenbeck conditions are shown separately. These are classical Lorentzian simulator results.")
    meta = Meta("stressed Gaussian and OU", unique_text(data.engine), unique_text(data.probe),
                unique_text(data.seed_count), describe_budgets(data.episodes_per_model) + " episodes per model")
    save(fig, footer, "classical_protocols", text, meta, SCRIPT,
         table_source("classical_verification"), "C11", "Classical MAE with archived seed points and drift-regime separation.")


def comparative():
    data = table("matched_protocol_comparisons")
    data = data.sort_values(["engine", "episodes", "probe", "evaluation_cell", "condition", "method"])
    retained = []
    for r in data.itertuples():
        points = paired_values(r.per_seed)
        vals = points or {"fixed": r.episode_pooled}
        for seed, value in vals.items():
            retained.append(dict(engine=r.engine, episodes=r.episodes, probe=r.probe,
                                 evaluation_cell=r.evaluation_cell, condition=r.condition, method=r.method,
                                 seed=seed, lock_pct=value*PP*PERTURB))
    long = pd.DataFrame(retained)
    f = write_table(long, "matched_comparison_points", SCRIPT, table_source("matched_protocol_comparisons"))
    hybrid = long[long.engine == "hybrid"]
    rb = long[long.evaluation_cell == "RB"]
    z1 = long[long.evaluation_cell == "UNLABELLED"]
    cohorts = [
        ("matched_comparisons", pd.concat([hybrid, rb[rb.condition == "nom"]]), "nominal transfer"),
        ("matched_comparisons_stressed", pd.concat([rb[rb.condition != "nom"], z1[z1.condition != "nom"]]), "stressed"),
        ("matched_comparisons_nominal_z1", z1[z1.condition == "nom"], "nominal archived Z1"),
    ]
    for stem, selection, title in cohorts:
        fig, axes, footer = figure("Matched comparison · " + title, 2, 2, 7.1)
        groups = list(selection.groupby(["engine", "episodes", "probe", "evaluation_cell"]))
        panel_text = []
        for i, ((engine, n, probe, cell), g) in enumerate(groups):
            ax = axes.ravel()[i]
            names = list(g.groupby("method").groups)
            for j, method in enumerate(names):
                vals = g[g.method == method]
                mean = vals.lock_pct.mean()
                key = method_key(method)
                if len(vals) > 1:
                    ax.scatter(vals.lock_pct, j+np.resize(np.linspace(-.18,.18,9),len(vals)),
                               facecolors="none", edgecolors=COLOR[key], s=9, lw=.55, alpha=.48)
                ax.plot(mean, j, color=COLOR[key], marker=MARKER[key], lw=0, ms=4)
            ax.set(xlim=(-3, PP+3), yticks=range(len(names)), yticklabels=[method_name(m) for m in names],
                   xlabel="Locked steps (%)")
            ax.invert_yaxis()
            title_cell = cell if cell != "UNLABELLED" else "Z1"
            panel(ax, LETTERS[i], f"{SHORT[probe]} {title_cell} · {engine}")
            panel_text.append(f"{probe} {title_cell} uses {n:,} episodes per cell and {g.condition.nunique()} condition labels")
        for ax in axes.ravel()[len(groups):]:
            ax.axis("off")
        text = ("Each panel keeps the same engine, probe, evaluation protocol and episode budget. Every method uses the "
                "archived matched labels within that panel. Hollow points are condition-by-seed values or fixed-controller "
                "condition values. Solid markers are method averages. "
                + ". ".join(panel_text) + ". "
                + f"The range of plotted values is {selection.lock_pct.min():.2f}% to {selection.lock_pct.max():.2f}%. "
                "Historical CLI metadata did not override the recorded engine.")
        seed_counts = (selection[selection.seed != "fixed"].groupby(["engine", "probe", "evaluation_cell", "method"]).seed.nunique())
        meta = Meta(title, unique_text(selection.engine), unique_text(selection.probe),
                    unique_text(seed_counts), describe_budgets(selection.episodes) + " episodes per cell")
        save(fig, footer, stem, text, meta, SCRIPT, [*table_source("matched_protocol_comparisons"), f],
             "C01; C02; C04; C05; C07", "Archived matched controller and PPO comparisons separated by engine, cohort and budget.")


JOBS = dict(ofat=ofat, transfer=transfer, sample=sample, stressed_gap=stressed_gap,
            classical=classical, comparative=comparative)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", nargs="*", choices=JOBS)
    args = parser.parse_args()
    working_dirs()
    for job in (args.jobs or JOBS):
        JOBS[job]()

