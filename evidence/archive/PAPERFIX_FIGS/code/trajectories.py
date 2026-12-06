"""Render archived frequency and signed controller-error trajectories."""
from pathlib import Path
import re

import numpy as np
import pandas as pd

from figstyle import COLOR, Meta, common_ylim, entity, figure, panel, save
from paperfix.raw import episodes
from paperfix.taxonomy import classify
from shared import HIST, LOCK, PAPER, PP, PERTURB, SPEC, read_json, unique_text, working_dirs, write_table

SCRIPT = Path(__file__).name
TRAJ = HIST / "results/traj_v3"
SUMMARY = TRAJ / "traj_summary_v3.csv"
EXAMPLES = PAPER / "figures/failure_taxonomy_examples.png.provenance.json"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NAMES = {"E1_zero_shot_RB":"E1 zero-shot", "E4_RB":"E4", "FTB_200000_RB":"FTB checkpoint",
         "Z1_dither_plain":"Plain dither PPO", "HillClimb_baseline_RB":"Hill climb"}


def load_trajectories():
    summary = pd.read_csv(SUMMARY)
    out, included = [], [SUMMARY]
    for row in summary.drop_duplicates(["model","model_seed"]).itertuples():
        suffix = "" if row.model_seed == "baseline" else "_s" + str(row.model_seed)
        path = TRAJ / f"{row.model}{suffix}_trajectories.npz"
        with episodes(path) as a:
            x, fc = a["x"], a["fc"]
            np.testing.assert_allclose(x - fc, a["e"], atol=1e-9, rtol=0)
        out.append(dict(model=row.model, seed=row.model_seed, engine="hybrid" if row.env.startswith("hybrid") else "surrogate",
                        probe="dither" if row.env == "dither" else "rabi", x=x, fc=fc, path=path))
        included.append(path)
    return out, included


def trajectory_panels(groups, probe, name):
    rule = SPEC["trajectory"]
    idx = rule["episode_index"]
    bins = [r for r in groups if r["probe"] == probe]
    fig, axes, footer = figure(
        "Archived transfer trajectories" if probe == "rabi" else "Archived dither trajectories",
        (len(bins)+1)//2, 2, 2.1 + 1.62*((len(bins)+1)//2),
    )
    results, y = [], []
    for i, (ax,r) in enumerate(zip(axes.ravel(), bins)):
        x, fc = r["x"][:,idx], r["fc"][:,idx]*PERTURB
        steps = np.arange(len(x))
        ax.fill_between(steps, x-LOCK, x+LOCK, color=COLOR["grid"], alpha=.83, label=f"±{LOCK:,} Hz around truth")
        ax.plot(steps,x,color=COLOR["truth"],ls="--",lw=.9,label="True frequency")
        arm = "ppo" if r["seed"] != "baseline" else "noctrl"
        ax.plot(steps,fc,color=COLOR[arm],lw=1,label="Controlled frequency")
        y.extend(np.r_[x-LOCK,x+LOCK,fc])
        label = NAMES[r["model"]]
        if r["seed"] != "baseline":
            label += f" · seed {r['seed']}"
        panel(ax, LETTERS[i], label)
        if i%2 == 0:
            ax.set_ylabel("Frequency offset (Hz)")
        ax.set_xlabel("Control step")
        ax.set_xlim(steps[0], steps[-1])
        post = np.abs((x-fc)[rule["burn_in"]:])
        results.append(PP * (post <= LOCK).mean())
    axes[0,0].legend(loc="upper right")
    for ax in axes.ravel()[len(bins):]:
        ax.set_axis_off()
    common_ylim(axes.ravel()[:len(bins)],y)
    limit_min, limit_max = min(y), max(y)
    meta = Meta("nominal archived validation", unique_text(r["engine"] for r in bins), probe,
                f"{len({r['seed'] for r in bins if r['seed'] != 'baseline'})} PPO labels",
                unique_text(r["x"].shape[1] for r in bins) + " retained episodes per model")
    cap = (
        f"Episode index {idx} was selected in every retained model file before inspecting its outcome. All saved steps are shown. "
        "Both frequencies use offsets from the same nominal carrier. The grey band moves with the true frequency. "
        f"After the recorded burn-in, archived episode lock ranges from {min(results):.2f}% to {max(results):.2f}%. "
        f"The shared frequency range includes the band and every trajectory from {limit_min:,.0f} to {limit_max:,.0f} Hz."
    )
    save(fig,footer,name,cap,meta,SCRIPT,[SUMMARY,*(r["path"] for r in bins)],"C06" if probe=="rabi" else "C02; C04",
         "Archived true and controlled frequency offsets with a moving lock band and a declared episode rule.")


def audit_failure_examples():
    source = read_json(EXAMPLES)
    paths = [Path(p) for p in source["inputs_sha256"] if p.endswith(".npz")]
    rules = SPEC["taxonomy"]
    target = {category:int(entry["episode_index"]) for category,entry in source["seeds"].items()}
    picked = {}
    summaries = []
    for path in paths:
        info = read_json(path.with_suffix(".json"))
        actual = info["cfg"]
        with episodes(path) as a:
            for category,index in target.items():
                prefix = f"fail_ep{index}_"
                if prefix+"x" not in a.files or prefix+"fc" not in a.files:
                    continue
                x,fc = (a[prefix+k] for k in ("x","fc"))
                error = x-fc
                if classify(error,rules) != category:
                    continue
                if category in picked:
                    raise ValueError(f"Ambiguous archived failure example for {category}")
                picked[category] = error
                summaries.append(dict(category=category, episode=index, source=str(path),
                                      probe=actual["probe"], engine=actual["engine"], budget=info["episodes"]))
    assert set(picked) == set(target), (picked.keys(), target.keys())
    fig, axes, footer = figure("Selected archived lock failures",len(picked),1,1.9*len(picked)+1.1)
    drawn = []
    for i,(ax, r) in enumerate(zip(axes.ravel(),summaries)):
        error = picked[r["category"]]*PERTURB
        color = COLOR[r["probe"]]
        ax.axhspan(-LOCK,LOCK,color=COLOR["grid"],alpha=.8)
        ax.axhline(0,color=COLOR["truth"],lw=.65,ls="--")
        step = np.arange(len(error))
        ax.plot(step,error,color=color,lw=1.15)
        ax.set(xlim=(0,step[-1]),ylabel="Controller error (Hz)",xlabel="Control step")
        panel(ax,LETTERS[i],r["category"].replace("_"," ").capitalize() + f" · episode {r['episode']}")
        drawn.extend(error)
    common_ylim(axes.ravel(),[*drawn,-LOCK,LOCK])
    df = pd.DataFrame(summaries)
    inputs=[EXAMPLES,*paths,*(p.with_suffix(".json") for p in paths)]
    write_table(df,"failure_example_selection",SCRIPT,inputs)
    meta=Meta("stressed selected failures",unique_text(df.engine),unique_text(df.probe),
              "fixed-controller traces",unique_text(df.budget)+" archived episodes per run")
    cap=(f"Each example uses the archived selection recorded in the original provenance. "
         f"Controller error is true minus controlled frequency. All steps are visible and the shading marks ±{LOCK:,} Hz. "
         f"The maximum absolute error among displayed traces is {np.max(np.abs(drawn)):,.0f} Hz. "
         "Selected examples illustrate categories. Their display frequencies do not estimate failure incidence.")
    save(fig,footer,"failure_examples",cap,meta,SCRIPT,inputs,"C16",
         "Descriptive selected failures with e = true minus controlled frequency and complete displayed traces.")


def main():
    working_dirs()
    data, sources = load_trajectories()
    trajectory_panels(data, "rabi", "trajectory_transfer")
    trajectory_panels(data, "dither", "trajectory_dither")
    spec = SPEC["trajectory"]
    n, burn = spec["n_descriptive_episodes"], spec["burn_in"]
    entries = []
    for r in data:
        if r["probe"] != "rabi":
            continue
        errors=np.abs(r["x"][burn:,:n]-r["fc"][burn:,:n]*PERTURB)
        for ep in range(n):
            entries.append(dict(model=r["model"], seed=r["seed"], engine=r["engine"], probe=r["probe"], episode=ep,
                                mae_hz=errors[:,ep].mean(), lock_fraction=np.mean(errors[:,ep] <= LOCK)))
    write_table(pd.DataFrame(entries),"trajectory_window_summary",SCRIPT,sources)
    audit_failure_examples()


if __name__ == "__main__":
    main()

