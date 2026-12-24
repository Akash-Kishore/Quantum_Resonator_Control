
"""Prespecified fixed-controller follow-up using a private frozen simulator copy."""
import ast
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd

from analysis import CODE, TABLES, PRIMARY, SEED, DRAWS, provenance, tab
from integrity import P, PAPER, GRID
from source_access import source
from publication import NOMINAL, style, frame
from run_all import ROOT, DATA, LOGS, TMP, Blocked, commit, load, now, replace, save, sha

TIER="PRESPECIFIED-FOLLOWUP"
RECEIPT=LOGS/"flank_plan_inputs.json"
SIM=CODE/"flank_simulator"
ARCHIVE=PAPER/"code/qstudy"
ARMS=("rabi","flank","dither")
SETTINGS=("S0","S1","S2")
SEED_CANDIDATE=2047864103
PILOT_N=50
MAIN_N=1000
REDUCED_N=500
MAX_ARM_SEC=20*60
EQUIVALENCE=1.0


def seen_seed_paths(seed_bases,driver):
    patterns=[str(base).encode("ascii") for base in seed_bases]
    checkpoint=TMP/"flank_seed_metadata_check.jsonl"
    prior={}
    if checkpoint.exists():
        import json
        with checkpoint.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    entry=json.loads(line)
                    prior[entry["path"]]=entry
                except json.JSONDecodeError:
                    continue
    roots=[P/"MiniProject_Sem4",PAPER,GRID]
    roots += sorted(x for x in P.iterdir() if x.is_dir() and
                    (x.name.startswith(("MiniProject_Sem4_","_LEGACY_MiniProject","_AUDIT_INDEPENDENT"))
                     or x.name=="PAPERFIX_FIGS"))
    files=[]
    excluded={".git","__pycache__","venv",".venv","site-packages","node_modules","db_new"}
    for root in roots:
        for directory,dirs,names in os.walk(root):
            dirs[:]=[x for x in dirs if not x.startswith(".git") and x not in excluded]
            files.extend(Path(directory,name) for name in names if
                         Path(name).suffix.lower() in {".json",".jsonl",".yaml",".yml",".csv"}
                         and any(x in str(directory).lower() for x in ("results","logs","config","working","data","tables")))
    def examine(path):
        stat=path.stat()
        identity=[stat.st_size,stat.st_mtime_ns,*seed_bases]
        before=prior.get(str(path))
        if before and before["identity"]==identity:
            return before
        resolved=source(path)
        found=False
        tail=b""
        with resolved.open("rb") as stream:
            while part:=stream.read(1024*1024):
                span=tail+part
                if any(number in span for number in patterns):
                    found=True
                    break
                tail=span[-32:]
        return dict(path=str(path),identity=identity,found=found)
    import json
    hits=[]
    count=0
    with checkpoint.open("a",encoding="utf-8") as stream:
        with ThreadPoolExecutor(max_workers=8) as workers:
            for i in range(0,len(files),500):
                rows=list(workers.map(examine,files[i:i+500]))
                stream.writelines(json.dumps(row)+"\n" for row in rows)
                stream.flush()
                hits.extend(row["path"] for row in rows if row["found"])
                count+=len(rows)
                driver.progress=f"Checked {count:,} saved metadata or table files for seed reuse"
    return count,hits


def plan(driver):
    nominal=load(source(NOMINAL))["nominal"]["rabi"]["cfg"]
    coverage=load(source(GRID/"data/coverage.json"))
    seen_grid=pd.read_csv(source(GRID/"data/runs.csv"))
    sigma=nominal["drift_sigma"]
    ro=nominal["e01"]
    assert ro==nominal["e10"]
    changes=[(sigma,ro),(2*sigma,ro),(sigma,.2)]
    labels={}
    for setting,(drift,readout) in zip(SETTINGS,changes):
        matches=seen_grid[(seen_grid.family=="joint")&(seen_grid.probe=="rabi")&(seen_grid.arm=="bayes")&
                          (seen_grid.drift_sigma==drift)&(seen_grid.e01==readout)&(seen_grid.e10==readout)]
        labels[setting]=dict(condition=matches.condition.unique().item(),drift_sigma=drift,e01=readout,e10=readout)
    existing=load(RECEIPT,{})
    planned=ROOT/"docs/FLANK_PLAN.md"
    old_digest=planned.with_suffix(".md.sha256")
    old_commit=planned.with_suffix(".md.commit")
    if (existing.get("settings")==labels and existing.get("cfg")==nominal
            and existing.get("widths")==coverage["widths_hz"] and existing.get("main_episodes")==MAIN_N
            and planned.is_file() and old_digest.is_file() and old_commit.is_file()
            and sha(planned)==old_digest.read_text(encoding="utf-8").split()[0]):
        return [planned,old_digest,old_commit,RECEIPT]
    seed=SEED_CANDIDATE
    counts,hits=seen_seed_paths((seed,seed+1),driver)
    if hits:
        seed-=200
        counts,hits=seen_seed_paths((seed,seed+1),driver)
    if hits:
        raise Blocked(f"Main or pilot seed literal found in prior metadata: {hits[:5]}")
    spec=dict(evidence_tier=TIER,settings=labels,cfg=nominal,widths=coverage["widths_hz"],
              pilot_seed_base=seed+1,main_seed_base=seed,metadata_files_checked=counts,
              pilot_episodes=PILOT_N,main_episodes=MAIN_N,pilot_arm_limit_s=MAX_ARM_SEC,
              reduced_episodes=REDUCED_N,arms=ARMS,paired_bootstrap_seed=SEED,
              paired_bootstrap_draws=DRAWS,primary_width_hz=PRIMARY,equivalence_pp=EQUIVALENCE)
    save(RECEIPT,spec)
    report=ROOT/"docs/FLANK_PLAN.md"
    lines=[
      "# Prespecified fixed-flank comparison","",f"**{TIER}.**",
      "",f"Compare centered Rabi, a single fixed flank at +{nominal['dither_delta']:g} Hz relative to the commanded frequency, "
      f"and two-point dither with the same nominal Bayesian tracker and {nominal['shots']:,} equal simulated shots per control step. "
      "Retain the frozen N0 grid, prior, hyperparameters, action limits, quantisation, and readout assumptions. "
      "Only the observation likelihood's probe response changes. In S2, the physical readout flips increase while the tracker keeps its nominal readout assumptions.",
      "", "| Setting | Drift σ (Hz) | Readout flip probability | Matched condition |", "| --- | ---: | ---: | --- |",
      *[f"| {s} | {labels[s]['drift_sigma']:g} | {labels[s]['e01']:g} | {labels[s]['condition']} |" for s in SETTINGS],
      "",f"Main seed base {seed} and pilot seed base {seed+1} had no exact digit-string match in {counts:,} saved metadata/table files scanned. "
      "Use the same evaluation seed base and indexed drift streams across arms and settings. Hold the three settings fixed.",
      "",f"Pilot {PILOT_N} episodes per arm on S0. Use {MAIN_N:,} main episodes per arm and setting unless a pilot extrapolation "
      f"exceeds {MAX_ARM_SEC//60} minutes per arm, in which case record the addendum before running {REDUCED_N} episodes. Exclude pilots from estimates.",
      "",f"Primary lock is the fraction of post-burn-in steps within ±{PRIMARY:,} Hz, inclusive. Secondary metrics are lock at "
      f"the other retained half-widths and mean absolute error. Use {DRAWS:,} paired episode resamples, seed {SEED}, shared "
      "across arms and settings. Report all arm contrasts by setting and with equal setting weights.",
      "",f"Use the pooled primary comparison for interpretation. Dither leads when the full interval exceeds +{EQUIVALENCE:g} pp. "
      f"The arms are practically equivalent when the interval lies inside ±{EQUIVALENCE:g} pp. The flank leads when the "
      f"full interval is below −{EQUIVALENCE:g} pp. Other outcomes are inconclusive.",
      "", "Use a private simulator copy. Test existing-probe bit parity, the flank measurement distribution with physical readout flips, "
      "posterior recovery on a known monotone branch, and nominal per-shot Fisher information equality before the pilot."
    ]
    replace(report,"\n".join(lines)+"\n")
    digest=report.with_suffix(".md.sha256")
    replace(digest,sha(report)+"  FLANK_PLAN.md\n")
    replace(CODE/"FLANK_PLAN.md",report.read_text(encoding="utf-8"))
    ref=commit("Prespecify fixed nominal Bayesian tracker flank follow-up",["flank.py","FLANK_PLAN.md"])
    receipt=report.with_suffix(".md.commit")
    replace(receipt,ref+"\n")
    return [report,digest,receipt,RECEIPT]


def write_simulator():
    SIM.mkdir(exist_ok=True)
    paths={}
    for file in ("qphysics.py","qphysics_ext.py","engines.py","envs.py","controllers.py"):
        original=source(ARCHIVE/file)
        content=original.read_text(encoding="utf-8-sig")
        if file=="envs.py":
            # BatchEnv stays independent of the unused, optional Gym training wrapper.
            content=content.replace("import gymnasium as gym\n","").split("\nclass QuantumCalibGym(",1)[0]
            replace(SIM/"frozen_envs.py",content)
            content=content.replace('("rabi", "rabi_legacy")','("rabi", "rabi_legacy", "flank")')
            old='cnt = self.engine.counts("rabi" if k == "rabi" else "rabi_legacy", delta,'
            new=('measurement_error = delta - float(c["dither_delta"]) if k == "flank" else delta\n'
                 '            cnt = self.engine.counts("rabi_legacy" if k == "rabi_legacy" else "rabi", measurement_error,')
            assert content.count(old)==1
            content=content.replace(old,new)
        elif file=="controllers.py":
            replace(SIM/"frozen_controllers.py",content)
            old='if probe == "rabi" or probe == "rabi_legacy":'
            assert content.count(old)==1
            content=content.replace(old,'if probe in ("rabi", "rabi_legacy", "flank"):')
            old='            p = qp.readout(qp.rabi_p(Dg, omega=ap["omega"]), ap["e01"], ap["e10"])'
            assert content.count(old)==1
            content=content.replace(old,'            error = Dg - ap["dither_delta"] if probe == "flank" else Dg\n'
                                         '            p = qp.readout(qp.rabi_p(error, omega=ap["omega"]), ap["e01"], ap["e10"])')
        dest=SIM/file
        replace(dest,content)
        paths[str(original)]=sha(original)
    return paths


def modules():
    if str(SIM) not in sys.path:
        sys.path.insert(0,str(SIM))
    for name in ("envs","controllers","qphysics","qphysics_ext","engines",
                 "frozen_envs","frozen_controllers"):
        module=sys.modules.get(name)
        if module is not None and SIM not in Path(module.__file__).parents:
            raise RuntimeError(f"Simulation import outside private copy: {module.__file__}")
    import envs
    import controllers
    import qphysics
    import frozen_envs
    import frozen_controllers
    return envs,controllers,qphysics,frozen_envs,frozen_controllers


def run_episodes(cfg,n,seed,*,archived=False):
    envs,c,qp,old_envs,old_c=modules()
    env_type,tracker_type=(old_envs,old_c) if archived else (envs,c)
    env=env_type.BatchEnv(cfg,n,seed)
    observation=env.reset()
    tracker=tracker_type.BayesTracker(env.cfg,assumed="nominal",env_view=env)
    errors=np.empty((env.T,n))
    commands=np.empty_like(errors)
    drift=np.empty_like(errors)
    counts=[np.array(env.counts)]
    for t in range(env.T):
        action=tracker.act(None)
        observation,_,_,info=env.step(action)
        errors[t]=info["e"]
        commands[t]=info["fc"]
        drift[t]=info["x"]
        counts.append(np.array(env.counts))
    assert np.isfinite(errors).all()
    return errors,commands,drift,np.stack(counts),tracker.assumed_params()


def test(driver):
    inputs=write_simulator()
    spec=load(RECEIPT)
    envs,c,qp,old_envs,old_c=modules()
    cfg=spec["cfg"]
    log=[]
    for attempt in range(1,4):
        try:
            checks={}
            checks["existing_probe_bit_parity"]=all(
                all(np.array_equal(a,b) for a,b in zip(
                    run_episodes(dict(cfg,probe=mode,horizon=24),4,spec["pilot_seed_base"])[:4],
                    run_episodes(dict(cfg,probe=mode,horizon=24),4,spec["pilot_seed_base"],archived=True)[:4]))
                for mode in ("rabi","rabi_legacy","dither","ramsey_iq"))
            test_cfg=dict(cfg,probe="flank",e01=.09,e10=.17)
            batch=envs.BatchEnv(test_cfg,4096,spec["pilot_seed_base"])
            batch.reset()
            planted=650.
            batch.x[:]=planted
            batch.fc[:]=0
            batch._measure()
            probability=float(qp.readout(qp.rabi_p(planted-cfg["dither_delta"],cfg["omega"]),.09,.17))
            measured=float(batch.counts.mean()/cfg["shots"])
            se=(probability*(1-probability)/(batch.B*cfg["shots"]))**.5
            checks["flank_readout_distribution"]=abs(measured-probability)<5*se
            toy=c.BayesTracker(dict(cfg,probe="flank",B=1))
            evidence=toy.assumed_params()
            toy.gb.predict=lambda posterior: posterior
            support=(toy.gb.g>=-1000)&(toy.gb.g<=1800)
            toy.post[:]=support/support.sum()
            known=700.
            p=float(qp.readout(qp.rabi_p(known-evidence["dither_delta"],evidence["omega"]),
                               evidence["e01"],evidence["e10"]))
            # Exact-count synthetic witness has high signal inside the prespecified monotone branch.
            mu,sd=toy.step_filter(np.array([round(cfg["shots"]*p)]),np.array([cfg["shots"]]),np.array([0.]),"flank")
            checks["posterior_recovers_monotone_detuning"]=abs(float(mu[0])-known)<=100
            fi=pd.read_csv(TABLES/"probe_information.csv").set_index("probe").information_per_shot_khz_inv_sq
            checks["flank_and_dither_local_information_equal"]=abs(fi.flank-fi.dither)<1e-12
            assert all(checks.values()),checks
        except Exception as error:
            import traceback
            log.append(dict(attempt=attempt,error_class=type(error).__name__,traceback=traceback.format_exc()))
        else:
            path=LOGS/"flank_unit_tests.json"
            save(path,dict(passed=True,attempt=attempt,tests={name:bool(result) for name,result in checks.items()},earlier_failures=log,
                           analytical_probability=probability,measured_probability=measured,probability_se=se,
                           planted_detuning_hz=known,recovered_hz=float(mu[0]),source_sha256=inputs))
            commit("Add fixed flank to a private frozen simulator copy",
                   ["flank.py",*(str(f.relative_to(CODE)) for f in SIM.glob("*.py"))])
            return [path]
    path=LOGS/"flank_unit_tests.json"
    save(path,dict(passed=False,attempts=log,source_sha256=inputs))
    raise Blocked("Phase B skipped after three failed simulator test attempts")


def setting_cfg(spec,setting,probe):
    overrides={k:v for k,v in spec["settings"][setting].items() if k!="condition"}
    return dict(spec["cfg"],probe=probe,**overrides)


def pilot(driver):
    spec=load(RECEIPT)
    times={}
    for probe in ARMS:
        start=time.perf_counter()
        run_episodes(setting_cfg(spec,"S0",probe),PILOT_N,spec["pilot_seed_base"])
        times[probe]=time.perf_counter()-start
    estimates={a:t*MAIN_N/PILOT_N for a,t in times.items()}
    n=REDUCED_N if max(estimates.values())>MAX_ARM_SEC else MAIN_N
    addendum=ROOT/"docs/FLANK_PLAN_ADDENDUM.md"
    replace(addendum,f"# Pilot runtime decision\n\n**{TIER}.** "
            f"The pilot-only runtime forecast was {max(estimates.values()):.1f} seconds for the slowest {MAIN_N:,}-episode arm. "
            f"The prespecified limit was {MAX_ARM_SEC:,} seconds. The main run uses {n:,} episodes per arm and setting. "
            "Pilot episodes were excluded from main analysis.\n")
    entry=LOGS/"flank_pilot.json"
    save(entry,dict(settings=["S0"],pilot_episodes=PILOT_N,pilot_arm_seconds=times,
                    estimated_main_arm_seconds=estimates,main_episodes=n,addendum_sha256=sha(addendum)))
    return [addendum,entry]


def evaluate(driver):
    spec=load(RECEIPT)
    pilot=load(LOGS/"flank_pilot.json")
    n=pilot["main_episodes"]
    DATA.mkdir(exist_ok=True)
    paths=[]
    manifest=[]
    for setting in SETTINGS:
        for probe in ARMS:
            cfg=setting_cfg(spec,setting,probe)
            path=DATA/f"{setting}_{probe}.npz"
            receipt=DATA/f"{setting}_{probe}.json"
            values=load(receipt,{})
            valid=(values.get("cfg")==cfg and values.get("episodes")==n and
                   values.get("plan_sha256")==sha(RECEIPT) and path.exists() and values.get("sha256")==sha(path))
            if not valid:
                driver.progress=f"Simulating fixed tracker {setting}/{probe}, {n:,} episodes"
                started=time.perf_counter()
                errors,commands,drift,_,assumed=run_episodes(cfg,n,spec["main_seed_base"])
                tmp=TMP/f"{setting}_{probe}.npz"
                np.savez_compressed(tmp,errors=errors,episode_index=np.arange(n,dtype=np.int64))
                tmp.replace(path)
                values=dict(setting=setting,probe=probe,cfg=cfg,assumed_params=assumed,
                            episodes=n,seed_base=spec["main_seed_base"],drift_stream_suffix=1,
                            drift_sha256=__import__("hashlib").sha256(drift.tobytes()).hexdigest(),
                            runtime_seconds=time.perf_counter()-started,sha256=sha(path),
                            plan_sha256=sha(RECEIPT),path=path.relative_to(ROOT).as_posix(),evidence_tier=TIER)
                save(receipt,values)
            paths.extend((path,receipt))
            manifest.append(values)
        group=[row["drift_sha256"] for row in manifest if row["setting"]==setting]
        assert len(set(group))==1,setting
    output=DATA/"MANIFEST.json"
    save(output,dict(evidence_tier=TIER,arms=manifest))
    return [*paths,output]


def analyze(driver):
    from matplotlib import pyplot as plt
    from datetime import datetime,timezone
    spec=load(RECEIPT)
    manifest=load(DATA/"MANIFEST.json")
    widths=spec["widths"]
    starts={}
    n=load(LOGS/"flank_pilot.json")["main_episodes"]
    burn=spec["cfg"]["burn_in"]
    indices=np.random.default_rng(SEED).integers(n,size=(DRAWS,n))
    weights=np.zeros((DRAWS,n),dtype=np.float64)
    np.add.at(weights,(np.arange(DRAWS)[:,None],indices),1/n)
    del indices
    for item in manifest["arms"]:
        path=ROOT/item["path"]
        assert sha(path)==item["sha256"]
        with np.load(path,allow_pickle=False) as store:
            assert np.array_equal(store["episode_index"],np.arange(n))
            error=np.abs(store["errors"][burn:])
            locks=np.column_stack([(error<=w).mean(axis=0)*100 for w in widths])
            starts[item["setting"],item["probe"]]=np.column_stack((locks,error.mean(axis=0)))
    for probe in ARMS:
        starts["equal_weight",probe]=np.mean([starts[s,probe] for s in SETTINGS],axis=0)
    contrasts={"dither_minus_flank":("dither","flank"),"dither_minus_centered":("dither","rabi"),
               "flank_minus_centered":("flank","rabi")}
    rows=[]
    for setting in (*SETTINGS,"equal_weight"):
        records={probe:starts[setting,probe] for probe in ARMS}
        records.update({term:records[plus]-records[minus] for term,(plus,minus) in contrasts.items()})
        for label,arr in records.items():
            boot=weights@arr
            low,high=np.quantile(boot,[.025,.975],axis=0)
            for i,width in enumerate([*widths,None]):
                rows.append(dict(setting=setting,arm_or_contrast=label,width_hz=width,episodes=n,
                                 metric="lock_pp" if width is not None else "mae_hz",
                                 point=arr[:,i].mean(),ci_low=low[i],ci_high=high[i]))
    output=tab(TABLES/"flank_followup.csv",rows,tier=TIER)
    df=pd.DataFrame(rows)
    primary=df[(df.setting=="equal_weight")&(df.arm_or_contrast=="dither_minus_flank")&
               (df.width_hz==PRIMARY)].iloc[0]
    if primary.ci_low>EQUIVALENCE:
        verdict="dither leads"
    elif primary.ci_high < -EQUIVALENCE:
        verdict="flank leads"
    elif primary.ci_low>=-EQUIVALENCE and primary.ci_high<=EQUIVALENCE:
        verdict="practically equivalent"
    else:
        verdict="inconclusive"
    result=LOGS/"flank_result.json"
    save(result,dict(verdict=verdict,episodes_per_arm_setting=n,primary=primary.to_dict()))
    colors,markers,sizes,font,dpi,_=style()
    figure,axes,footer=frame(1,3,sizes["double"],3.8,"Fixed Bayesian tracker by tolerance")
    for setting,ax in zip(SETTINGS,axes):
        for probe,ink,shape in zip(ARMS,("rabi","nominal","dither"),("o","^","s")):
            panel=df[(df.setting==setting)&(df.arm_or_contrast==probe)&(df.metric=="lock_pp")]
            y=panel.point.to_numpy()
            yerr=np.vstack([y-panel.ci_low.to_numpy(),panel.ci_high.to_numpy()-y])
            if np.min(yerr)<-1e-10:
                raise ValueError("An arm percentile interval excludes its mean by more than rounding tolerance")
            ax.errorbar(np.arange(len(widths)),y,yerr=np.maximum(yerr,0),
                        color=colors[ink],marker=shape,linestyle="none",capsize=2,label=probe)
        ax.set(ylim=(0,101),title=setting,xlabel="Lock half-width (kHz)",ylabel="Lock (%)",
               xticks=range(len(widths)),xticklabels=[f"{w/1000:g}" for w in widths])
    axes[0].legend()
    footer.text(0,.5,f"Post-burn-in lock · surrogate · centered Rabi, flank, dither · no model seeds · {spec['cfg']['shots']:,} shots per step",fontsize=font)
    pdf=ROOT/"figures/flank_followup.pdf"
    png=pdf.with_suffix(".png")
    epoch=datetime(2000,1,1,tzinfo=timezone.utc)
    figure.savefig(pdf,dpi=dpi,metadata={"CreationDate":epoch,"ModDate":epoch})
    figure.savefig(png,dpi=dpi)
    plt.close(figure)
    cap=ROOT/"captions/flank_followup.md"
    replace(cap,f"**{TIER}.** Post-burn-in lock for the nominal Bayesian tracker in the three "
            f"prespecified surrogate settings, with {n:,} paired episodes per arm and setting. The equal-weight "
            f"dither-minus-flank contrast at ±{PRIMARY:,} Hz was {primary.point:+.2f} pp "
            f"({primary.ci_low:+.2f} to {primary.ci_high:+.2f}, 95% percentile interval), classified as {verdict}. "
            "The finding applies to these settings and this tracker. The comparison supplies no explanation of PPO behavior or hardware performance.\n")
    return [result,*[file for path in (output,pdf,png,cap) for file in
              provenance(path,"flank.py:analyze",[DATA/"MANIFEST.json",RECEIPT])]]

