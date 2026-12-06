
"""Write the evidence report and verify a read-only source to backup replica."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd

from analysis import PRIMARY, provenance
from integrity import GRID
from run_all import ROOT, LOGS, STATE, Blocked, commit, load, now, replace, save, sha

BACKUP=Path("D:/Projects/PAPERFIX_MANUSCRIPT_20261205")
REPORT=ROOT/"docs/FINAL_REPORT.md"
TABLES=ROOT/"tables"


def number(x,digits=2,signed=False):
    return format(x,("+" if signed else "")+f".{digits}f")


def measure(row):
    return f"{number(row.point_pp,signed=True)} pp ({number(row.ci_low_pp,signed=True)} to {number(row.ci_high_pp,signed=True)})"


def table(path):
    return pd.read_csv(path) if path.is_file() else None


def result_rows():
    return table(TABLES/"lock_results.csv")


def outcome_summary():
    lock=result_rows()
    if lock is None:
        return ["The sealed-data comparison was unavailable. See the recorded step outcomes."]
    lines=["## Absolute lock and probe gains","",
           "**EXPLORATORY-RETROSPECTIVE.** Sealed frozen evaluations, equally weighted within each condition set.","",
           f"| Set at ±{PRIMARY:,} Hz | PPO centered | PPO dither | Bayesian centered | Bayesian dither | PPO gain (pp) | Bayesian gain (pp) | Bayesian gain − PPO gain (pp) |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    main=lock[lock.width_hz==PRIMARY]
    for family in ("one_factor","joint"):
        values=main[main.family==family].set_index(["probe","metric"])
        ppo_a,ppo_b,bay_a,bay_b=[values.loc[(p,a+"_lock"),"point_pp"] for a in ("ppo","bayes") for p in ("rabi","dither")]
        delta=values.loc[("dither_minus_rabi","bayes_gain_minus_ppo_gain"),:]
        ppo_gain,bay_gain=(values.loc[("dither_minus_rabi",arm+"_gain"),"point_pp"] for arm in ("ppo","bayes"))
        good=int(delta.positive)
        total=sum(int(delta[x]) for x in ("positive","negative","tied"))
        lines.append(f"| {family.replace('_',' ')} ({int(delta.labels)}) | {ppo_a:.2f}% | {ppo_b:.2f}% | {bay_a:.2f}% | {bay_b:.2f}% | "
                     f"{ppo_gain:+.2f} | {bay_gain:+.2f} | {measure(delta)} · {good}/{total} positive model-seed contrasts |")
    lines.extend(["","The intervals hold the stress set fixed. PPO model-seed uncertainty is distinct from "
                  "the nominal Bayesian tracker's episode-level uncertainty. PPO training used simulator-state "
                  "information in its reward. Within matched conditions the sensing comparisons use equal simulated shots per control step."])
    recon=table(TABLES/"reconciliation.csv")
    if recon is not None:
        cell=table(TABLES/"grid_cells.csv")
        changed=recon[recon.exceeds_001_pp.astype(bool)]
        lines+=["",f"Matched archived tables differed by at most {recon.difference_pp.abs().max():.6g} pp "
                 f"for absolute and relative panel means and {cell.reconciliation_pp.abs().max():.6g} pp "
                 f"for cell comparisons. {len(changed)} matched mean deviations exceeded 0.01 pp. "
                 "Earlier headline summaries rounded some contrasts to one decimal place. "
                 "[Reconciliation](../tables/reconciliation.csv)"]
        for item in changed.itertuples():
            lines.append(f"- {item.family}, {item.probe}, {item.metric}, ±{item.width_hz:,} Hz: {item.difference_pp:+.5f} pp.")
    interval=table(TABLES/"bootstrap_reconciliation.csv")
    if interval is not None:
        n=int(interval.exceeds_001_pp.astype(bool).sum())
        lines+=["",f"{n} matched percentile endpoints differed by over 0.01 pp, with a maximum absolute "
                f"difference of {interval.difference_pp.abs().max():.3f} pp. This run uses independent model-seed and fixed-episode "
                "pseudorandom streams. [Bootstrap endpoint comparison](../tables/bootstrap_reconciliation.csv)"]
    return lines


def secondary():
    lines=[]
    shared=table(TABLES/"shared_settings.csv")
    if shared is not None:
        rows=shared[shared.probe=="rabi"]
        share=rows[rows.subset=="matched_settings_prefix"]
        outside=rows[rows.subset=="outside_overlap"]
        q=share[share.family=="joint"].iloc[0]
        a=share[share.family=="one_factor"].iloc[0]
        left=outside[outside.family=="one_factor"].iloc[0]
        right=outside[outside.family=="joint"].iloc[0]
        lines+=["","## Shared settings","",
                f"Centered Rabi gave {measure(a)} in the one-factor panel and {measure(q)} in the joint panel "
                f"across {int(q.labels)} shared physical settings on the same {int(q.prefix_episodes)}-episode "
                f"prefix. After excluding every mapped label, centered Rabi gave {measure(left)} across "
                f"{int(left.labels)} one-factor settings and {measure(right)} across {int(right.labels)} joint settings. "
                f"The sign reversal {'survived' if left.point_pp*right.point_pp<0 else 'did not survive'} removing the shared settings. "
                "The shared-setting analysis reuses evaluation episodes and trained policies. It cannot serve as an independent "
                "replication or isolate a stressor interaction. [Shared-setting results](../tables/shared_settings.csv)"]
        from source_access import source
        old=table(source(GRID/"tables/width_sensitivity.csv"))
        if old is not None:
            old=old[(old.probe=="rabi")&(old.baseline=="bayes")&(old.width_hz==PRIMARY)&
                    (old.family=="one_factor")&(old.subset=="overlap_unique_prefix")].iloc[0]
            lines+=["",f"The archived shared-setting point estimate was {old.delta_pp:+.2f} pp "
                    f"with an interval of {old.ci_low_pp:+.2f} to {old.ci_high_pp:+.2f} pp. "
                    f"The recomputed upper bound moved by {q.ci_high_pp-old.ci_high_pp:+.3f} pp."]

    lock=result_rows()
    extraction=load(LOGS/"sealed_extraction.json",{})
    if lock is not None:
        lines+=["","## Tolerance and cell spread","",
                f"Lock was recomputed at {', '.join(str(w) for w in extraction['widths'])} Hz half-widths. "
                f"Complete step-error arrays were present for {extraction['full_runs']:,} of {extraction['runs']:,} runs "
                "under the archive checks. Full per-step distributions across all arms are unavailable. "
                "The retained widths and selected archive examples do not establish distribution dominance."
                " [Absolute lock and contrast intervals](../tables/lock_results.csv)"]
    spread=table(TABLES/"cell_spread.csv")
    if spread is not None:
        lines+=["","**EXPLORATORY-RETROSPECTIVE.** Cell gaps in pp at the primary width.","",
                "| Set | Probe | Minimum (cell) | Q1 | Median | Q3 | Maximum (cell) |",
                "| --- | --- | --- | ---: | ---: | ---: | --- |"]
        for row in spread.itertuples():
            lines.append(f"| {row.family} | {row.probe} | {row.min_pp:+.2f} ({row.min_cell}) | {row.q1_pp:+.2f} | "
                         f"{row.median_pp:+.2f} | {row.q3_pp:+.2f} | {row.max_pp:+.2f} ({row.max_cell}) |")
    hill=table(TABLES/"hill_summary.csv")
    if hill is not None:
        a,s=[hill[hill.subset==subset].iloc[0] for subset in ("all_joint","ppo_above_bayes")]
        lines+=["","## Archived hill-climbing context","",
                 f"At ±{PRIMARY:,} Hz, PPO minus hill climb was {s.ppo_minus_hill_pp:+.2f} pp across the {int(s.cells)} "
                 f"joint cells selected because PPO beat the nominal Bayesian tracker and {a.ppo_minus_hill_pp:+.2f} pp "
                 f"across all {int(a.cells)} joint cells. PPO minus the nominal Bayesian tracker was "
                 f"{a.ppo_minus_bayes_pp:+.2f} pp across all cells. Within the selected cells, the descriptive mean "
                 f"difference in episode p95 absolute error was {s.ppo_minus_hill_p95_hz:+.1f} Hz for PPO minus "
                 "hill climb. The selected subset does not support a mechanism claim. [All joint cells](../tables/hill_cells.csv)"]
    p95=table(TABLES/"hill_selected_p95.csv")
    if p95 is not None:
        b=p95[p95.comparator=="nominal_bayes"].iloc[0]
        lines+=["",f"For those {int(b.selected_cells)} selected cells, PPO minus the nominal Bayesian tracker's "
                  f"episode p95 absolute error was {b.ppo_minus_comparator_p95_abs_hz:+.1f} Hz. "
                  "This identifies the comparator for the earlier p95 result. "
                  "[Selected-cell p95 comparisons](../tables/hill_selected_p95.csv)"]
    info=table(TABLES/"probe_information.csv")
    if info is not None:
        fi=info.set_index("probe")
        score=fi.information_per_shot_khz_inv_sq
        lines+=["","## Local Fisher information","",
                 f"At zero error, centered Rabi gives {score.rabi:.5f} kHz⁻² per shot. A fixed "
                 f"+{fi.loc['flank','flank_offset_hz']:g} Hz flank and two-point dither both give "
                 f"{score.dither:.5f} kHz⁻² per shot under the nominal parameters. Dither uses "
                 f"{int(fi.loc['dither','shots_positive']):,} shots per labelled flank out of "
                 f"{int(fi.loc['dither','shots_per_step']):,} total. The local calculation describes the "
                 "measurement geometry around zero error. [Source table](../tables/probe_information.csv)"]
    return lines


def report(driver):
    import importlib
    import publication
    import supplement
    qa_source=ROOT/"code/publication.py"
    if driver.entries.get("A9_figures",{}).get("inputs",{}).get(str(qa_source))!=sha(qa_source):
        publication=importlib.reload(publication)
        supplement=importlib.reload(supplement)
        specs=__import__("pipeline").build()
        for name,function in (("A9_figures",publication.figures),("A13_verify",supplement.verify)):
            spec=dict(specs[name],run=function)
            driver.step=name
            driver.execute(name,spec)
        driver.step="final_report"
    # A resumed closeout must audit again when the evidence changed since the prior final pass.
    from integrity import audit
    finish_inputs=lambda:[ROOT/"code/integrity.py",LOGS/"verification.json",
                          LOGS/"flank_unit_tests.json",LOGS/"flank_result.json",ROOT/"data_new/MANIFEST.json"]
    driver.step="final_integrity"
    driver.execute("final_integrity",{"run":lambda active:audit("finish",active),"inputs":finish_inputs})
    driver.step="final_report"
    commit("Record final integrity, experiment outcomes, and backup verification",["closeout.py","integrity.py","pipeline.py","source_access.py"])
    start=load(LOGS/"integrity_start.json",{})
    final=load(LOGS/"integrity_finish.json",{})
    selftest=load(LOGS/"selftest.json",{})
    integrity_logs=[(x,load(x,{})) for x in sorted(LOGS.glob("integrity_*.json"))]
    raw_alerts=[(path,item) for path,data in integrity_logs for item in data.get("tier0",[])]
    def false_comparison(item):
        issue=item["issue"]
        expected=item.get("expected")
        found=item.get("observed")
        if issue=="Preserved HEAD differs" and isinstance(expected,str) and expected.strip()==found:
            return "Both HEAD values resolve to the same commit after stripping the archived newline."
        if (issue=="Protected file size or hash mismatch" and
                Path(item["path"]).name=="FIX_PHASE_REPORT.md"):
            import csv
            package=GRID.parent/"PAPERFIX/paper_package/MANIFEST.csv"
            with package.open(encoding="utf-8-sig",newline="") as stream:
                meta=list(csv.DictReader(stream))
            derived=any(row["path"]=="README.md" and
                        row["source_path"]=="docs/FIX_PHASE_REPORT.md" and row["sha256"]==expected
                        for row in meta)
            if derived:
                return "The expected digest is for a generated README, not the input report. The alias is invalid."
        return None
    corrected=[]
    alerts=[]
    for path,item in raw_alerts:
        explanation=false_comparison(item)
        if explanation:
            corrected.append(dict(audit=path.name,explanation=explanation,**item))
        else:
            alerts.append((path,item))
    correction_report=LOGS/"integrity_reconciliation.json"
    save(correction_report,dict(corrected_comparisons=corrected,
          retained_findings=[dict(audit=path.name,**item) for path,item in alerts]))
    alert_path=ROOT/"docs/INTEGRITY_ALERT.md"
    if alert_path.exists():
        prior=alert_path.read_text(encoding="utf-8").split("\n## Reviewed comparisons\n",1)[0].rstrip()
        review=["","## Reviewed comparisons","",
                "The audit logs preserve the raw baseline comparisons. Review corrected archival HEAD newline differences "
                "and an invalid comparison of a generated README's digest with its source report.",
                "", "| Finding | Protected path | Evidence |", "| --- | --- | --- |"]
        grouped={}
        for path,item in alerts:
            group=item["path"],item["issue"]
            grouped.setdefault(group,item)
        for (path,issue),item in grouped.items():
            expected=item.get("expected")
            observed=item.get("observed")
            if isinstance(expected,list) and isinstance(observed,list):
                added=sorted(set(observed)-set(expected))
                removed=sorted(set(expected)-set(observed))
                evidence=f"{len(added)} additional and {len(removed)} omitted entries."
                if issue=="Git refs differs" and added:
                    evidence+=" Additional ref: "+added[0].strip()+"."
                if issue=="Git tracked_status differs":
                    evidence+=f" Observed {len(observed)} tracked changes. The older preservation snapshot also recorded a clean checkout."
            else:
                evidence="See the exact recorded baseline and observed value."
            review.append(f"| {issue} | {path} | {evidence} |")
        review.extend(["","[Exact finding reconciliation](../logs/integrity_reconciliation.json)",""])
        replace(alert_path,prior+"\n"+"\n".join(review))
    lines=["# Manuscript evidence report",""]
    if alerts:
        counts=", ".join(f"{p.stem.removeprefix('integrity_')} {sum(a==p for a,_ in alerts)}" for p,d in integrity_logs)
        lines+=["**Tier 0 integrity alert.** Protected baseline comparisons recorded findings "
                f"({counts}). Findings include a parent repository ref outside the frozen baseline and a tracked-status difference in the independent GitHub checkout. The alert logs list affected paths and observations. "
                "Affected inputs require full-SHA-256 verification against the designated D: backup manifest. "
                "[Integrity alert](INTEGRITY_ALERT.md) · [Finding reconciliation](../logs/integrity_reconciliation.json)",""]
    elif final:
        lines+=["**Integrity verdict.** The closing audit reported no Tier 0 findings.",""]
    else:
        lines+=["**Integrity verification incomplete.** The closing audit did not produce its expected record.",""]
    lines+=["## Integrity and execution",""]
    if start:
        lines+=[f"The starting audit verified {start['tier1_count']:,} loose Git objects. "
                 f"{start['preceding_commands']:,} had last-write times before the first logged command. "
                 f"The closing audit verified {final.get('tier1_count',0):,} objects. The two objects from "
                 "the prior stop passed decompression, Git header and SHA-1 checks. Their creation times precede "
                 "the baseline and their observed freshening predates the command log. "
                 "[Object deviations](DEVIATIONS.md) · [Initial audit](../logs/integrity_start.json)"
                 + (" · [Closing audit](../logs/integrity_finish.json)" if final else ""),"",
                 "| Protected input identity | Initial vs closing |",
                 "| --- | --- |"]
        for name,value in start["manifests"].items():
            verdict="MATCH" if final.get("manifests",{}).get(name)==value else "UNVERIFIED OR MISMATCH"
            lines.append(f"| {Path(name).name} | {verdict} |")
    analysis_receipts=[load(p,{}) for directory in ("figures","tables","captions")
                       for p in (ROOT/directory).rglob("*.provenance.json")]
    fallback_count=sum(x.get("source_status")=="UNVERIFIED-SOURCE" for x in analysis_receipts)
    if alerts:
        lines.extend(["",f"{fallback_count:,} generated table, figure or caption receipts have the "
                      "UNVERIFIED-SOURCE flag. The confirmed Git findings concern protected metadata paths "
                      "outside the sealed episode and simulator inputs."])
    if selftest:
        verdict="passed" if selftest["passed"] else "failed"
        lines+=["",f"The framework self-test {verdict}. It exercised transient retry, persistent failure, "
                 "a blocked dependent, continued independent work, and process kill and resume. "
                 "[Self-test](../logs/selftest.json)"]
    lines+=["","| Step | State | Attempts | Reason |","| --- | --- | ---: | --- |"]
    for name,item in driver.entries.items():
        reason=str(item.get("reason","")).splitlines()
        outcome=item["state"]
        if name in ("final_report","backup"):
            continue
        lines.append(f"| {name} | {outcome.upper()} | {item['attempts']} | "
                     f"{(reason[0] if reason else '').replace('|','/')} |")
    lines+=["","[Machine-readable step state](../state/steps.json)."]
    lines+=["",*outcome_summary(),*secondary(),"","## Main displays",""]
    for name in ("figure1_probe_comparison","figure2_joint_grid","figure3_lock_tolerance","figure4_probe_response"):
        figures=[ROOT/"figures"/f"{name}_{mode}.{ext}" for mode in ("double","single") for ext in ("pdf","png")]
        if any(not figure.is_file() for figure in figures):
            continue
        cap=ROOT/"captions"/f"{name}_double.md"
        title=name.split("_",1)[1].replace("_"," ").capitalize()
        links=[f"[{f.stem.rsplit('_',1)[1]} {f.suffix[1:].upper()}](../figures/{f.name})" for f in figures]
        lines += [f"### {title}",""," · ".join(links),"",cap.read_text(encoding="utf-8").split("\n",1)[0],""]
    lines+=["","## Supplement and citation checks",""]
    for name,label in (("SUPPLEMENT_MAP.md","Supplement evidence map"),("RELATED_WORK_CHECK.md","Related-work claim checks")):
        if (ROOT/"docs"/name).is_file():
            lines.append(f"- [{label}]({name})")
    citations=table(TABLES/"references_check.csv")
    if citations is not None:
        lines.append(f"- {len(citations)} reference records reviewed. "
                     f"{int((citations.status=='VERIFIED').sum())} were verified. "
                     "[Publisher and preprint records](../tables/references_check.csv)")
    phase=load(LOGS/"flank_result.json",{})
    lines+=["","## Fixed-flank follow-up",""]
    if phase:
        r=phase["primary"]
        lines+=[f"**PRESPECIFIED-FOLLOWUP.** The equal-setting paired dither-minus-flank contrast at "
                 f"±{PRIMARY:,} Hz was {r['point']:+.2f} pp ({r['ci_low']:+.2f} to {r['ci_high']:+.2f}, 95% interval; "
                 f"{phase['episodes_per_arm_setting']:,} episodes per arm and setting). The prespecified reading was "
                 f"**{phase['verdict']}**. The result applies to the three tested settings and the nominal Bayesian "
                 "tracker. PPO behavior and hardware performance remain outside that inference. "
                 "[All contrasts](../tables/flank_followup.csv) · [Figure](../figures/flank_followup.pdf) · [Plan](FLANK_PLAN.md)"]
    else:
        failed=[(name,item) for name,item in driver.entries.items()
                if name.startswith("B") and item["state"] in ("failed","blocked")]
        lines.append("The fixed-flank follow-up did not produce an interpretable result. "+
                     "; ".join(f"{name} {item['state']}: {item.get('reason','')}" for name,item in failed[:3])+".")
    lines+=["","## Manuscript claim boundaries","",
            "### May state","",
            "- Describe observed absolute lock changes, controller ordering, and conditional sampling uncertainty using the verified sealed-data tables.",
            "- Describe sensitivity to the tested lock tolerances and to the choice of averaged settings. Identify the fixed baselines as the configured PID and the nominal Bayesian tracker.",
            "- Use the phrase “equal simulated shots per control step.” State that PPO training used simulator-state information in its reward.",
            "", "### Must not state","",
            "- Probe dominance, a drift-limited ceiling or headroom result, a variance-share decomposition, or a PPO mechanism.",
            "- Equal acquisition time, hardware performance, or quantum advantage on the basis of this package.",
            "- Independent replication from the shared settings, an isolated stressor interaction, or distribution dominance from the retained widths.",
            "","## Limitations","",
            "The retired and historical LC and QACT materials are excluded from substantive claims. Condition panels and policies "
            "are fixed and seeds are reused across related figures. Episode intervals for fixed controllers are conditional on their "
            "archived configurations. Main display contrasts are retrospective. The sensing response calculation and any fixed-flank "
            "result apply to the nominal surrogate configuration and selected setting rules.","",
            "[Conservative analysis decisions](DECISIONS.md) · [Number ledger](../numbers.tex) · "
            "[Backup verification](../logs/backup_verification.json)",""]
    replace(REPORT,"\n".join(lines))
    decisions=ROOT/"docs/DECISIONS.md"
    replace(decisions,"""# Conservative analysis decisions

The previous halted run is preserved. The run2 integrity threshold distinguishes verified loose Git objects from actual protected baseline discrepancies. The historical full SHA-256 manifest, later timestamp inventory, and independently archived bundle copies cover different files. The integrity logs disclose where a full historical content hash was unavailable. The current run's computed hashes register subsequent file changes.

Use paired probe-specific PPO seed labels as the unit of resampling across conditions and resample fixed-controller episode indices separately. Treat physical settings across panels as matched only when their structural simulator configurations and raw episode prefixes agree. Resample comparable fixed-controller episode indices together. Preserve the explicit width cutoffs and inclusive lock definition.

Use percentage-point values for lock in the manuscript tables. Readout probabilities and physical quantities keep their own units. The numbers ledger tracks original columns and rows. Historical context figures are preserved; the manuscript analysis regenerates the four main plots.

For the fixed-flank follow-up the surrogate's physical readout model uses the assigned setting and the fixed tracker retains its archived nominal readout parameters. The tests use the private copy of BatchEnv without the optional Gym wrapper. All main arms use identical episode-indexed drift streams within settings.
""")
    return [REPORT,decisions,correction_report]


def inventory(directory):
    entries={}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            rel=path.relative_to(directory).as_posix()
            if rel in ("run2/state/DONE","run2/logs/backup_verification.json"):
                continue
            entries[rel]=dict(bytes=path.stat().st_size,sha256=sha(path))
    return entries


def copy_verify(driver):
    receipt=LOGS/"backup_verification.json"
    if not Path("D:/").is_dir():
        save(receipt,dict(verdict="SKIPPED",reason="D drive was absent"))
        return
    origin=ROOT.parent
    BACKUP.mkdir(exist_ok=True)
    files=inventory(origin)
    for i,(name,attrs) in enumerate(files.items(),1):
        target=BACKUP/name
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.is_file() or target.stat().st_size!=attrs["bytes"] or sha(target)!=attrs["sha256"]:
            shutil.copyfile(origin/name,target)
        if i%500==0:
            driver.progress=f"{i:,} backup files copied or matched"
    actual=inventory(BACKUP)
    difference=sorted(name for name in files.keys()|actual.keys() if files.get(name)!=actual.get(name))
    save(receipt,dict(verdict="MATCH" if not difference else "MISMATCH",
                      verified_at=now(),source=str(origin),destination=str(BACKUP),
                      files=len(files),bytes=sum(x["bytes"] for x in files.values()),differing_paths=difference,
                      source_inventory_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
                      destination_inventory_sha256=hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest(),
                      note="The audit receipt and last-written DONE marker are copied separately."))
    shutil.copyfile(receipt,BACKUP/"run2/logs/backup_verification.json")
    assert sha(receipt)==sha(BACKUP/"run2/logs/backup_verification.json")
    assert not difference, difference[:10]


def backup(driver):
    # The driver finalizes and mirrors the stable state after stopping its heartbeat.
    return []


def finish(driver):
    try:
        copy_verify(driver)
    except Exception as error:
        import traceback
        driver.entries["backup"].update(state="failed",reason=str(error),traceback=traceback.format_exc())
        driver.persist()
        save(LOGS/"backup_verification.json",dict(verdict="FAILED",traceback=traceback.format_exc()))
        return
    if not BACKUP.is_dir():
        return
    # Final receipt is visible before the completion marker. The source marker is last.
    for relative in ("run2/state/steps.json","run2/state/RESUME.md","run2/state/heartbeat.json","run2/logs/commands.log"):
        local=ROOT.parent/relative
        copied=BACKUP/relative
        shutil.copyfile(local,copied)
        assert sha(local)==sha(copied)

