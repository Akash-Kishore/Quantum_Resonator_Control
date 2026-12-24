
"""Map supplemental evidence, build the number ledger, and run artifact verification."""
import ast
import csv
from pathlib import Path
import re
import shutil

import pandas as pd

from analysis import CODE, TABLES, PRIMARY, SEED, DRAWS, analyze_tables, provenance, tab
from integrity import FIGS, GRID, PAPER
from source_access import source
from publication import PE, LIMIT, draw, physics_tables
from run_all import ROOT, LOGS, TMP, Blocked, commit, load, replace, save, sha

FROZEN = "FROZEN-PREREGISTERED"
EXP = "EXPLORATORY-RETROSPECTIVE"
SUPPLEMENT = (
    ("Ramsey IQ", EXP, ("grid:width_sensitivity","grid:grid_cells_all"), (),
     "Saved comparisons for the retained common and full applicable Ramsey IQ labels."),
    ("Transfer", FROZEN, ("T3_Z2A_transfer","T4_transfer_matrix"), ("transfer_matrix",),
     "Saved transfer observations for matched training and evaluation settings."),
    ("Gradient 2×2", FROZEN, ("tier2_B_2x2","tier2_B_factorial"), ("gradient_interaction",),
     "Archived factorial contrasts for the gradient experiment."),
    ("V3 alignment", FROZEN, ("final_C_V3_per_seed","fig:v3_identity_controls"), ("v3_alignment",),
     "Alignment and identity-control results for the V3 comparison."),
    ("Retraining", FROZEN, ("tier2_D_paired","final_D_checkpoint_selection"), ("advancing_retraining",),
     "Saved retraining and frozen-policy comparisons with checkpoint selection."),
    ("Failure taxonomy", EXP, ("taxonomy_totals","taxonomy_by_config"), ("failure_examples",),
     "Descriptive categories and examples from the saved failures."),
    ("Aer agreement detail", FROZEN, ("tier2_A1_fidelity","tier2_A2_paired","tier2_A2_conditional_episode_intervals"),
     ("a1_implementation","a2_implementation"), "Matched observations of agreement between the two simulators."),
    ("LC history", EXP, (), (), "Historical and non-reproducible. Excluded from support for manuscript claims."),
    ("QACT", EXP, (), (), "Historical and non-reproducible. Excluded from support for manuscript claims."),
)


def table_source(label):
    if ":" not in label:
        return PAPER/"tables"/(label+".csv")
    key,name=label.split(":")
    return {"grid":GRID,"fig":FIGS}[key]/"tables"/(name+".csv")


def run(driver):
    commit("Map supplemental evidence and validate manuscript macro sources",["supplement.py"])
    tables=TABLES/"supplement"
    figs=ROOT/"figures/supplement"
    tables.mkdir(exist_ok=True)
    figs.mkdir(exist_ok=True)
    rows=["# Supplement map","","| Item | Evidence tier | Tables | Figures | Summary |",
          "| --- | --- | --- | --- | --- |"]
    from hill_secondary import run as hill_detail
    outputs=hill_detail()
    inventory=[]
    for label,tier,tab_names,fig_names,note in SUPPLEMENT:
        table_links,figure_links=[],[]
        paths=[table_source(n) for n in tab_names]+[FIGS/"figures"/(n+".pdf") for n in fig_names]
        for path in paths:
            try:
                resolved=source(path)
                if not resolved.is_file():
                    raise Blocked(f"Missing supplement source {path}")
                if path.suffix==".csv":
                    data=pd.read_csv(resolved,low_memory=False)
                    filename=path.name
                    if label=="Ramsey IQ":
                        data=data.loc[data.probe=="ramsey_iq"].copy()
                        filename="ramsey_iq_"+filename
                    # Explicit lock probabilities are expressed in percentage points in the manuscript.
                    lock_columns={column:column+"_pp" for column in ("ppo_lock","baseline_lock","bayes_lock")
                                  if column in data}
                    lock_columns.update({column:column.removesuffix("_fraction")+"_pp"
                                         for column in data if column.endswith("lock_fraction")})
                    if path.stem=="T4_transfer_matrix":
                        lock_columns.update({key:key+"_pp" for key in ("best_seed_mean","seed_mean","seed_sd",
                            "seed_ci_low","seed_ci_high","episode_pooled") if key in data})
                    if path.stem in {"tier2_D_paired","tier2_A2_paired","tier2_A2_conditional_episode_intervals"}:
                        lock_columns.update({key:key+"_pp" for key in ("delta","ci_low","ci_high") if key in data})
                    for old_label,new_label in lock_columns.items():
                        if old_label in data:
                            data[new_label]=100*pd.to_numeric(data.pop(old_label),errors="raise")
                    target=tab(tables/filename,data,tier=tier)
                    table_links.append(f"[{filename}](../tables/supplement/{filename})")
                else:
                    target=figs/path.name
                    shutil.copyfile(resolved,target)
                    caption=ROOT/"captions"/("supplement_"+target.stem+".md")
                    replace(caption,f"**{tier}.** {note}\n")
                    outputs+=provenance(caption,"supplement.py:run",[path])
                    figure_links.append(f"[{target.name}](../figures/supplement/{target.name})")
                outputs+=provenance(target,"supplement.py:run",[path])
                status="included"
                output=target.relative_to(ROOT).as_posix()
            except Blocked as error:
                status=str(error)
                output=""
            inventory.append(dict(item=label,evidence_tier=tier,source=str(path),status=status,destination=output))
        rows.append(f"| {label} | {tier} | {', '.join(table_links) or '—'} | "
                    f"{', '.join(figure_links) or '—'} | {note} |")
    report=ROOT/"docs/SUPPLEMENT_MAP.md"
    replace(report,"\n".join(rows)+"\n")
    return [report,tab(TABLES/"supplement_inventory.csv",inventory,tier=None),*outputs]


def methods():
    raw=pd.read_csv(LOGS/"sealed_input_manifest.csv")
    ex=load(LOGS/"sealed_extraction.json")
    one=raw[raw.family=="one_factor"]
    grid=raw[raw.family=="joint"]
    definitions=[("bootstrap_draws",DRAWS,"Count"),("bootstrap_seed",SEED,"Seed"),
                 ("primary_half_width",PRIMARY,"Hz"),("equivalence_half_width",PE,"pp"),
                 ("color_scale_half_width",LIMIT,"pp"),("reconciliation_threshold",.01,"pp"),
                 ("model_seeds",len(ex["model_seeds"]),"Count"),("sealed_npz_episodes",ex["episodes"],"Count"),
                 ("sealed_runs",ex["runs"],"Count"),("runs_with_full_error_traces",ex["full_runs"],"Count"),
                 ("minimum_one_factor_shots",int(one.shots.min()),"Shots"),
                 ("maximum_one_factor_shots",int(one.shots.max()),"Shots"),
                 ("joint_shots",int(grid.shots.unique().item()),"Shots"),
                 ("burn_in",int(raw.burn_in.unique().item()),"Steps"),("horizon",int(raw.horizon.unique().item()),"Steps"),
                 ("one_factor_episodes",int(one.episodes.unique().item()),"Count"),
                 ("joint_episodes",int(grid.episodes.unique().item()),"Count"),
                 ("retained_widths",len(ex["widths"]),"Count")]
    return tab(TABLES/"methods_numbers.csv",[dict(parameter=p,value=v,unit=u) for p,v,u in definitions])


def units(column):
    column=column.lower()
    if column.endswith("_pp"):
        return "pp"
    if column.endswith("_khz_inv_sq"):
        return "KHzInvSq"
    if column.endswith("_hz") or column in {"frequency","omega"}:
        return "Hz"
    if "shots" in column:
        return "Shots"
    if "seed" in column and column.endswith("seed"):
        return "Seed"
    if any(x in column for x in ("prob","fraction","readout","fidelity")):
        return "Fraction"
    return "Number"


def number_rows(paths):
    for path in paths:
        prefix=re.sub(r"[^A-Za-z0-9]","",path.stem.title())
        with path.open(encoding="utf-8",newline="") as stream:
            for i,row in enumerate(csv.DictReader(stream),1):
                row_key=";".join(f"{k}={row[k]}" for k in ("family","probe","metric","condition","subset",
                          "width_hz","parameter") if k in row and row[k]) or f"row {i}"
                for column,data in row.items():
                    if not data or not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",data):
                        continue
                    unit=row["unit"] if column=="value" and "unit" in row else units(column)
                    field=re.sub(r"[^a-zA-Z0-9]","",column.title())
                    macro=f"{prefix}Row{i}{field}{unit}"
                    yield dict(macro=macro,value=data,unit=unit,source_file=path.relative_to(ROOT).as_posix(),
                               column=column,row_key=row_key,row_number=i)


def check_ledger(root=ROOT):
    with (root/"tables/number_sources.csv").open(encoding="utf-8",newline="") as stream:
        records=list(csv.DictReader(stream))
    data=load(root/"numbers.json")
    tex=dict(re.findall(r"\\expandafter\\def\\csname ([A-Za-z0-9]+)\\endcsname\{([^{}]+)\}",
                        (root/"numbers.tex").read_text(encoding="utf-8")))
    seen=set()
    sources={}
    for r in records:
        file=r["source_file"]
        if file not in sources:
            with (root/file).open(encoding="utf-8",newline="") as stream:
                sources[file]=list(csv.DictReader(stream))
        n=r["macro"]
        expected=sources[file][int(r["row_number"])-1][r["column"]]
        assert n not in seen and expected==r["value"]==tex[n] and data[n]=={"value":expected,"unit":r["unit"]},n
        seen.add(n)
    assert seen==set(tex)==set(data) and seen
    return len(seen)


def ledger(driver):
    method_table=methods()
    names=("lock_results","grid_cells","shared_settings","shared_setting_map","cell_spread","probe_gain_seeds",
           "hill_cells","hill_summary","hill_selected_p95","probe_information","methods_numbers")
    paths=[TABLES/(n+".csv") for n in names if (TABLES/(n+".csv")).exists()]
    paths+=sorted((TABLES/"supplement").glob("*.csv"))
    rows=list(number_rows(paths))
    register=tab(TABLES/"number_sources.csv",rows,tier=None)
    data={r["macro"]:dict(value=r["value"],unit=r["unit"]) for r in rows}
    js=ROOT/"numbers.json"
    tex=ROOT/"numbers.tex"
    save(js,data)
    replace(tex,"% Use \\csname <macro>\\endcsname to expand a generated value.\n"+"".join(
        f"\\expandafter\\def\\csname {n}\\endcsname{{{r['value']}}}\n" for n,r in data.items()))
    assert check_ledger()==len(rows)
    return [method_table,register,js,tex]


def verify(driver):
    work=TMP/"verification"
    inputs=work/"tables"
    rerender=work/"rerender"
    mutation=work/"mutation"
    for path in (inputs,rerender,mutation):
        path.mkdir(parents=True,exist_ok=True)
    repeated=[*analyze_tables(inputs),*physics_tables(inputs)]
    for item in repeated:
        assert sha(item)==sha(TABLES/item.name),f"Rerun differs: {item.name}"
    repeated=draw(inputs,rerender,rerender,only="double")
    checks={}
    for item in repeated:
        real=ROOT/("captions" if item.suffix==".md" else "figures")/item.name
        assert sha(item)==sha(real),f"Rerun differs: {item.name}"
        checks[item.name]=sha(item)
    analyze_tables(inputs,multiplier=.73)
    physics_tables(inputs,multiplier=.87)
    mutated=draw(inputs,mutation,mutation,only="double")
    for item in mutated:
        assert sha(item)!=checks[item.name],f"Perturbation failed to change {item.name}"
    for filename in ("analysis.py","publication.py"):
        syntax=ast.parse((CODE/filename).read_text(encoding="utf-8"))
        suspect=[(n.lineno,n.value) for n in ast.walk(syntax) if isinstance(n,ast.Constant)
                 and isinstance(n.value,float) and n.value in {0.5658,0.7716,0.5152,0.8122,0.13727}]
        assert not suspect,suspect
    macro_count=check_ledger()
    ledger_dir=work/"mutated_ledger"
    (ledger_dir/"tables").mkdir(parents=True,exist_ok=True)
    with (TABLES/"number_sources.csv").open(encoding="utf-8") as stream:
        records=list(csv.DictReader(stream))
    mutated_row=records[0]
    mutated_row["value"]="0" if mutated_row["value"]!="0" else "1"
    tab(ledger_dir/"tables/number_sources.csv",records,tier=None)
    for name in ("numbers.json","numbers.tex",mutated_row["source_file"]):
        destination=ledger_dir/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,destination)
    try:
        check_ledger(ledger_dir)
    except AssertionError:
        rejected=True
    else:
        raise AssertionError("Consistency check accepted a modified number-source register")
    path=LOGS/"verification.json"
    save(path,dict(deterministic_sha256=checks,perturbed_outputs=sorted(p.name for p in mutated),
                   macros_checked=macro_count,ledger_mutation_rejected=rejected,result_literal_lint="passed"))
    return [path]


if __name__=="__main__":
    print(f"Verified {check_ledger():,} macros.")

