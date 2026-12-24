
"""Reconcile the selected-cell p95 differences for both archived comparators."""
import numpy as np
import pandas as pd

from analysis import TABLES, arrays, provenance, tab
from run_all import LOGS, commit


def run():
    selected=TABLES/"hill_cells.csv"
    summaries=TABLES/"hill_summary.csv"
    if not selected.is_file() or not summaries.is_file():
        return []
    commit("Resolve the selected-cell p95 comparator from sealed arrays",["hill_secondary.py"])
    selected_cells=pd.read_csv(selected)
    labels=selected_cells.loc[selected_cells.selected_ppo_beats_bayes,"condition"].tolist()
    ex,_,_,p95,lookup=arrays()
    gaps=[]
    for name in labels:
        group=lookup["joint","rabi",name]
        ppo=np.stack([p95[group["ppo"][seed]] for seed in ex["model_seeds"]]).mean()
        bayes=p95[group["bayes"]].mean()
        gaps.append(float(ppo-bayes))
    hill=pd.read_csv(summaries)
    prior=hill.loc[hill.subset=="ppo_above_bayes","ppo_minus_hill_p95_hz"].item()
    output=tab(TABLES/"hill_selected_p95.csv",[
        dict(comparator="hill_climb",selected_cells=len(labels),ppo_minus_comparator_p95_abs_hz=prior),
        dict(comparator="nominal_bayes",selected_cells=len(labels),ppo_minus_comparator_p95_abs_hz=float(np.mean(gaps)))])
    return provenance(output,"hill_secondary.py:run",[selected,summaries,LOGS/"sealed_input_manifest.csv"])

