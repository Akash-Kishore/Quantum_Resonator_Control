
"""Rebuild the frozen run contrasts from the sealed episode arrays."""
import csv
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from run_all import ROOT, LOGS, TMP, Blocked, commit, git, load, replace, save, sha
from integrity import FIGS, GRID, PAPER, key
from source_access import source

CODE = ROOT / "code"
TABLES = ROOT / "tables"
TIER = "EXPLORATORY-RETROSPECTIVE"
GAIN_ARCHIVE = FIGS / "tables/bayes_minus_ppo_probe_gain.csv"
SEED = 1729
DRAWS = 10_000
PRIMARY = 1000
PROBES = ("rabi", "dither")
ARMS = ("ppo", "bayes")
FAMILIES = ("one_factor", "joint")


def tab(path, rows, tier=TIER):
    data = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    data = data.copy()
    if tier:
        data.insert(0, "evidence_tier", tier)
    replace(path, data.to_csv(index=False, lineterminator="\n", float_format="%.16g"))
    return path


def provenance(path, script, inputs, *, extra=None):
    path = Path(path)
    receipt = path.with_name(path.name + ".provenance.json")
    stored_hashes = {}
    fallback_used = False
    for item in dict.fromkeys(Path(item) for item in inputs):
        resolved = source(item) if item.is_absolute() and ROOT not in item.parents else item
        fallback_used |= key(resolved) != key(item)
        stored_hashes[str(resolved)] = sha(resolved)
    for item in stored_hashes:
        prior = Path(item + ".provenance.json")
        if prior.is_file() and ROOT in prior.parents:
            fallback_used |= load(prior, {}).get("source_status") == "UNVERIFIED-SOURCE"
    base = dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path), script=script,
                commit=git(CODE, "rev-parse", "HEAD"), seed=SEED,
                date=load(LOGS / "integrity_start.json", {}).get("time", "")[:10],
                python=sys.version.split()[0], inputs_sha256=stored_hashes,
                versions={p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "matplotlib")},
                source_status="UNVERIFIED-SOURCE" if fallback_used else "ARCHIVE")
    if extra:
        base.update(extra)
    save(receipt, base)
    return [path, receipt]


def verify_raw(original, expected):
    path = source(original)
    digest = sha(path)
    if expected and digest != expected:
        raise Blocked(f"Raw checksum disagrees with its sealed inventory: {path}")
    return path, digest


def stable_cfg(cfg):
    def numeric(value):
        if isinstance(value, dict):
            return {k: numeric(v) for k, v in value.items()}
        if isinstance(value, list):
            return [numeric(v) for v in value]
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value
    return json.dumps(numeric(cfg), sort_keys=True, separators=(",", ":"))


def read_bundle(json_path, raw_digest, expected_json=None, widths=(500, 1000, 2000, 3333, 5000)):
    resolved_json, json_digest = verify_raw(json_path, expected_json)
    meta = load(resolved_json)
    npz, digest = verify_raw(json_path.with_suffix(".npz"), raw_digest or meta["npz_sha256"])
    with np.load(npz, allow_pickle=False) as store:
        locks = np.column_stack([store[f"lock_w{width}"] for width in widths])
        p95 = store["p95_abs"]
        n = meta["episodes"]
        assert locks.shape == (n, len(widths)) and p95.shape == (n,), str(npz)
        assert np.all((locks >= 0) & (locks <= 1)), str(npz)
        assert np.all(np.diff(locks, axis=1) >= -1e-14), str(npz)
        assert np.max(np.abs(locks.mean(0) - [meta[f"lock_w{w}_mean"] for w in widths])) < 1e-12
        trace_count = sum(name.startswith("fail_ep") and name.endswith("_e") for name in store.files)
        full = trace_count == n or any(name in store.files and store[name].shape in {(n, meta["cfg"]["horizon"]), (meta["cfg"]["horizon"], n)}
                                      for name in ("e", "e_tr", "errors", "e_traces"))
    return meta, locks, p95, full, dict(json_path=str(resolved_json), json_sha256=json_digest,
                                       npz_path=str(npz), npz_sha256=digest,
                                       source_status="UNVERIFIED-SOURCE"
                                       if resolved_json != json_path or npz != json_path.with_suffix(".npz")
                                       else "ARCHIVE")


def checked_csv(path, **kwargs):
    return pd.read_csv(source(path), **kwargs)


def extract(driver):
    commit("Implement sealed-episode recomputation", ["analysis.py"])
    inv = GRID / "data/runs.csv"
    raw = GRID / "data/raw_inputs.csv"
    cov = GRID / "data/coverage.json"
    listing = checked_csv(inv)
    manifest = {key(row["path"]): row["sha256"] for row in checked_csv(raw).to_dict("records")}
    coverage = load(source(cov))
    widths = tuple(coverage["widths_hz"])
    picks = listing[listing.probe.isin(PROBES) & listing.arm.isin(ARMS)].reset_index(drop=True)
    files = []
    checkpoint_size = int(__import__("os").environ.get("PAPERFIX_CHUNK", "500"))
    for start in range(0, len(picks), checkpoint_size):
        chunk = picks.iloc[start:start + checkpoint_size]
        artifact = TMP / f"sealed_{start:05d}_{checkpoint_size}.npz"
        index = TMP / f"sealed_{start:05d}_{checkpoint_size}.json"
        chunk_id = hashlib.sha256((chunk.to_csv(index=False) + "".join(
            manifest.get(key(Path(path)), "") + manifest.get(key(Path(path).with_suffix(".npz")), "")
            for path in chunk.json_path)).encode()).hexdigest()
        receipt = load(index, {})
        if receipt.get("input") != chunk_id or not artifact.is_file() or sha(artifact) != receipt.get("sha256"):
            series, errors, records = {}, {}, []
            for i, row in chunk.iterrows():
                path = Path(row.json_path)
                meta, locks, p95, full, hashes = read_bundle(
                    path, manifest.get(key(path.with_suffix(".npz"))), manifest.get(key(path)), widths)
                assert row["seed_base"] == meta["seed_base"] and row.episodes == meta["episodes"], str(path)
                assert row.condition == meta["cond_id"] and row.probe == meta["cfg"]["probe"], str(path)
                assert row["split"] == meta["split"] == "sealed", str(path)
                assert (row.arm == "ppo" and str(meta["method"]).startswith("rl:") and meta["model_dir"] == row.model_dir
                        or row.arm == "bayes" and str(meta["method"]).startswith("ctrl:bayes")), str(path)
                series[f"l{i}"] = locks
                errors[f"p{i}"] = p95
                records.append(dict(id=int(i), cfg=meta["cfg"], full_step_errors=bool(full), **hashes))
            np.savez_compressed(artifact, **series, **errors)
            save(index, dict(input=chunk_id, sha256=sha(artifact), records=records))
        files.extend((artifact, index))
        driver.progress = f"{min(start + len(chunk), len(picks)):,} of {len(picks):,} sealed runs verified"
    rows = [record for path in files[1::2] for record in load(path)["records"]]
    selected = ROOT / "logs/sealed_input_manifest.csv"
    merged = picks.join(pd.DataFrame(rows).set_index("id"), rsuffix="_resolved")
    tab(selected, merged, tier=None)
    receipt = ROOT / "logs/sealed_extraction.json"
    save(receipt, dict(widths=widths, runs=len(picks), episodes=int(picks.episodes.sum()),
                      full_runs=sum(r["full_step_errors"] for r in rows),
                      seed_bases=sorted(picks.seed_base.unique().astype(int).tolist()),
                      model_seeds=coverage["ppo_model_seeds"], chunks=[str(x) for x in files[::2]],
                      total=len(rows), source_status="UNVERIFIED-SOURCE" if any(
                          x["source_status"] == "UNVERIFIED-SOURCE" for x in rows) else "ARCHIVE"))
    return files + provenance(selected, "analysis.py:extract", [inv, raw, cov],
                              extra={"source_status": load(receipt)["source_status"]}) + [receipt]


def arrays(directory=ROOT):
    extracted = load(LOGS / "sealed_extraction.json")
    inv = pd.read_csv(LOGS / "sealed_input_manifest.csv")
    locks, p95 = {}, {}
    for name in extracted["chunks"]:
        with np.load(name, allow_pickle=False) as chunk:
            for field in chunk.files:
                target = locks if field[0] == "l" else p95
                target[int(field[1:])] = chunk[field]
    lookup = {}
    for i, row in inv.iterrows():
        group = lookup.setdefault((row.family, row.probe, row.condition), {})
        if row.arm == "bayes":
            group["bayes"] = i
        else:
            group.setdefault("ppo", {})[int(row.model_seed)] = i
    return extracted, inv, locks, p95, lookup


def cell(group, locks, seeds, prefix=None):
    return (np.stack([locks[group["ppo"][s]][:prefix] for s in seeds]),
            locks[group["bayes"]][:prefix])


def summaries(draws, point):
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    return np.stack((point, lower, upper), axis=-1)


def bootstrap_indices(n_seeds, budget):
    # Independent pseudorandom streams for model and fixed-controller levels.
    a, b = np.random.SeedSequence(SEED).spawn(2)
    seed_indices = np.random.default_rng(a).integers(n_seeds, size=(DRAWS, n_seeds))
    episode_indices = np.random.default_rng(b).integers(budget, size=(DRAWS, budget))
    counts = np.zeros((DRAWS, budget), dtype=np.float64)
    np.add.at(counts, (np.arange(DRAWS)[:, None], episode_indices), 1 / budget)
    return seed_indices, counts


def signs(x):
    return dict(positive=int((x > 1e-12).sum()), negative=int((x < -1e-12).sum()),
                tied=int((np.abs(x) <= 1e-12).sum()))


def contrast_stats(matrix, seeds, episode_counts):
    ppo, bayes = matrix
    p_seed = ppo.mean(axis=2).mean(axis=0)
    b_episode = bayes.mean(axis=0)
    p_boot = p_seed[seeds].mean(axis=1)
    b_boot = episode_counts @ b_episode
    return p_seed, b_episode, p_boot, b_boot


def pools(matches, locks, seed_ids, prefix=None):
    ppo, bayes = zip(*(cell(group, locks, seed_ids, prefix) for group in matches))
    return np.stack(ppo), np.stack(bayes)


def analyze_tables(out, *, multiplier=1.0):
    extracted, inv, locks, _, lookup = arrays()
    widths, seeds = extracted["widths"], extracted["model_seeds"]
    if multiplier != 1:
        for i in inv.index[(inv.probe == "rabi") & (inv.arm == "ppo")]:
            locks[i] *= multiplier
    metrics, spreads, differences, seed_points, shared_rows, overlap = [], [], [], [], [], []
    prior = checked_csv(GRID / "tables/width_sensitivity.csv")
    old_cells = checked_csv(GRID / "tables/grid_cells_all.csv")
    prior_gain = checked_csv(GAIN_ARCHIVE).set_index(["family","width_hz"])

    cells, interval_checks = [], []
    keys = {f: {probe: sorted(k[2] for k in lookup if k[:2] == (f, probe)) for probe in PROBES}
            for f in FAMILIES}
    assert all(v["rabi"] == v["dither"] for v in keys.values())
    primary_i = widths.index(PRIMARY)
    for family in FAMILIES:
        available = keys[family]["rabi"]
        budget = inv.loc[inv.family == family, "episodes"].unique().item()
        seed_indices, episode_counts = bootstrap_indices(len(seeds), budget)
        estimates, draws, per_seed = {}, {}, {}
        for probe in PROBES:
            group_ids = [lookup[family, probe, label] for label in available]
            ppo, bayes = pools(group_ids, locks, seeds)
            p_seed, b_episode, p_boot, b_boot = contrast_stats((ppo, bayes), seed_indices, episode_counts)
            estimates[probe] = [p_seed.mean(0), b_episode.mean(0)]
            draws[probe] = [p_boot, b_boot]
            per_seed[probe] = p_seed
            contrasts = p_seed - b_episode.mean(0)
            gap = estimates[probe][0] - estimates[probe][1]
            gap_interval = summaries(p_boot - b_boot, gap)
            c_ppo = ppo.mean(axis=(1, 2))
            c_bayes = bayes.mean(axis=1)
            values = (c_ppo - c_bayes)[:, primary_i] * 100
            q = np.quantile(values, [0, .25, .5, .75, 1])
            spreads.append(dict(family=family, probe=probe, width_hz=PRIMARY, labels=len(available),
                                min_pp=q[0], q1_pp=q[1], median_pp=q[2], q3_pp=q[3], max_pp=q[4],
                                min_cell=available[np.argmin(values)], max_cell=available[np.argmax(values)]))
            archived_cells = old_cells.loc[(old_cells.family == family) & (old_cells.probe == probe)
                                             & (old_cells.baseline == "bayes")].set_index(["condition", "width_hz"])
            for cell_idx, (label, group) in enumerate(zip(available, group_ids)):
                cfg = inv.loc[group["bayes"]]
                for w, width in enumerate(widths):
                    prior_cell = archived_cells.loc[label, width]
                    point_gap = c_ppo[cell_idx,w] - c_bayes[cell_idx,w]
                    old_gap = prior_cell["delta_pp"]
                    cells.append(dict(family=family, probe=probe, condition=label, width_hz=width,
                                      drift_sigma_hz=cfg.drift_sigma, readout_probability=cfg.e01,
                                      ppo_lock_pp=100*c_ppo[cell_idx,w], bayes_lock_pp=100*c_bayes[cell_idx,w],
                                      ppo_minus_bayes_pp=100*point_gap,
                                      archived_delta_pp=old_gap, reconciliation_pp=100*point_gap-old_gap))
            for i, width in enumerate(widths):
                reference = prior.loc[(prior.family == family) & (prior.probe == probe) &
                                      (prior.baseline == "bayes") & (prior.subset == "all")
                                      & (prior.width_hz == width)].iloc[0]
                for name, found, previous in (("ppo_lock", estimates[probe][0][i]*100, reference.ppo_lock*100),
                                                ("bayes_lock", estimates[probe][1][i]*100, reference.baseline_lock*100),
                                                ("ppo_minus_bayes", gap[i]*100, reference.delta_pp)):
                    differences.append(dict(family=family, probe=probe, width_hz=width, metric=name,
                                    recomputed_pp=found, previous_pp=previous, difference_pp=found-previous,
                                    exceeds_001_pp=abs(found-previous)>.01))
                for endpoint, observed in zip(("ci_low_pp","ci_high_pp"), gap_interval[i,1:]*100):
                    previous = reference[endpoint]
                    interval_checks.append(dict(family=family,probe=probe,width_hz=width,metric="ppo_minus_bayes",
                        endpoint=endpoint,observed_pp=observed,archived_pp=previous,difference_pp=observed-previous,
                        exceeds_001_pp=abs(observed-previous)>.01))
                metrics.append(dict(family=family, probe=probe, width_hz=width, metric="ppo_minus_bayes",
                                    point_pp=100*gap_interval[i,0], ci_low_pp=100*gap_interval[i,1],
                                    ci_high_pp=100*gap_interval[i,2], labels=len(available), **signs(contrasts[:,i])))
        for i, width in enumerate(widths):
            point_did = ((estimates["dither"][1][i] - estimates["rabi"][1][i])
                         - (estimates["dither"][0][i] - estimates["rabi"][0][i]))
            seed_did = ((estimates["dither"][1][i] - estimates["rabi"][1][i])
                         - (per_seed["dither"][:,i] - per_seed["rabi"][:,i]))
            boot_did = ((draws["dither"][1][:,i] - draws["rabi"][1][:,i])
                        - (draws["dither"][0][:,i] - draws["rabi"][0][:,i]))
            def add(probe, name, point, sampling, count=None):
                value, lo, hi = summaries(sampling, point) * 100
                metrics.append(dict(family=family, probe=probe, width_hz=width, metric=name,
                                    point_pp=value, ci_low_pp=lo, ci_high_pp=hi, labels=len(available),
                                    **(signs(count) if count is not None else {})))
            for a, arm in enumerate(ARMS):
                for probe in PROBES:
                    add(probe, arm + "_lock", estimates[probe][a][i], draws[probe][a][:,i])
                p = estimates["dither"][a][i] - estimates["rabi"][a][i]
                sampling = draws["dither"][a][:,i] - draws["rabi"][a][:,i]
                add("dither_minus_rabi", arm + "_gain", p, sampling,
                    per_seed["dither"][:,i]-per_seed["rabi"][:,i] if arm == "ppo" else None)
            add("dither_minus_rabi", "bayes_gain_minus_ppo_gain", point_did, boot_did, seed_did)
            before = prior_gain.loc[family, width]
            for endpoint, observed in zip(("ci_low_pp","ci_high_pp"), summaries(boot_did, point_did)[1:]*100):
                previous = before[endpoint]
                interval_checks.append(dict(family=family,probe="dither_minus_rabi",width_hz=width,
                    metric="bayes_gain_minus_ppo_gain",endpoint=endpoint,observed_pp=observed,
                    archived_pp=previous,difference_pp=observed-previous,exceeds_001_pp=abs(observed-previous)>.01))
            points = {
                "ppo_gain": (estimates["dither"][0][i] - estimates["rabi"][0][i])*100,
                "bayes_gain": (estimates["dither"][1][i] - estimates["rabi"][1][i])*100,
                "bayes_gain_minus_ppo_gain": point_did*100,
            }
            for metric, value in points.items():
                field = "bayes_minus_ppo_gain_pp" if metric == "bayes_gain_minus_ppo_gain" else metric+"_pp"
                previous = before[field]
                differences.append(dict(family=family,probe="dither_minus_rabi",width_hz=width,
                    metric=metric,recomputed_pp=value,previous_pp=previous,difference_pp=value-previous,
                    exceeds_001_pp=abs(value-previous)>.01))

            for seed, contrast in zip(seeds, seed_did):
                seed_points.append(dict(family=family, width_hz=width, seed=seed,
                                        bayes_gain_minus_ppo_gain_pp=100*contrast))
    for probe in PROBES:
        config_maps = {}
        for family in FAMILIES:
            config_maps[family] = {}
            for label in keys[family][probe]:
                group = lookup[family, probe, label]
                row = inv.loc[group["bayes"]]
                signature = stable_cfg(__import__("ast").literal_eval(row["cfg"]))
                config_maps[family].setdefault(signature, []).append(label)
        common = sorted(config_maps["one_factor"].keys() & config_maps["joint"].keys())
        for family in FAMILIES:
            full_count = len(keys[family][probe])
            joined = config_maps[family]
            opposite = config_maps["joint" if family == "one_factor" else "one_factor"]
            outside = [label for signature, labels in joined.items() if signature not in common for label in labels]
            matching = [joined[signature][0] for signature in common]
            for signature in common:
                left = config_maps["one_factor"][signature]
                right = config_maps["joint"][signature]
                lhs = lookup["one_factor", probe, left[0]]
                rhs = lookup["joint", probe, right[0]]
                prefix = min(len(locks[g["bayes"]]) for g in (lhs,rhs))
                lhs_pair, rhs_pair = cell(lhs, locks, seeds, prefix), cell(rhs, locks, seeds, prefix)
                same = all(np.array_equal(a,b) for a,b in zip(lhs_pair,rhs_pair))
                for label in joined[signature]:
                    candidate = cell(lookup[family,probe,label], locks, seeds, prefix)
                    assert all(np.array_equal(a,b) for a,b in zip(candidate, lhs_pair))
                assert len(right) == 1 and same, f"{probe} {left} {right} prefix mismatch"
                if family == "one_factor":
                    overlap.extend(dict(probe=probe, one_factor=label, joint=right[0],
                                        prefix_episodes=prefix, exact_prefix=same) for label in left)
            for subset, group_labels in (("matched_settings_prefix", matching), ("outside_overlap", outside)):
                groups = [lookup[family,probe,label] for label in group_labels]
                budget = min(len(locks[g["bayes"]]) for g in groups)
                if subset == "matched_settings_prefix":
                    budget = min(budget, *(len(locks[lookup["joint",probe,opposite_labels[0]]["bayes"]])
                                           for signature, opposite_labels in config_maps["joint"].items()
                                           if signature in common))
                indices, eb = bootstrap_indices(len(seeds), budget)
                p, b, pb, bb = contrast_stats(pools(groups, locks, seeds, budget), indices, eb)
                point, lo, hi = summaries((pb-bb)[:,primary_i],
                                          (p.mean(0)-b.mean(0))[primary_i]) * 100
                shared_rows.append(dict(probe=probe, family=family, subset=subset, width_hz=PRIMARY,
                            labels=len(groups), total_labels=full_count, prefix_episodes=budget, point_pp=point,
                            ci_low_pp=lo, ci_high_pp=hi))
    records = {"lock_results": metrics, "grid_cells": cells, "cell_spread": spreads, "probe_gain_seeds": seed_points,
               "shared_settings": shared_rows, "shared_setting_map": overlap, "reconciliation": differences, "bootstrap_reconciliation": interval_checks}
    return [tab(out / (name + ".csv"), rows) for name, rows in records.items()]


def analyze(driver):
    paths = analyze_tables(TABLES)
    files = []
    for path in paths:
        files += provenance(path, "analysis.py:analyze_tables",
                            [LOGS / "sealed_input_manifest.csv", LOGS / "sealed_extraction.json",
                             GRID / "tables/width_sensitivity.csv", GRID / "tables/grid_cells_all.csv", GAIN_ARCHIVE])
    return files


def hill(driver):
    ex, inv, locks, p95, lookup = arrays()
    main = ex["widths"].index(PRIMARY)
    seeds = ex["model_seeds"]
    rows = []
    archived = []
    for _, _, label in sorted(key for key in lookup if key[:2] == ("joint", "rabi")):
        group = lookup["joint", "rabi", label]
        cfg = inv.loc[group["bayes"]]
        raw = Path(cfg["json_path"])
        original = raw.parent / f"z1__base_ctrl_hill_rabi__{label}.json"
        meta, values, errors, _, digest = read_bundle(original, None, widths=ex["widths"])
        assert meta["seed_base"] == cfg.seed_base and meta["episodes"] == cfg.episodes
        assert stable_cfg(meta["cfg"]) == stable_cfg(__import__("ast").literal_eval(cfg["cfg"]))
        assert meta["method"].startswith("ctrl:hill"), meta["method"]
        p, b = cell(group, locks, seeds)
        ppo, bayes, hill = (float(v[..., main].mean())*100 for v in (p,b,values))
        ep_error = np.stack([p95[group["ppo"][s]] for s in seeds]).mean()
        rows.append(dict(condition=label, width_hz=PRIMARY, ppo_pp=ppo, bayes_pp=bayes, hill_pp=hill,
                         ppo_minus_hill_pp=ppo-hill, ppo_minus_bayes_pp=ppo-bayes,
                         selected_ppo_beats_bayes=ppo>bayes))
        archived.append(dict(condition=label, ppo_p95_hz=float(ep_error), hill_p95_hz=float(errors.mean()), **digest))
    frame = pd.DataFrame(rows)
    selected = frame.selected_ppo_beats_bayes
    indexed_error = pd.DataFrame(archived)
    agg = [dict(subset="all_joint", cells=len(frame), ppo_minus_hill_pp=frame.ppo_minus_hill_pp.mean(),
                ppo_minus_bayes_pp=frame.ppo_minus_bayes_pp.mean(), ppo_minus_hill_p95_hz=None),
           dict(subset="ppo_above_bayes", cells=int(selected.sum()),
                ppo_minus_hill_pp=frame.loc[selected,"ppo_minus_hill_pp"].mean(),
                ppo_minus_bayes_pp=frame.loc[selected,"ppo_minus_bayes_pp"].mean(),
                ppo_minus_hill_p95_hz=(indexed_error.ppo_p95_hz-indexed_error.hill_p95_hz)[selected].mean())]
    extra = dict(source_status="UNVERIFIED-SOURCE") if any(
        row["source_status"] == "UNVERIFIED-SOURCE" for row in archived) else None
    # Only the selected aggregate p95 is manuscript-facing.
    trace_receipt = tab(LOGS / "hill_sources.csv", [{k: v for k,v in r.items() if not k.endswith("_p95_hz")}
                        for r in archived], tier=None)
    result = [trace_receipt]
    for name, data in (("hill_cells", rows), ("hill_summary", agg)):
        path = tab(TABLES / f"{name}.csv", data)
        result += provenance(path, "analysis.py:hill", [LOGS / "sealed_input_manifest.csv", trace_receipt], extra=extra)
    return result

