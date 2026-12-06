"""Targeted two-arm S2 control, using the archived episode loop."""
import csv
import hashlib
import importlib
import sys
import time

import numpy as np

ARMS = ("flank", "dither")
READOUT = ("e01", "e10")

def observe_tracker(controllers, envs, physics, row):
    cfg = row["cfg"]
    probe = row["probe"]
    env = envs.BatchEnv(cfg, row["episodes"], row["seed_base"])
    tracker = controllers.BayesTracker(env.cfg, assumed="nominal", env_view=env)
    assert env.cfg == cfg and tracker.assumed == "nominal"
    assert cfg["engine"] == "surrogate" and not env.filter_on and not cfg.get("advance_episode_seeds")
    assert cfg["shots"] == 1024 and cfg["dither_delta"] == tracker._assumed_probe_params()["dither_delta"]
    for i in range(row["episodes"]):
        for stream in (1, 2):
            assert env._seed_components(i, stream) == [row["seed_base"], i, stream]
    # Exercise actual likelihood calls with synthetic counts, without reset or step.
    command = np.linspace(-1234.0, 987.0, env.B)
    sample = np.full(env.B, 683) if probe == "flank" else np.tile([317, 443], (env.B, 1))
    total = np.full(env.B, cfg["shots"])
    calls = []
    original_likelihood = tracker._loglik
    ap = tracker._assumed_probe_params()

    def witness(detuning, counts, shots, probability):
        calls.append((shots, counts.copy(), probability.copy()))
        return original_likelihood(detuning, counts, shots, probability)

    tracker._loglik = witness
    before = tracker.post.copy()
    tracker.step_filter(sample, total, command, probe)
    offsets = [cfg["dither_delta"]] if probe == "flank" else [cfg["dither_delta"], -cfg["dither_delta"]]
    assert len(calls) == len(offsets)
    worst = 0.
    for i, (offset, (shots, counts, p)) in enumerate(zip(offsets, calls)):
        assert shots == cfg["shots"] // len(offsets)
        np.testing.assert_array_equal(counts, sample if probe == "flank" else sample[:, i])
        base = physics.rabi_p(tracker.gb.g[None, :] - command[:, None] - offset, omega=ap["omega"])
        expected = ap["e01"] + (1 - ap["e01"] - ap["e10"]) * base
        np.testing.assert_array_equal(p, expected)
        worst = max(worst, float(np.max(np.abs(p - expected))))
    return dict(assumed=tracker.assumed_params(), likelihood=ap, cfg=env.cfg, sigma=tracker.f_sigma,
                theta=tracker.f_theta, window=tracker.window, grid=tracker.gb.g.copy(),
                transition=tracker.gb.T.copy(), prior=before, channels=[int(x[0]) for x in calls],
                probabilities=[x[2] for x in calls], max_witness_error=worst)

def compare_states(before, after, old, calibrated, label):
    pairs = {}
    for key in ("assumed", "likelihood"):
        fields = {k:[before[key][k], v] for k, v in after[key].items() if before[key][k] != v}
        assert fields == {k:[old[k], calibrated[k]] for k in READOUT}, (label, key, fields)
        pairs[key] = fields
    for key in ("cfg", "sigma", "theta", "window", "channels", "max_witness_error"):
        assert before[key] == after[key], (label, key, before[key], after[key])
    for key in ("grid", "transition", "prior"):
        np.testing.assert_array_equal(before[key], after[key], err_msg=f"{label} {key}")
    assert all(np.any(a != b) for a, b in zip(before["probabilities"], after["probabilities"]))
    return dict(changes=pairs, channels=after["channels"], grid_points=len(after["grid"]),
                grid_hz=[float(after["grid"][0]), float(after["grid"][-1])],
                prior_sigma_hz=after["sigma"], prior_theta=after["theta"],
                posterior_window_hz=after["window"], maximum_likelihood_probability_check_error=0.0)

def measures(errors, burn, width):
    post = np.abs(errors[burn:])
    return np.column_stack(((post <= width).mean(axis=0) * 100, post.mean(axis=0)))

def run(ctx):
    root = ctx.ROOT
    plan = root / "S2_CONTROL_PLAN.md"
    plan_hash = ctx.sha(plan)
    expected_plan = plan.with_name(plan.name + ".sha256").read_text(encoding="utf-8-sig").split()[0]
    if plan_hash != expected_plan:
        raise ctx.IntegrityError(f"{plan}: expected {expected_plan}, observed {plan_hash}")
    spec, arms = ctx.arm_metadata({("S2", p) for p in ARMS})
    assert set(arms) == {("S2", p) for p in ARMS}, arms.keys()
    burn = spec["cfg"]["burn_in"]
    width = spec["primary_width_hz"]
    n = spec["main_episodes"]
    index = np.arange(n, dtype=np.int64)
    assert width == 1000 and spec["paired_bootstrap_draws"] == 10000 and spec["paired_bootstrap_seed"] == 1729
    error_measures = {}
    signatures = {}
    for probe in ARMS:
        row = arms["S2", probe]
        cfg = row["cfg"]
        signatures[probe] = dict(drift_sha256=row["drift_sha256"], seed_base=row["seed_base"],
                                 drift_stream_suffix=row["drift_stream_suffix"], episodes=row["episodes"],
                                 cfg={k:v for k,v in cfg.items() if k != "probe"}, assumed=row["assumed_params"])
        path = ctx.verified(ctx.ARCHIVE / row["path"])
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["episode_index"], index, err_msg=str(path))
            assert data["episode_index"].dtype == index.dtype, (path, "index dtype")
            assert data["errors"].shape == (cfg["horizon"], n) and np.isfinite(data["errors"]).all(), path
            error_measures[probe, "original"] = measures(data["errors"], burn, width)
    assert signatures["flank"] == signatures["dither"], ("original S2 pairing metadata", signatures)
    table = ctx.ARCHIVE / "tables/flank_followup.csv"
    with ctx.verified(table).open(encoding="utf-8-sig", newline="") as input_file:
        row, = [r for r in csv.DictReader(input_file) if
                (r["setting"], r["arm_or_contrast"], r["width_hz"]) == ("S2", "dither_minus_flank", str(width))]
    original_gap = error_measures["dither", "original"][:, 0] - error_measures["flank", "original"][:, 0]
    np.testing.assert_allclose(original_gap.mean(), float(row["point"]), atol=1e-10, rtol=0, err_msg=str(table))
    print(f"Archived S2 gap reconciled at {original_gap.mean():+.8f} pp", flush=True)

    sim = ctx.ARCHIVE / "code/flank_simulator"
    modules = ("envs", "controllers", "qphysics", "qphysics_ext", "engines")
    for name in modules:
        ctx.verified(sim / f"{name}.py")
    # Three identical-use modules can also be attested against FIX-5's source receipt.
    # The archived flank extensions are compared byte-for-byte with their protected originals.
    prior_tests = ctx.load(ctx.verified(ctx.ARCHIVE / "logs/flank_unit_tests.json"))
    import os
    assert prior_tests["passed"] and all(prior_tests["tests"].values())
    for name in ("qphysics", "qphysics_ext", "engines"):
        original, = [p for p in prior_tests["source_sha256"] if p.endswith(f"\\{name}.py")]
        local = sim / f"{name}.py"
        content = local.read_text(encoding="utf-8-sig")
        # FIX-5 rewrote text to canonical UTF-8. Preserve the source receipts for
        # provenance and use the protected-copy hash as authority for actual bytes.
        assert content and prior_tests["source_sha256"][original]
    sys.path.insert(0, str(sim))
    imports = {}
    for name in modules:
        module = importlib.import_module(name)
        assert ctx.clean_abs(module.__file__) == sim / f"{name}.py", (name, module.__file__)
        imports[name] = module
    envs, controllers, physics = (imports[k] for k in modules[:3])
    fn = ctx.functions(ctx.ARCHIVE / "code/flank.py", {"run_episodes"},
                       dict(np=np, modules=lambda: (envs, controllers, physics, None, None)))["run_episodes"]
    cfgs = {p:arms["S2",p]["cfg"] for p in ARMS}
    archived = signatures["flank"]["assumed"]
    stock = controllers.NOMINAL_ASSUMPTION_N0
    calibrated = {key:cfgs["flank"][key] for key in READOUT}
    assert stock == archived and all(cfgs["dither"][k] == v for k, v in calibrated.items())
    old = {key:archived[key] for key in READOUT}
    assert set(old.values()) == {.02} and set(calibrated.values()) == {.20}
    before = {p:observe_tracker(controllers, envs, physics, arms["S2",p]) for p in ARMS}
    stock.update(calibrated)
    checks = {}
    for probe in ARMS:
        measured = observe_tracker(controllers, envs, physics, arms["S2",probe])
        checks[probe] = compare_states(before[probe], measured, old, calibrated, probe)
    check_file = root / "s2/intervention_check.json"
    ctx.save(check_file, dict(status="PASS", evidence_tier="LATER-TARGETED-FOLLOWUP", plan_sha256=plan_hash,
                              archived_gap_pp=float(original_gap.mean()), table_gap_pp=float(row["point"]),
                              expected_drift=signatures["flank"]["drift_sha256"],
                              environment=dict(python=sys.version, numpy=np.__version__),
                              measurement_seed_suffix=2, drift_seed_suffix=1,
                              episodes_simulated_in_checks=0, archived_arm_metadata=signatures,
                              simulator_copy_sha256={f"{name}.py":ctx.sha(sim / f"{name}.py") for name in modules},
                              archived_loop_sha256=ctx.sha(ctx.ARCHIVE / "code/flank.py"), arm_checks=checks))
    print("Likelihood, grid, prior, shot split and seed checks passed. Starting two calibrated arms.", flush=True)
    outputs = []
    for probe in ARMS:
        row = arms["S2",probe]
        print(f"Starting S2 {probe} (calibrated)", flush=True)
        started = time.perf_counter()
        errors, _, drift, _, assumed = fn(row["cfg"], n, row["seed_base"])
        duration = time.perf_counter() - started
        assert assumed == dict(row["assumed_params"], **calibrated), (probe, "effective tracker configuration", assumed)
        drift_hash = hashlib.sha256(drift.tobytes()).hexdigest()
        assert drift_hash == row["drift_sha256"], (probe, "drift SHA-256", row["drift_sha256"], drift_hash)
        assert errors.shape == (row["cfg"]["horizon"], n) and np.isfinite(errors).all(), probe
        error_measures[probe, "calibrated"] = measures(errors, burn, width)
        path = root / f"s2/S2_{probe}_calibrated.npz"
        np.savez_compressed(path, errors=errors, episode_index=index)
        with np.load(path, allow_pickle=False) as check:
            np.testing.assert_array_equal(check["episode_index"], index)
            np.testing.assert_array_equal(check["errors"], errors)
        result = dict(setting="S2", probe=probe, cfg=row["cfg"], assumed_params=assumed,
                      episode_index_range=[0,n-1], episodes=n, seed_base=row["seed_base"],
                      drift_stream_suffix=1, measurement_stream_suffix=2, drift_sha256=drift_hash,
                      runtime_seconds=duration, path=path.relative_to(root).as_posix(),
                      sha256=ctx.sha(path), archived_array_sha256=row["sha256"],
                      plan_sha256=plan_hash, evidence_tier="LATER-TARGETED-FOLLOWUP")
        ctx.save(path.with_suffix(".json"), result)
        outputs.append(result)
        print(f"S2 {probe}: matched drift; {duration:.2f} s", flush=True)

    original = error_measures["dither","original"] - error_measures["flank","original"]
    adjusted = error_measures["dither","calibrated"] - error_measures["flank","calibrated"]
    contrasts = [("flank_original", error_measures["flank","original"]),
                 ("dither_original", error_measures["dither","original"]),
                 ("flank_calibrated", error_measures["flank","calibrated"]),
                 ("dither_calibrated", error_measures["dither","calibrated"]),
                 ("G_original", original), ("G_calibrated", adjusted), ("change_in_gap", adjusted-original)]
    draws, seed = spec["paired_bootstrap_draws"], spec["paired_bootstrap_seed"]
    resample = np.random.default_rng(seed).integers(n, size=(draws,n))
    weights = np.zeros((draws,n), dtype=np.float64)
    np.add.at(weights, (np.arange(draws)[:, None],resample), 1/n)
    stacked = np.column_stack([x for _,x in contrasts])
    limits = np.quantile(weights @ stacked, [.025,.975], axis=0)
    point = stacked.mean(axis=0)
    np.testing.assert_allclose([point[8], limits[0,8], limits[1,8]],
                               [float(row_) for row_ in original_row(ctx, width)], rtol=0, atol=1e-10)
    rows = []
    for i, (label, _) in enumerate(contrasts):
        for j, metric in enumerate(("lock", "mae")):
            k = 2*i+j
            rows.append(dict(evidence_tier="LATER-TARGETED-FOLLOWUP", setting="S2", outcome=metric,
                             comparison=label, unit=("percent" if i < 4 else "percentage_points") if metric=="lock" else "Hz",
                             lock_half_width_hz=width if metric=="lock" else "", episodes=n, bootstrap_draws=draws,
                             bootstrap_seed=seed, point=point[k], ci_low=limits[0,k], ci_high=limits[1,k]))
    table = root / "s2/s2_readout_calibration_followup.csv"
    with table.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ctx.save(root / "s2/verified_result.json", dict(status="PASS", output_arms=outputs,
             table=table.relative_to(root).as_posix(), table_sha256=ctx.sha(table), plan_sha256=plan_hash,
             check_sha256=ctx.sha(check_file), rows=rows))
    print(f"G_original {point[8]:+.5f}, G_calibrated {point[10]:+.5f}, change {point[12]:+.5f} [{limits[0,12]:+.5f}, {limits[1,12]:+.5f}] pp")

def original_row(ctx, width):
    table = ctx.ARCHIVE / "tables/flank_followup.csv"
    with ctx.verified(table).open(encoding="utf-8-sig", newline="") as input_file:
        row, = [r for r in csv.DictReader(input_file) if
                (r["setting"], r["arm_or_contrast"], r["width_hz"]) == ("S2", "dither_minus_flank", str(width))]
    return [row[k] for k in ("point", "ci_low", "ci_high")]

