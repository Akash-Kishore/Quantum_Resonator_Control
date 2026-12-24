# S2 calibrated-readout control

This targeted follow-up was motivated by the original S2 result. The frozen preregistration and original flank analysis remain separate evidence.

- Setting and arm configurations are recorded verbatim in the two verified sidecars below. Both use the surrogate, Gaussian drift σ 500 Hz, 1,000 indexed episodes (0–999), seed base 2047864103, horizon 200 and burn-in 20. The flank offset is +2,500 Hz with 1,024 shots. Dither uses labelled +2,500 Hz and −2,500 Hz channels, 512 shots each. These are equal simulated shots per control step.
- Preserve every physical parameter, including archived e01 = e10 = 0.20. Read calibration values from each verified arm’s physical configuration. Change only the nominal tracker’s e01 and e10 from the recorded assumptions of 0.02 each to the recorded physical values. Keep the tracker in nominal mode. Preserve the random-walk prior (σ 500 Hz, θ 0), ±30 kHz grid with 601 points, action rule and limits, quantisation, probe geometry, and every remaining likelihood parameter.
- Use the archived run_episodes function and private copies of the archived simulator modules. Set the two values in the private process’s nominal assumption dictionary, confirm its consumers and check the exact difference. With deterministic synthetic counts, verify the actual likelihood input probabilities and shot counts for both probe channels, with zero simulation episodes during checks. Confirm preserved grid, prior, initial posterior, action method, physical config, and RNG seed derivation. Require both archived error arrays to match the manifest, consecutive episode indexing, identical drift metadata, and primary original gap reconciliation with the authoritative FIX‑5 table.
- Run exactly the calibrated S2 flank and dither arms. Require the new drift SHA‑256 to equal the stored hash for each arm. Preserve seed protocol default_rng([2047864103, episode, 1]) for drift and suffix 2 for measurement. Counts may differ when trajectories differ. Do not rerun either archived nominal-assumption arm or centered Rabi.
- Primary per-episode outcome is the fraction of post-burn-in steps with absolute error ≤1,000 Hz. Secondary outcome is mean absolute error in Hz over those steps. Use 10,000 paired draws of 1,000 episode indices with replacement, NumPy default_rng seed 1729, and 95% percentile intervals. Share the draws across the four arrays. Report absolute lock in percent, gap and gap change in percentage points, and analogous MAE summaries in Hz. Intervals are conditional on S2 and the fixed tracker configurations.
- On failed isolation, drift, reconciliation, or pairing, exclude the control from claims under the closeout exception rules. Use the prespecified fallback sentence from the closeout brief.

## Exact archived configuration and input receipts


### S2_flank.json
SHA-256 4c1163e2ab8bfbc647187603e2da042e8e5170577b311927b71cea7afd63fa71

~~~json
{
  "setting": "S2",
  "probe": "flank",
  "cfg": {
    "probe": "flank",
    "engine": "surrogate",
    "drift": "gaussian",
    "drift_sigma": 500.0,
    "shots": 1024,
    "omega": 5000.0,
    "dither_delta": 2500.0,
    "tau": 5e-05,
    "t2": 0.0002,
    "e01": 0.2,
    "e10": 0.2,
    "contrast_power": 1.0,
    "contrast_override": null,
    "drift_params": null,
    "profile": null,
    "action_scale": 3000.0,
    "action_delay": 0,
    "dac_bits": 12,
    "obs_bits": null,
    "horizon": 200,
    "burn_in": 20,
    "init_offset": 5000.0,
    "reward_width": 4000.0,
    "reward_kind": "base",
    "action_penalty": 0.01,
    "filter_features": false,
    "filter_sigma": null,
    "filter_theta": null,
    "filter_window": 5000.0,
    "stack": 1,
    "dr": null
  },
  "assumed_params": {
    "drift": "random_walk",
    "theta": 0.0,
    "sigma": 500.0,
    "tau": 5e-05,
    "t2": 0.0002,
    "contrast_power": 1.0,
    "contrast_override": null,
    "e01": 0.02,
    "e10": 0.02,
    "omega": 5000.0,
    "dither_delta": 2500.0
  },
  "episodes": 1000,
  "seed_base": 2047864103,
  "drift_stream_suffix": 1,
  "drift_sha256": "313c4fd91e6eeffc21d0f1b56103e2278bfc3f0b4be9320c1dfb62a09f206443",
  "runtime_seconds": 18.692216100000223,
  "sha256": "db88a6ffc130beb0b868cceb69ce7c2b372043551ded5f4a08a5fa344ff7ffe5",
  "plan_sha256": "46ab8a93ceaf1eff0d540918b7e9be0a9025c5b74b32f4f9072b19928dcd6d40",
  "path": "data_new/S2_flank.npz",
  "evidence_tier": "PRESPECIFIED-FOLLOWUP"
}

~~~

### S2_dither.json
SHA-256 bdc275e71d7144c47b78cea22595534a17aff0e734769af16b47ac257db17b90

~~~json
{
  "setting": "S2",
  "probe": "dither",
  "cfg": {
    "probe": "dither",
    "engine": "surrogate",
    "drift": "gaussian",
    "drift_sigma": 500.0,
    "shots": 1024,
    "omega": 5000.0,
    "dither_delta": 2500.0,
    "tau": 5e-05,
    "t2": 0.0002,
    "e01": 0.2,
    "e10": 0.2,
    "contrast_power": 1.0,
    "contrast_override": null,
    "drift_params": null,
    "profile": null,
    "action_scale": 3000.0,
    "action_delay": 0,
    "dac_bits": 12,
    "obs_bits": null,
    "horizon": 200,
    "burn_in": 20,
    "init_offset": 5000.0,
    "reward_width": 4000.0,
    "reward_kind": "base",
    "action_penalty": 0.01,
    "filter_features": false,
    "filter_sigma": null,
    "filter_theta": null,
    "filter_window": 5000.0,
    "stack": 1,
    "dr": null
  },
  "assumed_params": {
    "drift": "random_walk",
    "theta": 0.0,
    "sigma": 500.0,
    "tau": 5e-05,
    "t2": 0.0002,
    "contrast_power": 1.0,
    "contrast_override": null,
    "e01": 0.02,
    "e10": 0.02,
    "omega": 5000.0,
    "dither_delta": 2500.0
  },
  "episodes": 1000,
  "seed_base": 2047864103,
  "drift_stream_suffix": 1,
  "drift_sha256": "313c4fd91e6eeffc21d0f1b56103e2278bfc3f0b4be9320c1dfb62a09f206443",
  "runtime_seconds": 27.586503300000004,
  "sha256": "3bdc894a1b2b1883ba2c388c022e9ce36c14ceda43e01c000dda49a142680a10",
  "plan_sha256": "46ab8a93ceaf1eff0d540918b7e9be0a9025c5b74b32f4f9072b19928dcd6d40",
  "path": "data_new/S2_dither.npz",
  "evidence_tier": "PRESPECIFIED-FOLLOWUP"
}

~~~

