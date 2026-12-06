# Quantum Resonator Control (ARCS / QRC)

A simulation-based research project exploring frequency tracking in drifting quantum-resonator models. Resonance can shift with disturbances, so a controller must infer the direction and magnitude of detuning from measurements and adjust its drive frequency.

## Research question

Rather than assuming reinforcement learning is superior, the project compares how the sensing strategy, observation model and controller affect frequency lock. It explores proportional-integral-derivative (PID), hill-climbing, Bayesian tracking and proximal policy optimization (PPO), using single-point Rabi, dither and Ramsey I/Q probes.

## Pipeline and contents

| Directory | Contents |
| --- | --- |
| [qstudy/](qstudy/) | Training, evaluation, simulated environments and measurement engines, classical controllers, statistics, frozen configurations |
| [analysis_artifacts/](analysis_artifacts/) | Tables, figures, trajectories, failure taxonomy, analysis utilities and archival verification records |
| [model_checkpoints/](model_checkpoints/) | Curated trained-policy checkpoint pairs |
| [prompts/](prompts/) | Historical task specifications and development records |

Start with [the archival project state](analysis_artifacts/RESUME_CARD.md), [table captions](analysis_artifacts/tables_paper/CAPTIONS.md) and [verification report](analysis_artifacts/VERIFY_FINAL_20261118.md). The repository includes a curated snapshot of the frozen study, not the full sealed dataset, database, raw simulator output or all training checkpoints.

## Current status and interpretation

The research has progressed through controller comparisons, transfer experiments, sensing and stress analyses, followed by additional verification and manuscript preparation. This GitHub snapshot does not contain every later follow-up or the full current manuscript evidence package. Historical metrics must be read with their original endpoint, comparison cohort and uncertainty unit; the original lock and near-amplitude measures are not interchangeable.

Results are conditional on the simulated environments and tested configurations. They do not establish universal controller superiority, real quantum-hardware validation, or quantum advantage. The paper is in preparation, not claimed as published or accepted.

## Reproduction

Inspect the frozen configurations and archived analysis documentation before running the training or evaluation scripts. Additional data and the matching environment are needed for full reproduction. Avoid changing frozen study inputs or overwriting evidence when experimenting.
