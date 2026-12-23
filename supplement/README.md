# RMIPR–QRC supplement

This branch adds the supplement to the [writing package](https://github.com/Akash-Kishore/Quantum_Resonator_Control/tree/main). The figure PDFs and companion PNGs are the mapped publication exports. The captions describe the displayed estimates. The normalized manuscript tables and additional plot-source tables are both included.

| Item | Display | Tables |
| --- | --- | --- |
| Ramsey IQ retained-width comparisons | Table only | [Width sensitivity](tables/ramsey_iq_width_sensitivity.csv), [grid cells](tables/ramsey_iq_grid_cells_all.csv) |
| Nominal transfer | [PDF](figures/transfer_matrix.pdf) | [Transfer contrasts](tables/T3_Z2A_transfer.csv), [transfer matrix](tables/T4_transfer_matrix.csv) |
| Observation and reward gradients | [PDF](figures/gradient_interaction.pdf) | [Factorial cells](tables/tier2_B_2x2.csv), [factorial contrasts](tables/tier2_B_factorial.csv), [plotted simple effects](plot_sources/final_B_simple_effects.csv), [per-seed results](plot_sources/results_master_tier2.csv) |
| V3 alignment | [PDF](figures/v3_alignment.pdf) | [Per-seed outcomes](tables/final_C_V3_per_seed.csv), [identity controls](tables/v3_identity_controls.csv), [paired results](plot_sources/final_C_paired.csv), [environment-fixed results](plot_sources/tier2_C_environment_fixed.csv) |
| Advancing-reset retraining | [PDF](figures/advancing_retraining.pdf) | [Paired results](tables/tier2_D_paired.csv), [checkpoint selection](tables/final_D_checkpoint_selection.csv) |
| Selected lock failures | [PDF](figures/failure_examples.pdf) | [Example selection](plot_sources/failure_example_selection.csv), [taxonomy totals](tables/taxonomy_totals.csv), [counts by configuration](tables/taxonomy_by_config.csv) |
| Aer implementation checks | [A1 PDF](figures/a1_implementation.pdf), [A2 PDF](figures/a2_implementation.pdf) | [A1 measurements](tables/tier2_A1_fidelity.csv), [A2 paired results](tables/tier2_A2_paired.csv), [A2 conditional episode intervals](tables/tier2_A2_conditional_episode_intervals.csv) |

See [captions](captions), [protocols](protocol), [figure and table receipts](provenance), and the [reproducibility branch](https://github.com/Akash-Kishore/Quantum_Resonator_Control/tree/codex/qrc-reproducibility/evidence). Treat the gradient interaction as exploratory inference on archived labels, the failure examples as descriptive, and A1/A2 as nominal simulator implementation checks.

The three `rl__dither__DR` and `rl__dither__DRcurr` rows in [counts by configuration](tables/taxonomy_by_config.csv), and the [taxonomy totals](tables/taxonomy_totals.csv), were recalculated on 23 December 2026. Those models had first been evaluated under randomized conditions. All 2,058 of their evaluations were repeated with randomization off, including the 1,000-episode nominal evaluation that the [correction note](../paper/results/T1_Z1_CORRECTION.md) for contrasts C-7 and C-8 leaves out.

| Quantity | First published | Corrected |
| --- | ---: | ---: |
| Failed episodes, of 3,259,500 | 1,454,356 | 1,436,709 |
| Failures classified from a stored trace | 78,105 (5.37%) | 78,301 (5.45%) |

The three rows cover 359,800 episodes. Their counts are a post-hoc re-evaluation, not the original sealed evaluation. All other rows are unchanged.
