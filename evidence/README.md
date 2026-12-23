# RMIPR–QRC reproducibility and provenance

This branch carries the source evidence supporting the [main writing package](https://github.com/Akash-Kishore/Quantum_Resonator_Control/tree/main) and the [mapped supplement](https://github.com/Akash-Kishore/Quantum_Resonator_Control/tree/codex/qrc-supplement/supplement).

| Record | Location |
| --- | --- |
| Corrected publication export bundle | [QRC_Verified_Manuscript_Figures.zip](figures/QRC_Verified_Manuscript_Figures.zip) |
| Frozen lock data and hill comparison | [Portable raw-data map with SHA‑256](manifests/sealed_paths.csv), [sealed inputs](raw/sealed), [original sealed-input manifest](archive/PAPERFIX_MANUSCRIPT/run2/logs/sealed_input_manifest.csv) |
| Original and calibrated flank follow-ups | [Portable paired-array map with SHA‑256](manifests/followup_paths.csv), [original arrays](archive/PAPERFIX_MANUSCRIPT/run2/data_new), [calibrated arrays, sidecars and receipts](archive/PAPERFIX_MANUSCRIPT/final_closeout/s2) |
| Claims and version boundaries | [Closeout](archive/PAPERFIX_MANUSCRIPT/final_closeout/CLOSEOUT.md), [claims ledger](archive/PAPERFIX_MANUSCRIPT/final_closeout/CLAIMS_LEDGER.md), [archived replay](archive/PAPERFIX_MANUSCRIPT/final_closeout/replay), [FIX‑5 report](archive/PAPERFIX_MANUSCRIPT/run2/docs/FINAL_REPORT.md), [interval reconciliation](archive/PAPERFIX_MANUSCRIPT/run2/tables/bootstrap_reconciliation.csv) |
| Audit provenance | [Preflight protected inputs](archive/PAPERFIX_MANUSCRIPT/final_closeout/protected_inputs_preflight.csv), [closeout protected inputs](archive/PAPERFIX_MANUSCRIPT/final_closeout/protected_inputs_closeout.csv), [historical Git reconciliation](archive/PAPERFIX_MANUSCRIPT/run2/logs/integrity_reconciliation.json) |
| Analysis and plotting source | [FIX‑5 code snapshot](archive/PAPERFIX_MANUSCRIPT/run2/code), [snapshot commit](archive/PAPERFIX_MANUSCRIPT/run2/code-commit.txt), [closeout wrappers](archive/PAPERFIX_MANUSCRIPT/final_closeout), [upstream plotting sources](archive/PAPERFIX_FIGS/code) |

The branch includes 1,298 sealed result/metadata pairs for the two main probes, 25 hill pairs, the additional mapped failure-example source, nine original Bayesian flank arrays and two calibrated S2 arrays. The portable manifests resolve the files in this checkout. The original receipts, reports and scripts retain historical paths and may refer to their former local workspace or private verification copies. The archived scripts reflect that environment. The saved-data package supplies the figures and aggregates without rerunning training or simulations.

The 18 archived replay exports and captions document the old figure versions. Use the corrected bundle or the exports on main for manuscript layout.

The archived `T1_Z1_contrasts.csv` under `archive/PAPERFIX/tables` keeps the first published C‑7 and C‑8 values, which are invalid. Use the [corrected table](../paper/results/T1_Z1_contrasts.csv) and its [correction note](../paper/results/T1_Z1_CORRECTION.md).
