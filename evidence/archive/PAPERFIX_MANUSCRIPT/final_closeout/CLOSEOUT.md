# RMIPR–QRC final closeout

**Completed 6 December 2026, approximately 08:03 IST.** Elapsed wall time was approximately **12 minutes**, including read-only discovery beginning around 07:51 IST. Execution phases have recorded start, end, exit status, and duration. All three requested tasks passed. No requested task is blocked, skipped, or partial. The final process check found zero active closeout jobs. [Execution log](COMMANDS.log)

| Task | Status | Verified deliverables |
| --- | --- | --- |
| 1. Targeted S2 readout calibration | **PASS** | [Hashed control plan](S2_CONTROL_PLAN.md) · [Results and interpretation](S2_CONTROL_RESULTS.md) · [Follow-up CSV](s2/s2_readout_calibration_followup.csv) · [Array and sidecar receipts](s2/verified_result.json) |
| 2. Manuscript figure and table replay | **PASS** | [Replay instructions and evidence checks](REPLAY.md) · [Figure 1 PDF](replay/figures/figure1_probe_comparison_double.pdf) · [Figure 2 PDF](replay/figures/figure2_joint_grid_double.pdf) · [Figure 3 PDF](replay/figures/figure3_lock_tolerance_double.pdf) · [Original FIX‑5 comparison CSV](replay/tables/flank_followup.csv) |
| 3. Claim-to-evidence audit | **PASS** | [Claims ledger](CLAIMS_LEDGER.md) |

Paths in this handoff are relative to C:\Projects\PAPERFIX_MANUSCRIPT\final_closeout. The six PDF/PNG figure pairs are under replay\figures, the six captions under replay\captions, and the comparison tables under replay\tables. All 18 figure/caption files matched the archive byte for byte. All 144 original flank table rows reconciled numerically. [Figure hashes and checks](replay/figure_verification.json) · [Flank replay check](replay/original_flank_verification.json)

## S2 result at ±1 kHz

| Dither minus fixed flank | Lock difference, pp | Paired 95% percentile interval, pp |
| --- | ---: | ---: |
| Original 2% assumed readout | +65.24 | +64.61 to +65.87 |
| Calibrated 20% assumed readout | +0.06 | −0.03 to +0.14 |
| Calibrated gap minus original gap | −65.18 | −65.82 to −64.55 |

For this Bayesian tracker in S2, calibrating only the assumed readout probabilities narrowed the gap by 65.18 percentage points, indicating that readout-model mismatch contributed to the original gap. The direction of any remaining gap is inconclusive. The intervals are conditional on S2 and the fixed tracker configurations. New episode outputs comprise exactly the two calibrated arms, both with drift hashes matching the original indexed streams. [Intervention and pairing checks](s2/intervention_check.json)

## Sealed inputs and exceptions

The checked protected inputs matched. Closing verification matched 100 of 100 original SHA‑256 hashes, file sizes, and last-write timestamps. Each private copy also matched its baseline SHA‑256. Archived task code was executed from private verified copies inside this directory. The run used private temporary and cache paths, disabled Python bytecode writes, and recorded no write-boundary exception. The host had no filesystem sandbox enforcing this boundary. Restriction relied on reviewed copied code, checked paths, and an in-process audit guard. [Preflight inventory](protected_inputs_preflight.csv) · [Closing verification](protected_inputs_closeout.csv)

The first S2 launch reached the pre-episode checks but failed to serialize a NumPy integer into the intervention receipt. The new wrapper converted that receipt value to a native integer. The check ran once more and passed before any simulation episode started. [Exceptions log](EXCEPTIONS.jsonl)

The two existing FIX‑5 Git-state findings are carried forward as historical provenance. They concern the parent repository’s extra ref and a tracked-status baseline discrepancy in the independent checkout. Repository metadata and upstream recomputation of the retrospective figure tables are outside this pass’s verification scope. [FIX‑5 integrity alert](inputs/PAPERFIX_MANUSCRIPT/run2/docs/INTEGRITY_ALERT.md) · [Exact historical reconciliation](inputs/PAPERFIX_MANUSCRIPT/run2/logs/integrity_reconciliation.json)

