# Tier 0 integrity alert

- start: 5 finding(s). Exact paths, expected state and observations are in [the audit log](../logs/integrity_start.json).

- after_raw: 5 finding(s). Exact paths, expected state and observations are in [the audit log](../logs/integrity_after_raw.json).

- after_hill: 5 finding(s). Exact paths, expected state and observations are in [the audit log](../logs/integrity_after_hill.json).

- start: 2 finding(s). Exact paths, expected state and observations are in [the audit log](../logs/integrity_start.json).

- finish: 2 finding(s). Exact paths, expected state and observations are in [the audit log](../logs/integrity_finish.json).

## Reviewed comparisons

The audit logs preserve the raw baseline comparisons. Review corrected archival HEAD newline differences and an invalid comparison of a generated README's digest with its source report.

| Finding | Protected path | Evidence |
| --- | --- | --- |
| Git refs differs | C:\Projects\.git | 1 additional and 0 omitted entries. Additional ref: refs/codex/turn-diffs/captures/1796518709147/e0f0f97d-abd9-4681-a121-1b1a145774b8/base 35e95c7703dacb47deb9ec41db24e278b4358b2d. |
| Git tracked_status differs | C:\Projects\_AUDIT_INDEPENDENT_20261127\github_fresh\.git | 0 additional and 82 omitted entries. Observed 0 tracked changes. The older preservation snapshot also recorded a clean checkout. |

[Exact finding reconciliation](../logs/integrity_reconciliation.json)
