# EXP1220 independent review

## Summary

Approved. Reviewed the production diff from `effc5a9` through `1d04b13`, the focused tests, the final launcher, and the UTF-8 server runbook against the approved experiment brief and design.

## Findings

No issues found in the final revision. The reported runbook directory-creation and missing environment-variable issues were corrected before approval.

## Verification

- Independently ran `D:/miniconda3/envs/mssnet/python.exe -m pytest tests/test_experiments_1220.py -q`: **19 passed**.
- Loaded the historical paper implementation directly from `effc5a9` and compared identically seeded old/new models at revisions 1 and 2, with historical global dropout 0 and 0.15. State keys, initial weights, training outputs, and post-forward RNG states were exactly equal in all four cases.
- Audited strict checkpoint reconstruction, historical field migrations, restored global dropout, explicit resume conflicts, normalized DCI bypass and inactive gradients, backbone-only dropout placement, and baseline construction without clinical priors.
- Independently ran Git Bash syntax validation and fresh baseline/dropout dry runs. Confirmed resume emits only runtime options and its checkpoint, and rejects nonempty fresh output, path traversal, extra arguments, and a checkpoint from another output directory.
- Re-read the final runbook: recommended existing-server flow exports all required paths, creates one tmux session, uses explicit controlled GPU-smoke settings, and provides checkpoint-based recovery and validation-only model selection guidance.

The coordinator additionally reports the full suite passing (164 tests), real-record 5000-sample CPU fresh/resume/inference checks for all three modes, and full-width historical checkpoint prediction parity. Those are coordinator evidence, not additional reviewer executions. No GPU/server training was performed by this review; approval concerns implementation correctness rather than model performance or server memory capacity.
