# Independent weighted BCE review — 2026-12-13

## Summary

Approved. Reviewed implementation against base `0cee70e` through final source HEAD `137fb7ef4a9906cd54e43f5ef584179355813803` (implementation `b376196`, delivery follow-up `137fb7e`).

## Findings

No issues found.

## Review scope and verification

- Inspected `options.py`, `utils/paper_loss.py`, `train_interface.py`, `inference.py`, `tests/test_weighted_bce.py`, the Bash launcher, the server guide, and the follow-up `.gitattributes` rule. Checked the brief/design contracts and the existing metadata-selection and checkpoint paths.
- Positive terms alone receive the capped frequency-derived weights under the existing mean reduction. Saturated-logit formula/gradient tests compare against both a manual stable formula and the Torch reference. Power zero constructs the original unweighted loss and preserves exact loss/gradient equality without frequency reads.
- Frequency construction selects eligible supported-label training metadata in folds 1–8 before loader truncation; held-out mutation cannot affect it. Resume takes the persisted vector directly. Training and inference share schema validation, five-class boundary checks and explicit loss/power conflict rejection; preset defaults cannot override saved configuration. Old plain BCE and paper paths remain compatible, and weighted inference retains raw logits/sigmoid.
- Saved weighted schema requires all provenance, cap, frequency and weight fields, validates numeric shape/range/finiteness and formula consistency, and rejects unknown fields. The launcher preserves the full experiment controls without smoke limits, reserves fresh output atomically, uses unique external logs and pipefail, restricts resume to its own canonical `last.pt`, and checks metadata/prior/CUDA before launching. Dry-run and CPU CUDA-rejection paths are exercised. The final guide uses the concrete server path and includes tmux instructions; Bash files are forced to LF on checkout.
- Independently ran `D:/miniconda3/envs/mssnet/python.exe -m pytest tests/test_weighted_bce.py -q` with OMP/MKL threads set to 2: **45 passed in 7.62s**. Independently ran the full suite under the same environment: **245 passed in 55.57s**. Focused tests exercise Git Bash syntax and fresh/resume/no-overwrite guards.
- Inspected, but did not rerun, parent-produced `runs/weighted-bce-20261213/verification/latest.json`: bounded real 5000-point CPU fresh/resume/inference, exact saved vector roundtrip, finite fullwidth loss and 103 gradient tensors, and two historical BCE checkpoints with bitwise-equal outputs and unchanged hashes. These are software checks, not performance evidence.

No server training, CUDA training, performance measurement, fold-10 tuning, source changes, staging or commits were performed by this reviewer. Unrelated workspace changes were excluded.
