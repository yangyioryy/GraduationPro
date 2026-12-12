# Independent scale-stability review — 2026-12-12

## Summary

Approved with one nonblocking diagnostic-label suggestion; no blocking correctness or compatibility regression found in the reviewed diff against `852d713`.

## Scope

Reviewed `dataloader/dataloader.py`, `inference.py`, `models/factory.py`, `models/mssnet_paper.py`, `options.py`, `train_interface.py`, the new `tests/test_scale_stability.py`, and `docs/progress/scale-stability-server-training.md`. Production code and existing review documents were not edited. No implementation-history documents were used to establish correctness.

## Findings

[Suggestion] `train_interface.py:345` — Scope label does not disclose validation truncation

Detail: Newly emitted `scope="full_validation"` is also written when `max_batches` stops validation early, or when the loader was created with a record limit. The documented smoke run uses those limits. Counts and entropy arithmetic are correct, but a consumer relying on this scope string can mistake partial-fold diagnostics for full-fold evidence. This is new metadata ambiguity, not a regression in the existing aggregation arithmetic.

Fix: Prefer `scope="evaluated_validation_records"`, or include explicit batch/record-limit metadata and reserve a full-fold label for verified untruncated evaluation.

## Verification

- `D:/miniconda3/envs/mssnet/python.exe`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`.
- New focused suite: `python -m pytest -q tests/test_scale_stability.py` — **36 passed in 6.24s**.
- Existing regression subset: `python -m pytest -q tests/test_mssnet_paper.py tests/test_paper_alignment.py tests/test_paper_integration.py tests/test_fusion_gate_norm.py tests/test_dci_input_norm.py tests/test_training_progress.py tests/test_ptbxl_data.py` — **49 passed in 8.93s**.
- Reviewed historical-default branch arithmetic and initialization order, parameter-free value normalization, fixed residual scaling, strict checkpoint reconstruction, explicit resume/inference conflicts, diagnostic hook/sink cleanup, record-weighted gate entropy, and portable metadata paths.
- Server commands are consistent with current parser and checkpoint restoration behavior: fresh arms omit checkpoint, resume uses each arm's last checkpoint, and final inference reconstructs saved architecture. Smoke limits are absent from formal comparison/inference commands.

These are CPU software checks. This review did not run server Bash commands, CUDA training, a convergence study, or a ResNet performance comparison. No improved model performance is asserted.
