# MSS-Net PTB-XL Training and Inference Brief

## Goal

Turn the copied repository template into a focused, runnable PTB-XL project that trains `MSS_net` on the local 500 Hz ECG records and performs reproducible inference on the held-out test split.

## In Scope

- Use only the `mssnet` Conda environment for dependency installation, training, tests, and inference.
- Read PTB-XL metadata from `datasets/ptb-xl-1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3` and signals from its `records500` directory.
- Default task: five diagnostic-superclass multilabel outputs: `NORM`, `MI`, `STTC`, `CD`, and `HYP`.
- Use the official patient-respecting `strat_fold` split: folds 1-8 for training, fold 9 for validation, and fold 10 for testing.
- Move the network into the `models` package, preserving the `MSS_net` architecture unless a concrete runtime defect must be fixed.
- Replace or adapt the copied dataloader, training utilities, options, and entry points so they match PTB-XL and MSS-Net.
- Add a separate inference/evaluation entry point that loads a checkpoint, reports multilabel metrics, and writes per-record probabilities/predictions.
- Add focused tests and run a CPU smoke-training/inference path in the local environment.
- Remove copied model or utility files only when they are proven unused by the final project.
- Document exact PowerShell/Conda commands for smoke runs and full training.

## Out of Scope

- Medical or clinical validation of the model.
- External-dataset validation.
- Fabricating a full-convergence result when the available machine has no detected NVIDIA driver and only CPU execution is available.
- Changing the classification target away from PTB-XL diagnostic superclasses without user confirmation.

## Current Constraints

- `mssnet` resolves to `D:\miniconda3\envs\mssnet\python.exe` but currently has no PyTorch installation.
- No `nvidia-smi` command or NVIDIA driver is detected, so verification must be CPU-compatible.
- The dataset includes the required `ptbxl_database.csv`, `scp_statements.csv`, and `records500` files.
- The copied training template currently assumes an unrelated 26-class dataset and cannot be used unchanged.

## Acceptance Criteria

1. A clean checkout plus the documented `mssnet` environment setup can load PTB-XL records and construct deterministic official train/validation/test splits.
2. `MSS_net` accepts a PTB-XL batch and returns logits shaped `[batch_size, 5]`.
3. A bounded smoke training run completes, saves a resumable checkpoint, and records validation metrics.
4. The inference command loads that checkpoint, evaluates the test split, and writes a machine-readable prediction file.
5. Automated tests cover label mapping, split selection, signal shaping, model forward behavior, checkpoint loading, and metric/output basics.

## Confirmed Decisions

- Use the five diagnostic-superclass labels and official folds 1-8/9/10.
- Run a real bounded CPU smoke-training and inference verification locally, while also providing a full-training command for suitable hardware.
- Confirmation received on 2026-12-02.
