# MSS-Net PTB-XL Technical Design

## 1. Summary

Replace the copied 26-class dataset template with a deterministic PTB-XL pipeline using `ptbxl_database.csv`, `scp_statements.csv`, WFDB `records500`, diagnostic-superclass labels in the fixed order `NORM`, `MI`, `STTC`, `CD`, `HYP`, and official patient-respecting folds 1-8/9/10. Move the existing `MSS_net` implementation into `models`, expose a five-logit model factory, make training and checkpoint resume explicit behind a `main()` entry point, and add a separate test-split inference command that writes per-record probabilities/predictions plus aggregate JSON metrics. Keep the model architecture unchanged unless a verified shape/runtime defect requires a narrow fix; make sample length, record limits, device, and worker count configurable so a real CPU smoke run is bounded. Remove copied models/utilities only after imports and tests prove they are unused.

## 2. Affected Modules

| Path | Change | Impact |
|---|---|---|
| `dataloader/dataloader.py` | Replace nonexistent `dataset/*.csv` and MATLAB loading with PTB-XL metadata parsing, diagnostic label aggregation, WFDB signal loading, normalization, deterministic crop/pad, and fold-specific `DataLoader` construction. | Defines the dataset/batch contract consumed by training and inference. |
| `dataloader/__init__.py` | Export the PTB-XL dataset and loader factory functions. | Keeps imports stable for entry points/tests. |
| `models/MSS_net.py` (new) | House `DropPath`, `ModernECGBlock`, `ECGPositionalEmbedding`, `RefinedCrossScaleViT`, `FPNFusion`, `Query2Label_Head`, and `MSS_net` from root `MSS_net.py`; apply only tested runtime fixes. | Canonical model import path. |
| `models/__init__.py` | Export `MSS_net`; retain copied architectures only while usage audit requires them. | Model factory can import one canonical class. |
| `MSS_net.py` | Convert to a compatibility re-export or delete after repository-wide import audit. | Prevents duplicate model definitions and stale imports. |
| `options.py` | Define an argparse builder with PTB-XL root/metadata/records paths, labels, folds, samples, batch size, device, seed, epochs, optimizer, checkpoint/resume, smoke record/batch limits, and output paths. | One configuration contract for train/inference. |
| `utils/model_init.py` | Make `get_arch` select `models.MSS_net` by default and pass `class_num`, input channels/leads, and optional bounded model width. | Removes 26-class/copy-template default. |
| `utils/trainer.py` | Keep BCE-with-logits training/validation semantics, make validation accumulation CPU-safe, and return serializable loss/metric arrays for checkpoint/logging. | Shared training loop behavior. |
| `utils/scores.py` | Add robust multilabel metric aggregation (macro/per-class average precision, F1/specificity at a documented threshold) with handling for absent classes. | Used by validation and inference JSON output. |
| `utils/progress.py` | Preserve generic helpers; add/adjust WFDB loading only if the loader does not own it, and avoid importing optional UI/progress dependencies during tests. | Prevents the old `.mat` assumption from leaking into the PTB-XL path. |
| `train_interface.py` | Refactor import-time script into `main(argv=None)`, deterministic seeding, device resolution, train/validation loop, resumable checkpoint schema, and bounded smoke arguments. | Runnable PowerShell/Conda training entry point. |
| `inference.py` (new) | CLI that builds the test fold, loads a checkpoint on CPU/GPU, computes probabilities/predictions/metrics, and writes CSV plus JSON. | Reproducible held-out evaluation independent of training. |
| `tests/test_ptbxl_data.py` (new) | Unit tests for SCP parsing, superclass mapping, fold selection, path resolution, signal shaping, and deterministic crop/pad. | Verifies data contract without full training. |
| `tests/test_model.py` (new) | Forward/shape and finite-logit tests for a small CPU tensor; checkpoint state compatibility test. | Verifies the five-logit model contract. |
| `tests/test_metrics_and_io.py` (new) | Metric edge cases and inference CSV/JSON schema tests using synthetic logits/records. | Verifies machine-readable evaluation output. |
| `README.md` (new or existing documentation target) | Document `mssnet` environment setup, dependency installation, CPU smoke train/inference, full training commands, checkpoint/output locations, and non-clinical scope. | Reproducible operator instructions. |
| copied `models/Res*.py` and unused utility code | Remove only after `rg` import audit and tests show no remaining references. | Cleanup without breaking compatibility. |

The dataset itself is read-only. Its confirmed fields are `strat_fold`, `filename_hr`, `scp_codes` in `ptbxl_database.csv`; superclass lookup comes from `scp_statements.csv` (`diagnostic`, `diagnostic_class`). WFDB headers under `records500` report 12 leads at 500 Hz.

## 3. Data Flow

```text
ptbxl_database.csv + scp_statements.csv
              |
              v
  parse scp_codes with ast.literal_eval
  map diagnostic SCP codes -> {NORM, MI, STTC, CD, HYP}
              |
  select strat_fold 1-8 / 9 / 10
              v
  resolve filename_hr below dataset root
  wfdb.rdsamp(record) -> [time, 12] -> transpose [12, time]
  per-lead finite z-score -> deterministic crop/pad to samples
              v
  DataLoader batch: inputs float32 [B, 12, samples], targets float32 [B, 5], record ids
              |
              +--> MSS_net (adds channel dimension) -> logits [B, 5]
              |       BCEWithLogitsLoss during train/validation
              |
              +--> sigmoid -> probabilities -> threshold -> predictions
                      metrics + per-record CSV + summary JSON
```

Training uses only folds 1-8, validation only fold 9, and inference only fold 10. A fixed seed must govern metadata ordering, loader shuffling, and any training crop; validation/test preprocessing must be deterministic. A smoke limit may cap records/batches after fold selection, but must be explicit in output metadata.

## 4. API Changes

- `dataloader.load_ptbxl_metadata(root, labels=DEFAULT_LABELS) -> pandas.DataFrame`: returns one row per record with `ecg_id`, `patient_id`, `strat_fold`, resolved `record_path`, and float32 label columns or a `target` vector.
- `dataloader.aggregate_diagnostic_labels(scp_codes, statement_table, labels=...) -> numpy.ndarray`: parse a dict/string safely; unknown/non-diagnostic codes contribute zero; output order is fixed and length five.
- `dataloader.PTBXLDataset(metadata, samples, mode, seed, ...)`: `__getitem__` returns `(inputs, targets, record_id)` where inputs are `[12, samples]` and targets are `[5]`; training crop may be seeded, validation/test crop is deterministic.
- `dataloader.create_dataloaders(config) -> (train_loader, valid_loader, test_loader or factory)`: folds are selected by explicit constants, with no random split.
- `models.MSS_net(nOUT=5, in_ch=1, base_dim=64) -> torch.nn.Module`: accepts `[B, 12, T]` or `[B, 1, 12, T]`, returns logits `[B, 5]`. Any base-width option must preserve attention-head divisibility and be covered by tests.
- `utils.model_init.get_arch(opt)`: defaults to `MSS_net`, passes configured class count/width, and rejects class counts inconsistent with the label list.
- `train_interface.main(argv=None)`: callable CLI entry point; checkpoint fields must include `model`, `optimizer`, `scheduler`, `epoch`, `best_metric`, label order, input/sample configuration, and seed.
- `inference.main(argv=None)`: accepts checkpoint, dataset root, split/fold (default 10), threshold, device, and output paths; writes `<output>.csv` with record id, five probabilities, five predictions and `<output>.json` with split/count/config/aggregate and per-class metrics.

## 5. Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|---|---:|---:|---|
| PyTorch/WFDB/scikit-learn dependencies are absent from `mssnet` (brief confirms no PyTorch currently). | High | High | Document installation in `mssnet`; fail with an actionable dependency message; run all verification in that environment only. |
| Existing `MSS_net` attention/memory cost is large on CPU. | High | High | Add bounded `samples`, record/batch limits and optional width; run shape smoke before training; never claim convergence. |
| Model shape defect appears for short smoke lengths or non-default widths. | Medium | High | Test default and smoke shapes; constrain width to values divisible by eight; make only narrow, evidence-backed fixes. |
| SCP codes are serialized dicts and may contain unknown/non-diagnostic statements or missing values. | Medium | Medium | Use `ast.literal_eval`, explicit diagnostic mapping, fixed label order, and unit tests for malformed/empty cases. |
| `wfdb.rdsamp` path conventions differ between relative metadata paths and Windows paths. | Medium | High | Resolve with `Path(root) / filename_hr`, normalize separators, and test one real record/header. |
| Random crops make validation/test metrics irreproducible. | Medium | High | Deterministic center crop or seeded index crop outside training; record seed/preprocessing in JSON. |
| Checkpoints from the copied template have incompatible keys/shapes. | High | Medium | Validate checkpoint metadata/state keys and provide a clear incompatibility error; resume only MSS-Net checkpoints. |
| A copied model/utility is removed while an indirect import remains. | Medium | Medium | Run `rg` import audit, focused tests, and a clean import of train/inference before deletion. |
| Aggregate average precision is undefined when a smoke subset lacks positives for a class. | High | Medium | Return NaN/null per-class values with a documented macro policy; do not silently substitute a fabricated score. |

## 6. Implementation Order (with Task IDs and Scope)

T1: Define PTB-XL configuration and dependency contract
  Files: `options.py`, `README.md`
  Functions/Classes: `Options`, parser construction, documented command examples
  Dependencies: none
  Parallelizable: yes (with T2 and T4; no shared functions)
  Verification: parser defaults show five labels, folds `1-8/9/10`, CPU-safe device selection, and smoke limits; README commands are PowerShell-compatible.

T2: Implement metadata, labels, WFDB loading, and deterministic dataset
  Files: `dataloader/dataloader.py`, `dataloader/__init__.py`, optionally `utils/progress.py`
  Functions/Classes: `load_ptbxl_metadata`, `aggregate_diagnostic_labels`, `PTBXLDataset.__getitem__`, `create_dataloaders`
  Dependencies: T1 for option names
  Parallelizable: yes (with T3 and T4)
  Verification: `tests/test_ptbxl_data.py` checks all five labels, official fold membership, one real `records500` record shape `[12, samples]`, finite values, and deterministic eval preprocessing.

T3: Relocate and validate MSS-Net model
  Files: `models/MSS_net.py`, `models/__init__.py`, `MSS_net.py`, `utils/model_init.py`
  Functions/Classes: all MSS-Net helper classes, `MSS_net.forward`, `get_arch`
  Dependencies: T1 for class/width options
  Parallelizable: yes (with T2 and T4)
  Verification: `tests/test_model.py` runs CPU forward on smoke shape and asserts logits `[B,5]`, finite values, and a loadable saved state dict; compatibility re-export/import audit passes.

T4: Harden metrics and trainer contracts
  Files: `utils/trainer.py`, `utils/scores.py`, `utils/tensorboard.py`
  Functions/Classes: `base_train`, `base_valid`, metric aggregation functions, `Writer`
  Dependencies: T1 and T2 batch contract
  Parallelizable: yes (with T2 and T3)
  Verification: synthetic multilabel batches produce finite BCE loss; absent-positive classes are represented as documented null/NaN; validation returns CPU arrays.

T5: Refactor training entry point and checkpoint/resume
  Files: `train_interface.py`
  Functions/Classes: `main`, seed/device setup, epoch loop, checkpoint save/load
  Dependencies: T2, T3, T4
  Parallelizable: no
  Verification: one or two bounded CPU epochs complete, validation metrics are recorded, checkpoint contains model/optimizer/scheduler/config state, and a second run resumes at the next epoch.

T6: Add independent inference/evaluation command
  Files: `inference.py`
  Functions/Classes: `main`, checkpoint loader, prediction writer, metric summary
  Dependencies: T2, T3, T4, T5 checkpoint schema
  Parallelizable: no
  Verification: load the smoke checkpoint on CPU using fold 10; write nonempty CSV and JSON with five probabilities/predictions, record IDs, split/fold/config, and metric fields.

T7: Add focused automated tests
  Files: `tests/test_ptbxl_data.py`, `tests/test_model.py`, `tests/test_metrics_and_io.py`, `tests/conftest.py`
  Functions/Classes: fixtures and tests corresponding to T2-T6
  Dependencies: T2, T3, T4, T6
  Parallelizable: no
  Verification: `python -m pytest -q` in `mssnet`; tests must run without GPU and use tiny synthetic data except the explicitly bounded real-record loader check.

T8: Execute documented CPU smoke train/inference and record evidence
  Files: `docs/progress/workflow-state.md`, `README.md` (results/commands only)
  Functions/Classes: none
  Dependencies: T5, T6, T7
  Parallelizable: no
  Verification: clean `mssnet` environment commands, exit-success train/inference, checkpoint and CSV/JSON existence, and explicit runtime/device/record counts; do not report full convergence.

T9: Audit and remove proven-unused copied files
  Files: copied `models/Res*.py`, unused utility modules, stale imports
  Functions/Classes: repository-wide import references
  Dependencies: T7 and T8
  Parallelizable: no
  Verification: `rg` finds no live imports; clean test/import/smoke commands pass from a fresh checkout.

### Open ambiguities to resolve during implementation

- The brief requires PyTorch/WFDB installation but does not pin versions or provide an environment file; the implementer must use versions compatible with the existing `mssnet` Python and document the exact successful install command.
- The brief does not mandate a crop policy for records longer than `samples`; use center crop for validation/test and seeded random crop for training unless a project decision says otherwise, and record that choice in the CLI help/JSON.
- The exact smoke bounds (record count, batch size, sample length, epoch count) are unspecified; choose the smallest real-data run that exercises forward, backward, checkpoint, resume, and inference, then document the values rather than treating them as model-quality results.
- It is unspecified whether legacy architecture files are public compatibility APIs; retain them until the import audit and tests establish that cleanup is safe.
