# EXP1220 implementation design

## 1. Summary and approved boundary

Implement three fresh, controlled experiments using the existing PTB-XL data, loss, optimizer, checkpoint, metrics and inference pipeline. Add a conventional 1D ResNet18, independent opt-in paper-backbone dropout, and a normalized DCI bypass. Preserve historical paper numerics, parameter names and checkpoint migrations. No threshold calibration, full local training, server execution or unrelated refactor is included. User approval is already recorded in `experiment-brief-1220.md`; proceed through implementation, tests, review and local real-record smoke without another design approval.

One coder should own overlapping production files sequentially. The old `docs/progress/design.md` remains untouched.

## 2. Affected modules and concrete APIs

### `models/resnet1d.py` (new)

- `BasicBlock1D(in_channels, out_channels, stride=1)`: two kernel-3 Conv1d layers (padding 1, bias false), BatchNorm1d, ReLU; projection shortcut Conv1d(kernel 1, stride) plus BatchNorm when shape changes. ReLU after residual addition.
- `ResNet1D18(nOUT, base_dim=64)`: kernel-7 Conv1d stem from 12 channels (stride 2, padding 3), BatchNorm, ReLU, kernel-3 maxpool (stride 2, padding 1); four stages with [2,2,2,2] blocks and widths [base_dim,2x,4x,8x], first-block strides [1,2,2,2]; adaptive average pool and Linear(8*base_dim,nOUT). No sigmoid, prior, attention, dropout or pretrained download.
- `forward(x)` accepts existing [B,12,L] and [B,1,12,L] input contracts, rejects invalid lead/channel dimensions, returns [B,nOUT] raw logits. Retain configurable base_dim for fast tests; server baseline uses 64.

### `models/mssnet_paper.py`

- Extend `MorphologyBlock(dim, dropout=0.0, backbone_dropout=0.0)` with a second parameter-free `nn.Dropout(backbone_dropout)` applied to the existing residual branch after existing `self.dropout`, before residual addition. Preserve `self.dropout` and its historical meaning. With new p=0, operations/numerics and RNG consumption remain unchanged; no random module initialization or parameters are added. If historical global p and new p are both nonzero, both independently apply (document this); experiment runs have global p=0.
- Extend `MSSNetPaper(..., backbone_dropout=0.0, dci_mode="full")`, validate finite dropout in [0,1), pass backbone_dropout only to MorphologyBlock. Existing global dropout still goes to morphology, DCI attention and PGFA attention exactly as before. New option must never alter attention dropout.
- Extend `DualCrossScaleInteraction(..., dci_mode="full")`, choices full/bypass. Always construct the same saliency, attention, gate and output_norm modules in their current order. Do not remove or freeze inactive parameters: this preserves state keys and optimizer group ordering. After existing optional input normalization, bypass returns normalized rhythm, followed by existing output_norm if present. Preserve revision-1 lack of output_norm. Do not execute saliency, attention or gate in bypass; morphology need not contribute to this branch, but remains used by F2 fusion.
- Keep full-mode forward code and its diagnostics key set unchanged. Bypass diagnostics should explicitly report `dci_mode: "bypass"`, with `attention_output`, `alpha`, `saliency` set to None, rather than fabricated zero measurements. `forward_features` retains F1/F2/Frhy/F3/Vout/scale_weights. Consumers must tolerate absent measurements. Full-mode diagnostics may remain tensor-only to preserve current tests asserting exact key sets.

### `models/factory.py`

- Add `backbone_dropout=0.0, dci_mode="full"` to PAPER_DEFAULTS and validate in `_paper_config`.
- `build_model("resnet1d18", labels=..., model_config={"base_dim":64})`: strict allowlist of base_dim; no prior validation. Instantiate ResNet1D18 and attach model_name/model_config as existing branches do.
- `checkpoint_architecture`: accept explicit resnet1d18 model_name and require its model_config; no state-key guessing for this new model. Validate baseline config through a small baseline normalizer or equivalent shared logic. Preserve model-name-less legacy inference.
- For paper checkpoints, perform existing revision/prior/fusion/DCI-input migrations, then independently `setdefault("backbone_dropout",0.0)` and `setdefault("dci_mode","full")`, THEN strict exact-key completeness validation. Never fill historically required missing width/global-dropout/stride fields from fresh defaults. Existing revision consistency checks stay intact.
- Keep checkpoint format version 3; these additive model metadata fields do not change payload layout. Strict load remains mandatory for every architecture.

### `options.py`, `train_interface.py`, `inference.py`

- Extend --model choices with resnet1d18. Do not add a preset: fresh baseline uses `--model resnet1d18 --loss bce` with explicit common training settings.
- Add `--backbone-dropout` (float, default 0) and `--dci-mode` (full/bypass, default full). Reject nonfinite/out-of-range dropout. Paper-only explicit nondefault switches on other models should fail clearly rather than silently claim to run an ablation.
- `architecture_config(args)`: legacy/baseline only base_dim; paper includes new fields. Replace unconditional global dropout=0 with `getattr(args,"dropout",0.0)` to preserve restored historical global p. Do not expose a new global-dropout CLI flag; this existing metadata is not the new experiment control.
- `restore_resume_options`: restore saved global dropout to args as well as new architecture fields; currently it deliberately excludes dropout. Saved values override implicit preset defaults; explicit conflicting --model, --backbone-dropout, --dci-mode etc. fail. Existing --preset equality check cannot support explicit `--preset legacy --model resnet1d18`; baseline launcher therefore uses no preset. Test no-preset baseline resume and paper-preset paper resume explicitly. Do not compare loss to model name or infer that paper preset requires saved paper loss: explicit saved BCE paper runs must remain resumable.
- Preserve restoring optimizer/scheduler/early-stop state and RNG. Final saved run config must use restored architecture (including old global p), not accidentally reconstitute new defaults. Consider assigning model_config from constructed model.model_config to ensure canonical metadata.
- Print/persist resolved backbone_dropout and dci_mode in existing run configuration/runtime output so bypass is visible without inspecting activations. No attention statistics should be invented when bypassing.
- Inference remains factory-based, requires no architecture switch and does not load an external prior for existing checkpoints. Update its description/help if currently claiming MSS-Net only. It still evaluates fold 10; no validation inference feature is added.

## 3. Data flow and controls

```
CLI -> preset resolution -> optional checkpoint option restoration
    -> existing PTB-XL loaders -> factory(model, canonical architecture)
    -> existing loss / optimizer / scheduler -> train and fold-9 validate
    -> existing best.pt / last.pt -> factory reconstruction -> fold-10 inference
```

All server runs: same labels, folds 1-8/9/10, existing per-lead preprocessing, samples=5000, seed=1234, batch=8, Adam lr=3e-4, weight decay=0, maximum 30 epochs, warmup_cosine schedule_epochs=100, existing warmup_epochs=3/start=.01/min_lr=1e-6, early-stop patience=8/min_delta=.001, selection_metric=macro_auc. “100-epoch horizon” does not mean 100 warmup epochs.

Experiment 1: baseline ResNet18 + BCE. Experiment 2: current paper configuration + backbone dropout .2 + full DCI. Experiment 3: current paper configuration + backbone dropout 0 + dci_mode=bypass, compared directly to the existing current-reference run rather than changing two factors at once relative to that reference. Current reference is prior_mode=raw, fusion_gate_norm=layernorm, dci_input_norm=layernorm, historical global dropout=0. Use these explicitly in the launcher. Paper loss retains tau=1, gamma_pos=0, gamma_neg=4, label_smoothing=.1; baseline uses BCE without logit adjustment. The existing reference is runs/paper-dci-ln-40ep (best15), whose first 23 epochs share the same schedule horizon and early-stop controls. Independent fresh initialization is required; no warm-starting from best15 for the interventions.

## 4. Server artifacts

Add `scripts/run_experiments_1220.sh` and `docs/server-experiments-1220.md` (Chinese); explicitly allow this Markdown in `.gitignore`.

Launcher: `set -euo pipefail`, quoted paths, discover repository relative to script, configurable Python/data/prior/output roots, modes baseline/dropout/dci and separate resume mode accepting checkpoint. Fresh mode rejects an existing nonempty output directory; no deletion. Validate mode/dependencies and real prior for fresh paper runs. No --checkpoint in fresh modes. Resume passes checkpoint, data root, output root/device/worker controls; avoid fresh architecture/prior/preset switches which conflict with checkpoint. Keep output directories distinct. Forward carefully bounded optional smoke controls or provide exact direct Python commands in docs. Use bash arrays, no eval.

Runbook: environment and CUDA-enabled torch verification, dependency installation, data/real prior paths and sync commands (never embed secrets), CPU/short GPU smoke, tmux launching, two priority runs then optional DCI, interruption/last.pt resume, expected artifacts and logs, hardware/memory limits, same evaluation budget and validation-only best selection. State that smoke demonstrates software execution, not model quality. Fold-10 metrics are final assessment; do not use them to choose hyperparameters or thresholds. No server job is run by this implementation task.

## 5. Focused verification and migration cases

- ResNet finite forward/BCE backward at real length and short test length, both accepted input shapes, bad-shape rejection, factory checkpoint roundtrip prediction equality, baseline train/save/resume/inference integration with no prior.
- Dropout placement: historical attention dropout remains unchanged with new p=.2; all morphology new dropout p=.2. Train stochasticity and eval equality against identical p=0 state; full backward finite. Invalid NaN/Inf/negative/1 probability rejected.
- Bypass exact F3 equals existing input-normalized rhythm followed by revision-specific output_norm. Hook inactive modules to assert not called; their grads None, active backbone/fusion/PGFA grads finite. Parameter/state keys same full vs bypass; roundtrip and explicit diagnostic None values.
- Full/default mode compare outputs and existing tensor diagnostics exactly at same state/input; preserve current revision-1/2 tests and old global-dropout semantics.
- Historical checkpoint fixtures must remove BOTH new fields when simulating pre-feature metadata. Existing tests that remove revision, prior_mode, fusion_gate_norm or dci_input_norm individually still get their corresponding historical migration even when new fields are present. Never let new defaults mask a genuinely missing required original field. Cover strict unknown keys, wrong label order and mismatched state dict.
- Resume matrix: new paper options, old missing options, old nonzero global dropout, explicit conflicting and matching values, implicit paper preset overridden by saved settings, baseline no-preset, saved BCE paper run, checkpoint scheduler horizon remains 100 when max epochs changes within bounds. Save again after resume and inspect architecture/config consistency.
- Run focused tests then full existing pytest suite once; investigate failures. Real-record small CPU smoke for each architecture/ablation (reduced batch/record/batch counts, retain meaningful configured input length), checkpoint resume and inference; isolated output folders. Record exact commands/results and partial-data caveat. A short resumed run may need increasing max epochs from 1 to 2; don't resume an already early-stopped smoke unintentionally.

## 6. Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| New architecture defaults rewrite historical global p | High | High | Restore p into args; canonical saved model_config; nonzero old-p roundtrip test |
| Bypass changes parameter ordering or seeded initialization | Medium | High | Keep all existing modules constructed in same order; branch only in forward |
| Old migration fixtures fail strict completeness | High | Medium | New setdefault migrations before exact-key validation; update only historically appropriate fixture fields |
| Preset inferred defaults override checkpoint controls | Medium | High | Restore saved values unless explicit conflict; no baseline preset |
| DCI diagnostics treated as real zero attention | Medium | Medium | Explicit None and mode marker; keep full keys unchanged |
| Fresh launcher overwrites run evidence | Medium | High | Reject existing nonempty target; dedicated resume mode |
| Test fold steers experiment selection | Medium | High | Validation-only best.pt, fixed test assessment, no threshold feature |

## 7. Ordered implementation tasks

All production tasks below are sequential, owned by one coder. Reviewer works only after production/test changes settle.

- **EXP1220-01** — ResNet model and factory integration. Files: `models/resnet1d.py`, `models/factory.py`; classes/functions: BasicBlock1D, ResNet1D18, build_model, checkpoint_architecture, build_model_from_checkpoint. Dependencies: none. Parallelizable: no. Verify forward/backward and strict factory roundtrip.
- **EXP1220-02** — Paper dropout and DCI bypass plus metadata migrations. Files: `models/mssnet_paper.py`, `models/factory.py`; classes/functions: MorphologyBlock, DualCrossScaleInteraction, MSSNetPaper, PAPER_DEFAULTS, _paper_config, checkpoint_architecture. Dependencies: 01. Parallelizable: no. Verify default parity, module hooks/gradients, probability validation and old checkpoints.
- **EXP1220-03** — CLI/resume/runtime integration. Files: `options.py`, `train_interface.py`, `inference.py`; functions: ResolvedParser.parse_args, build_parser, architecture_config, restore_resume_options, main, inference main. Dependencies: 02. Parallelizable: no. Verify explicit conflicts, preset resume, global-p preservation, baseline resume and metadata consistency.
- **EXP1220-04** — Focused regression tests. Files: new `tests/test_experiments_1220.py` and existing focused tests only if historical fixtures need updates; functions: new forward/dropout/bypass/checkpoint/resume test cases and affected historical fixtures. Dependencies: 03. Parallelizable: no. Verify focused suite then full pytest.
- **EXP1220-05** — Launcher/runbook. Files: `scripts/run_experiments_1220.sh`, `docs/server-experiments-1220.md`, `.gitignore`; interfaces: launcher argument parsing, mode dispatch, fresh guards, resume path. Dependencies: 03,04. Parallelizable: no. Verify bash syntax when available, commands against current CLI, isolated/nonempty output handling, docs tracking.
- **EXP1220-06** — Real-record smoke and review evidence. Files: task-owned `docs/progress/experiment-validation-1220.md` if needed; functions: existing train/inference entrypoints exercised without production refactor. Dependencies: 05. Parallelizable: no. Verify exact CPU commands, real data/prior, successful fresh/resume/inference, record runtime limits; independent reviewer then coder fixes and targeted rechecks. No full training/server execution.
