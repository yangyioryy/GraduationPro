# Weighted BCE design — 2026-12-13

## Summary

Add opt-in positive-class weighting to BCE only, preserving the value-LN architecture and every other experimental control. CLI `--bce-positive-weight-power` is a finite float in [0,1], default 0. Candidate run uses 0.5. Weights are computed once from all eligible PTB-XL fold 1–8 metadata, before smoke truncation, and are embedded in loss_config. Resume and inference restore checkpoint loss configuration before judging compatibility. No server training is started by this implementation.

## Actual source findings and affected modules

- options.py: ResolvedParser.parse_args tracks explicit arguments accurately (abbreviations disabled); paper preset defaults loss to paper. Add flag/range checking. Fresh runs reject positive power with non-BCE loss; checkpoint parsing defers loss-type checking until saved configuration is restored.
- utils/paper_loss.py: build_loss currently returns plain BCE and silently ignores all extra BCE config. Extend supported BCE config deliberately; keep PaperClassificationLoss and prediction_logits semantics unchanged.
- train_interface.py: training_class_frequencies already selects TRAIN_FOLDS via isin and ignores max-record limits; reuse it. main currently computes frequencies only for paper loss. restore_resume_options already rejects explicit incompatible settings; add loss/power handling via shared helper.
- inference.py: main currently builds criterion from saved config but does not check explicit loss flags. Add shared checkpoint loss restoration/validation before loaders and criterion construction.
- tests/test_weighted_bce.py: focused new formula/config/CLI/roundtrip/leakage tests.
- scripts/run_weighted_bce_20261213.sh and docs/progress/weighted-bce-server-20261213.md: one fresh candidate, explicit resume, CUDA preflight, output/log safety and Chinese instructions. Existing unrelated scripts/model/data code remain outside scope.

## Data flow and contracts

Fresh CLI -> resolved loss/power -> training_class_frequencies(data_root) only if power > 0 -> validated loss_config -> BCEWithLogitsLoss(pos_weight=tensor) -> existing validation, checkpoint, logs.
Checkpoint -> saved loss_config (missing means old plain BCE) -> reject explicit contradictions -> restore loss/power -> build criterion from saved weights; never recompute frequencies.

Use mean reduction exactly as existing nn.BCEWithLogitsLoss: negative terms unchanged and positive term multiplied by class weight. No class-summed paper-loss reduction is introduced.

Proposed shared helpers in utils/paper_loss.py (names may be adjusted consistently):
- bce_positive_weights(class_frequencies, power): validate finite non-bool scalar power [0,1] and finite, nonempty 1D frequencies [0,1]; return clamp(((1-p)/p)^power,1,3). For power>0 define p=0 -> 3, p=1 -> 1 explicitly (safe clamp denominator acceptable); power=0 returns ones without 0^0.
- make_bce_loss_config(class_frequencies, power): power0 yields exactly {"name":"bce"}; positive power yields fields below.
- restore_checkpoint_loss_options(args, loss_config): restore saved name and power, reject only explicitly supplied conflicting loss/power; defaults never override saved data. Validate saved config using same validation as build_loss before proceeding. Both training and inference call it.

Weighted loss_config:
{
  "name": "bce",
  "bce_positive_weight_power": 0.5,
  "pos_weight": [five actual weights],
  "class_frequencies": [five actual frequencies],
  "frequency_source": "ptbxl_eligible_train_folds_1_8",
  "positive_weight_cap": 3.0
}

The cap is fixed, not another CLI knob. Validate exact supported BCE keys rather than silently dropping typos. The plain legacy dictionary {"name":"bce"} and {} retain original behavior. Weighted schema requires all weighted fields together, five entries matching DEFAULT_LABELS (enforce at training/inference boundary; generic helper may accept arbitrary class count for unit tests), finite weights [1,3], matching vector lengths, supported provenance/cap and weights consistent with formula to appropriate float32 tolerance. Positive power without saved weights is invalid; reject rather than recompute. If power0 metadata is accepted, require unit weights and still construct original plain BCE; canonical writer emits no metadata at power0. Do not allow a hidden arbitrary pos_weight-only configuration to bypass declared opt-in provenance. Paper configs containing BCE-only fields are rejected clearly, and existing valid paper configs remain unchanged.

Startup prints JSON-safe resolved loss_config once, after restoration/construction. Existing checkpoint save/log plumbing already carries it. No checkpoint-version bump is necessary for additive loss_config metadata.

## Compatibility and inference semantics

- Default power0 follows the same exact original BCE constructor and no frequency I/O. Existing loss dictionaries/checkpoints without weighted fields resolve power0.
- Resume with saved power0.5: omitted flag restores .5; explicit .5 accepted; explicit 0/.3 rejected. Old BCE checkpoint plus explicit positive power rejected. Paper checkpoint plus positive flag rejected even if parser initially defaulted BCE; weighted BCE checkpoint is accepted with paper preset default unless --loss paper was explicit.
- Inference uses identical checks. Explicit --loss bce or explicit matching power allowed; contradictory explicit --loss paper/--bce-positive-weight-power 0 rejected. Merely default paper preset is not a conflict.
- Raw sigmoid remains untouched for weighted BCE: prediction_logits returns original logits and summary probability_logits remains raw. No automatic subtraction of log(weight), inverse correction, threshold fitting, or calibrated-disease-probability claim. Positive weighting changes the optimum and threshold meaning; retained threshold .5 is a fixed decision rule. Existing paper calibration behavior is unchanged.

## Experiment and server delivery

One fresh run only: value-LN/full DCI, morphology_residual_scale1, dropout0, BCE power.5, Adam lr3e-4 wd0, batch8, seed1234, samples5000, base64/fusion128/heads8/revision2, existing raw prior and gate/input norms, stride1. Inspect prior value-LN run config to copy exact controls rather than guess. --epochs30 --schedule-epochs100 --early-stopping-patience8 --early-stopping-min-delta.001, selection macro_auc. Fold9 selects checkpoint; fold10 remains fixed evaluation only. Keep no max-* smoke limits in production command.

Bash script modes: [--dry-run] fresh NAME; [--dry-run] resume NAME CHECKPOINT. Validate output name; fresh rejects any existing output path (strong no-overwrite); resume requires canonical checkpoint == output/last.pt. CUDA preflight checks torch CUDA availability and allocates/runs finite tensor operation before launching, prints version/device without secrets; fail clearly on CPU-only Torch. Use set -euo pipefail and PYTHON override. Store console logs outside run output under a separate logs root with unique timestamp and no clobber. Script itself handles tee with pipefail; avoid undocumented outer redirection that would precreate output. Resume retains saved experimental controls, supplying only runtime location/worker/device and total epoch ceiling30. Dry-run prints full safely quoted command without mkdir or GPU requirement. Chinese guide includes conda activation/CUDA Torch check, git/code update, bash syntax/dry-run, tmux launch/detach/reattach, fresh vs resume, checkpoint/log inspection and caveats. Do not regenerate clinical prior or run a sweep.

## Risk assessment

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Weighting worsens precision or AUC | Medium | Medium | One controlled run; compare validation; no promised improvement |
| Default paper parser rejects saved weighted BCE | High | High | Defer semantic checks with checkpoint; shared restore helper and regression tests |
| Resume recomputes with changed data | Medium | High | Saved weights authoritative; test helper not called on resume |
| Fold9/10 leakage | Low | High | All training metadata only; mutate held-out targets test |
| Invalid saved vector silently ignored | Medium | High | Strict config validation before loss construction |
| Existing logs overwritten | Medium | Medium | Fresh refuses existing path; external unique console log |

## Implementation order and verification

### WBC13-01 — Production, focused tests and server deliverables
- Files: options.py; utils/paper_loss.py; train_interface.py; inference.py; tests/test_weighted_bce.py; scripts/run_weighted_bce_20261213.sh; docs/progress/weighted-bce-server-20261213.md.
- Functions/classes: ResolvedParser.parse_args, build_parser; build_loss and new weighting/config/restore helpers; restore_resume_options, main (training); main (inference); new test cases and script entry/mode/preflight helpers.
- Dependencies: none.
- Parallelizable: no. This single semantic scope intentionally owns all shared loss/CLI/checkpoint paths, preventing overlapping fixes.
- Verification: focused tests then full suite; shell bash -n and fresh/resume/dry-run/no-overwrite checks; real 5000-sample reduced-width CPU fresh/resume/inference, fullwidth finite backward, and old checkpoint probability output regression. Existing real local data/prior/checkpoint may be used; synthetic fixtures are explicitly labeled. Report CPU tests separately from unperformed CUDA training/performance validation.

Required focused tests: manual per-element stable BCE formula and autograd versus torch reference (including saturated logits); power0 bitwise loss/gradient equality; .5 frequencies/formula/clamp endpoints; invalid NaN/Inf/out-of-range powers, frequencies/shape/length/weights/provenance/cap and unknown config keys; paper weighting rejection; no frequency read at0; held-out mutation cannot change training frequencies; truncation cannot change weights; persisted exact vector roundtrip; resume and inference old/plain/weighted matching/contradictory explicit flags with both parser-default and explicit paper loss; monkeypatched frequency computation raises if resume calls it; unchanged raw sigmoid; old checkpoint output tensor/CSV numeric regression. Fullwidth backward must inspect finite loss and all gradients, not claim accuracy. Server script tests inspect no max-* flags and exact fixed settings, resume path guards, external unique logging, CPU-only CUDA preflight rejection. No tests claiming actual remote run or accuracy gain.

### WBC13-02 — Independent review and concrete verification report
- Files: docs/progress/weighted-bce-review-20261213.md; any fixes remain WBC13-01 scope and sequential.
- Functions/classes: review only; inspect WBC13-01 diff and compatibility contracts.
- Dependencies: WBC13-01.
- Parallelizable: no.
- Verification: independent reviewer resolves critical/warning issues, records actual test evidence and limitations. Stage no files, commit nothing, preserve unrelated changes.

The user already authorized this implementation; the parent proceeds without another design approval pause.
