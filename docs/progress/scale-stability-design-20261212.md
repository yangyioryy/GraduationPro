# Optional scale stability controls — 2026-12-12

## 1. Summary and evidence boundary

Add independent, opt-in `fusion_value_norm=none|layernorm` (default `none`) and fixed `morphology_residual_scale` (default `1.0`). Neither adds parameters or persistent buffers. Defaults must execute the historical arithmetic, consume identical RNG, and reconstruct old checkpoints exactly. This is an experiment about activation scales, not an established explanation of the ResNet performance difference, and not a promise of improved AUC.

Recomputed directly from the current `runs/exp-1220/paper-bce/diagnostic_current.json` (8 selected train/fold-9 records, epoch-19 checkpoint): mean gates `[0.70371713, 0.000285285, 0.29599758]`; actual feature RMS means F1/F2/Frhy/F3/Vout `[0.93215182,23.49274028,54.69581495,0.94865146,0.53301832]`; projected RMS means `[0.43522868,64.28098479,1.50739208]`; local fusion-input gradient RMS means `[1.58016136e-5,3.07255592e-8,2.77942932e-5]`. F3 gradient is larger than F1 here, contrary to the old report. Native mean loss is `0.20985905`, versus `0.96425205` after forcing F1-only: F3 already contributes useful information in this sample. These are selected-record diagnostics, not validation-wide estimates or causal evidence about generalization.

F2 has a tiny *direct fusion weight*, but F2 also feeds AGSI and both DCI inputs before F3; its deep path is not absent. Local detached-feature gradient probes do not establish complete backbone gradient starvation. Raw `first_gate_component_rms` must not be described as actual normalized gate input: descriptor LayerNorm is already enabled. Balanced gate weights are not a success criterion. Correct the old report's causal and gradient claims rather than merely appending another contradictory conclusion.

## 2. Affected modules and API

- `models/mssnet_paper.py`: `MorphologyBlock.__init__/forward`, `GatedScaleFusion.__init__/forward`, `MSSNetPaper.__init__`. Add keyword controls at the end of existing signatures; wire scale into all six morphology blocks, value norm into fusion. Existing positional arguments and forward return contracts remain valid.
- `models/factory.py`: `PAPER_DEFAULTS`, `_paper_config`, `checkpoint_architecture`. Validate both settings and migrate missing checkpoint fields to `none`/`1.0`; keep revision and prior migration unchanged. `build_model_from_checkpoint` retains strict state loading and self-contained priors.
- `options.py`: `build_parser`, `ResolvedParser.parse_args`. Add CLI flags, finite/range validation, fresh nonpaper rejection of nondefault controls.
- `train_interface.py`: `architecture_config`, `restore_resume_options`, `_run_validation`, `main`. Save architecture controls, inherit saved resume values, reject explicit conflicting flags, and reject nondefault controls for nonpaper checkpoints. Existing generic architecture conflict loop should handle paper checkpoint fields. Keep validation's three-value return and current gate-stat keys.
- `inference.py`: `main` only if needed to reject explicitly conflicting new architecture flags before inference. Do not call training resume restoration wholesale: inference intentionally permits a different batch size. Reconstruct exclusively from checkpoint architecture; no external prior or architecture override.
- New `tests/test_scale_stability.py`; retain existing tests as regressions. New server guide `docs/scale-stability-server-training.md`. Correct `docs/progress/mssnet-vs-resnet-root-cause-20261211.md` narrowly, preserving unrelated user content.

## 3. Data flow and implementation choices

`features F1/F2/F3 -> 1x1 projection -> temporal alignment -> optional pooling -> optional channel LayerNorm -> pooled descriptors -> existing descriptor norm -> gate softmax -> weighted sum -> PGFA`.

Normalize each aligned branch independently, per `[batch,lead,time]` token over its channels: `F.layer_norm(h.permute(0,2,3,1), (h.shape[1],)).permute(0,3,1,2)`. Use no affine parameters, default functional epsilon, and no gate-balancing loss. Both descriptors and weighted values use these same normalized tensors. Value norm `none` skips all new tensor operations.

Morphology computes the existing residual through both dropout modules, then returns `x + residual` for scale `1.0`, otherwise `x + residual * scale`. Scale only the residual, never the skip input, never AGSI/DCI. Reject bool, nonnumeric, NaN, infinity, zero, negative and >1 values in programmatic constructors/factory; CLI float must be finite and in `(0,1]`. Keep initialization order unchanged; no random initialization or new persistent state.

### Telemetry: bounded activations, full-validation gates

Record actual forward tensors, never a second/manual implementation of projection, pooling or normalization. Recommended minimal mechanism: transient optional diagnostic sink on fusion, installed by `_run_validation` only for the first successfully processed validation batch. In `GatedScaleFusion.forward`, while this sink is active, reduce detached actual incoming features, aligned pre-normalization projections, and actual post-normalization branch values to RMS scalars; send compact reductions to sink. There is no tensor cache and no new return tuple. Functional normalization makes this more reliable than projection-output hooks, which cannot observe alignment/pooling or post-normalization.

Use `sqrt(mean(square(t.float())))` on detached tensors; retain reductions on device until end of validation. Label output scope explicitly: `scope=first_validation_batch`, `batch_count=1`, `record_count=B`, branch names F1/F2/F3, `feature_rms`, `projected_pre_norm_rms`, `projected_post_norm_rms`. RMS here is over the complete first-batch tensor, not an average of per-record RMS. This distinction must appear in the guide. A separate optional `fusion_value_stats` dict argument on `_run_validation` is acceptable and leaves current callers intact; log it as `validation_fusion_values`. Clear it at entry and publish only after successful validation. Restore/remove the sink in `finally`, including errors and interrupts, and avoid overwriting an existing sink silently.

Extend the existing gate hook's device-side totals with per-record entropy `-sum(w*log(clamp_min(w,tiny)))`, accumulated over *all processed validation records*. Publish `entropy_mean` in nats and optional `entropy_normalized_mean=entropy_mean/log(3)`, with explicit full-validation scope. Preserve `record_count`, `mean`, `min`, `max`, `near_single_branch_fraction`, and threshold `.999`. Generic gate-only test doubles must still work without activation telemetry. Validation remains under its existing no-grad decorator and never performs backward. No additional model forward, dropout draw, optimizer call, or per-batch host synchronization.

## 4. Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Claiming gate balance means better learning | medium | high | Report descriptive scales and fold-9 metrics; no gate target |
| Changing historical RNG/arithmetic | medium | high | No new parameters; skip default multiply; compare historical formula and RNG |
| Wrong telemetry position | medium | medium | Reduce actual tensors after alignment/pooling; explicit first-batch scope |
| Resume silently changes architecture | medium | high | Saved fields authoritative; missing fields historical defaults; conflict tests |
| Tiny pilot looks conclusive | high | medium | Five-epoch feasibility pilot, optional continuation; no performance promise |

## 5. Implementation order and acceptance

### SCALE1212-01 — Model arithmetic and diagnostics seam
Files: `models/mssnet_paper.py`. Functions/classes: `MorphologyBlock.__init__/forward`, `GatedScaleFusion.__init__/forward`, `MSSNetPaper.__init__`. Dependencies: none. Parallelizable: no (later tasks exercise these APIs). Implement controls and transient activation sink exactly above. Verify controlled branches against direct functional channel-LayerNorm formula after unequal-length interpolation and stride pooling; nondefault residual equals skip plus scaled old residual; finite gradients with nondefault settings; no state-key additions.

### SCALE1212-02 — Configuration, migration and CLI
Files: `models/factory.py`, `options.py`, `train_interface.py`, potentially `inference.py`. Functions: `_paper_config`, `checkpoint_architecture`, `build_parser`, `ResolvedParser.parse_args`, `architecture_config`, `restore_resume_options`, `inference.main`. Dependencies: SCALE1212-01. Parallelizable: no. Verify new config roundtrip, old checkpoints missing both/one field, revisions 1/2, strict inference reconstruction, explicit matching allowed/conflicts rejected, parser and direct API invalid values, and nonpaper misuse fresh/resume. Persist values in model config and normal run config; no checkpoint-version bump is necessary because state format is unchanged.

### SCALE1212-03 — Validation telemetry
Files: `train_interface.py`. Functions: `_run_validation`, `main`. Dependencies: SCALE1212-01, SCALE1212-02 (same file/functions must stay sequential). Parallelizable: no. Add bounded value telemetry and full-validation entropy. Verify uneven batches weight entropy by records; activations are first batch only, real pre/post tensors agree with independent test reference; validation output length/old keys remain; all sinks/hooks removed on success, numerical error and interruption; no parameter gradients or extra forwards; telemetry does not change predictions or RNG.

### SCALE1212-04 — Regression and meaningful compatibility tests
Files: `tests/test_scale_stability.py` (and existing tests only when fixture updates are needed). Functions: new tests for model arithmetic/config/validation/inference boundaries. Dependencies: SCALE1212-01..03. Parallelizable: no. Historical reference must reproduce the pre-change formula, not simply compare default versus explicit default in the modified code. Compare same-seed model construction states/RNG, train-mode dropout outputs and gradients, eval outputs, and post-forward RNG state with defaults; exercise both nonzero and zero dropout, both revisions, actual legacy missing-field checkpoint strict loading, nondefault roundtrip, malformed values and resume conflicts. Run targeted tests then full suite. Do not claim CPU checks establish CUDA performance.

### SCALE1212-05 — Evidence correction and server experiment guide
Files: `docs/progress/mssnet-vs-resnet-root-cause-20261211.md`, `docs/scale-stability-server-training.md`. Functions/classes: none (documentation only). Dependencies: SCALE1212-04 for final CLI examples. Parallelizable: no. Correct evidence using numbers above; distinguish hypothesis/observation. Document Linux environment/CUDA checks and tmux; fresh A/B/C separate output directories and shared embedded-prior provenance; no source checkpoint mutation.

Use A=`none,1.0`, B=`layernorm,1.0`, C=`layernorm,0.1`; keep all three at BCE, Adam lr `3e-4`, wd `0`, batch `8`, seed `1234`, DCI input LN, backbone dropout `0`, full DCI, descriptor LN, revision 2, samples 5000, warmup-cosine horizon 100, early stopping patience 8/min_delta .001, fold-9 macro-AUC selection. Start each fresh for 5 epochs; resume its own last.pt to at most epoch 30 if fold-9 behavior warrants. Do not resume the old baseline checkpoint into changed architecture. Explain fixed scheduler horizon despite five-epoch stopping budget. Compare A/B and B/C separately, inspect AUC/AP/F1/loss/gap and scale diagnostics; no full-validation backward probes or fold-10 tuning. Include small real-CPU fresh/resume/inference smoke checks as execution evidence only, not training-performance evidence.

### SCALE1212-06 — Execution verification handoff
Files: unique generated smoke output directories and verification notes only. Functions/classes: entrypoints `train_interface.main`, `inference.main`. Dependencies: SCALE1212-05. Parallelizable: no. Run bounded real-data CPU fresh, resume, and strict inference for new controls; inspect resulting config/checkpoints/JSON/CSV. Keep original experiment files and source checkpoint bytes unchanged. Do not launch full training or commit. Report automated checks and remaining GPU/full-training verification explicitly.
