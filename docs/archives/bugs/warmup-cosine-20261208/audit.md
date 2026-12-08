# Warmup/cosine design audit — 2026-12-08

The user now authorizes adopting the public author-code scheduler and running a few epochs. This is author-code alignment, not a newly discovered explicit paper requirement. Keep optimizer/head/backbone settings separate and unchanged.

## Schedule contract

Use `SequentialLR(optimizer, [LinearLR(optimizer, start_factor=.01, total_iters=3), CosineAnnealingLR(optimizer, T_max=97, eta_min=1e-6)], milestones=[3])`, matching local `models/MSS-Net/main.py`. Constructor initialization changes the first usable LR to `.001*.01 = .00001`. With exactly one `scheduler.step()` after each **completed** training epoch, epochs 1–4 use approximately `.00001`, `.00034`, `.00067`, `.001`; epoch 5 uses the first cosine-decayed value. The boundary at three completed epochs starts cosine at its epoch zero/base LR; do not manually step during warmup construction or before epoch 1.

Separate `--schedule-epochs 100` from `--epochs 5`: the former defines total warmup+cosine horizon, the latter is an absolute stopping epoch. Resuming a five-epoch run to epoch ten must preserve the 100-epoch curve rather than rescale it. Validate positive integer horizon, nonnegative warmup with horizon greater than warmup, start factor in (0,1], and finite nonnegative minimum LR not above base LR. Define zero-warmup behavior explicitly as direct cosine, avoiding an invalid `LinearLR(total_iters=0)` composition. Runs beyond the horizon need an explicit policy: PyTorch cosine resumes increasing after T_max; do not silently promise it stays at the minimum indefinitely.

## Compatibility and resume

Keep historical `none` and `step` unchanged. Save complete scheduler construction settings (`name`, warmup epochs/factor, minimum LR, total horizon; step parameters if applicable) in checkpoint metadata, independent of CLI defaults and stopping target. Old checkpoints restore their original scheduler, not the new paper-preset default. An explicit incompatible scheduler name, horizon or parameter must fail before training. Do not reject an extended stopping epoch merely because the checkpoint's original `epochs` was five.

Construct the optimizer/scheduler with saved configuration in a consistent order, then restore both state dicts. Scheduler constructors mutate optimizer LR; ensure optimizer state is loaded after construction or otherwise restore saved per-group LR afterward. Check restored current group LR against checkpoint and next expected update; `initial_lr` and scheduler `base_lrs` must retain the full .001 base, not warmup .00001.

Mid-epoch checkpoints must retain the current epoch LR and scheduler position: no scheduler step on save, interruption or resume. A completed-epoch checkpoint must contain the already-stepped scheduler/optimizer state for the next epoch, or unambiguously defer stepping until resume; never mix conventions. Place the once-per-epoch step before writing a checkpoint marked complete. A checkpoint marked incomplete after the last processed batch should still finish the epoch transition exactly once when resumed, even when there are no remaining data batches.

## Logging and verification

Capture `lr_used` from optimizer groups before training the epoch; record `lr_next` after stepping. Existing `learning_rate`/`lr` fields must be documented and retain consistent meaning. Mid-epoch progress uses current LR. A scheduler's `get_last_lr()` after stepping describes the next epoch, not the epoch whose loss was just logged.

Compare a small optimizer's epoch-by-epoch LR values against the exact public composition, including initial value and warmup-to-cosine boundary. Verify full-horizon minimum without expensive model training. Check interruption/resume at a middle batch, completed epoch and warmup boundary against an uninterrupted schedule, including parameter/optimizer updates where feasible. Verify five-epoch stop then extension to ten follows the same first ten LRs as a 100-horizon uninterrupted run. Legacy none/step checkpoint tests and explicit-conflict rejection should remain intact.

This audit makes no production edits or training-success claim.
