# Three controlled training experiments: approved brief

User approved implementation of the reviewed `docs/todo-1220.md` plan and requested a Markdown server runbook directly under `docs/`. The discussion already approves the scope and experiment design; no new approval checkpoint is necessary.

- Add a plain 1-D ResNet18 (12 ECG channels, [2,2,2,2] residual blocks, five raw logits, no external pretrained weights or clinical priors) using the existing data/metrics/train/checkpoint pipeline; train with ordinary BCE.
- Add an opt-in **backbone-only** dropout probability to the paper model, default 0. Preserve existing `dropout` metadata/semantics for old checkpoints; do not turn on DCI/PGFA attention dropout when enabling the new option.
- Add opt-in DCI attention bypass, default full. Keep input normalization, output normalization, shape and F3 branch, removing saliency/cross-attention/alpha contribution from the executed path. Match existing current-model behavior exactly in full/default mode.
- Persist options in checkpoint architecture; restore correctly; reject explicit resume conflicts; migrate historical missing fields to original behavior.
- All experiments start fresh. Fix PTB-XL folds, preprocessing, 5000 samples, seed1234, batch8, Adam3e-4/wd0, max30 epochs, 100-epoch warmup/cosine horizon, early stop8/delta.001, select macro_auc. Preserve current historical checkpoints/runs and unrelated working changes.
- Meaningful tests: baseline finite forward/backward and roundtrip; normal/bypass behavior and gradients; dropout train/eval placement; CLI/resume/historical migration and existing suite. Small real-record CPU fresh/resume/inference verification demonstrates software only, not generalization.
- Provide a server Bash launcher and Chinese Markdown runbook under docs: prerequisites/CUDA/real prior, sync, smoke, two priority trainings then optional DCI, resume after interrupt, output inspection and validation-only model selection. No server jobs, network push, PR creation or uploads authorized by this request. Git commits may include only task-owned files.
- Optional validation inference/calibration is **not part of this implementation scope**; document existing limitation instead of quietly adding a second feature project.

Design role writes `docs/progress/experiment-design-1220.md`, preserving prior design documents. Coordinator maintains the new top section of workflow-state.md. Use unique EXP1220 task IDs rather than ambiguous historical T1 IDs.
