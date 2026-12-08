# Frozen prior preprocessing audit — 2026-12-08

The user authorized a narrow experiment: center and normalize frozen class anchors while retaining revision 2, Adam, learning rate 0.001, weight decay 0.1, batch 8 and `H + Q`. This is an additional preprocessing experiment, **not an explicit paper requirement**. No lower/zero weight decay, optimizer substitution, residual removal, or other architecture change belongs in this task.

## Recommended implementation contract

Add optional `prior_mode` with exactly `raw` and `centered` values, defaulting to `raw` everywhere, including missing checkpoint metadata. Keep persistent `pgfa.prior_embeddings` as the original raw ClinicalBERT tensor, without overwriting it. Preserve existing provenance metadata; mode belongs to model configuration rather than changing the claimed ClinicalBERT output or pooling method.

For raw rows E[k], compute C = E - mean(E, dim=0), r = mean(norm(E[k], dim=-1)), and transformed row T[k] = C[k] / norm(C[k]) * r. This exactly matches the formula in `runs/training-diagnosis-20261208/head_ablation.py:41–42`. It removes the common component and gives all rows the original mean row norm. Row normalization can reintroduce a nonzero mean; do not claim the final T has exactly zero class mean.

Use the transformed anchors only at `prior_projection(...)`; leave the projection, trainable parameters, tokens, attention and final `LN(H + Q)` unchanged. A deterministic computation from the raw buffer at forward time is simple and avoids stale derived caches after `load_state_dict`. If caching is used, it must be nonpersistent and refreshed after loading/device or dtype changes. Never serialize a transformed tensor under the raw-buffer key, and never apply preprocessing during checkpoint construction and again during forward.

Validate finite raw and transformed tensors. For centered mode, reject zero (or a documented near-zero numerical tolerance) centered row norms with a clear ValueError explaining degenerate class anchors; do not silently clamp them into zero pseudo-anchors. A single class or identical rows necessarily fails this rule. Compute norms in float32 at least, outside mixed-precision autocast as appropriate. Preserve raw mode's existing calculations exactly, rather than inserting normalization into both modes.

## Checkpoint and CLI compatibility

`models/factory.py` currently requires an exact full architecture-key set. When adding `prior_mode`, fill missing mode with `raw` **before** that equality check. Leave its existing revision migration independent: missing revision means 1; present revision 2 remains 2. Keep raw mode valid for both revisions. Validate mode strings and reject unknown values rather than falling back silently.

Include mode in `model_config`, CLI-to-model configuration and resume restoration. Explicit CLI disagreement with saved mode must be rejected using existing resume conflict handling. A pre-mode checkpoint has raw anchors and remains raw, even when a new CLI default or experiment prefers centered. New centered checkpoints retain raw anchors and reconstruct transformed anchors once per computation after loading. Strict state dictionary loading should continue to work without a new persistent derived buffer.

## Minimum verification

- Formula test against an independently constructed small tensor; raw buffer and input tensor unchanged; every transformed row has norm r; invalid mode/identical rows/single row fail clearly in centered mode.
- A revision-1 and revision-2 checkpoint lacking `prior_mode` load as raw with identical outputs to the existing implementation. New centered model save/load round trip produces identical eval outputs and keeps the original raw tensor/provenance intact. Test explicit resume conflict and missing-mode migration.
- Matched raw versus centered CPU training with identical revision-2 weights, seeds, eight records, data order, priors, steps and Adam .001/.1. Do not compare only against the old weight-decay-zero centered experiment; that experiment established a hypothesis, not success under this authorized setup.
- Report actual loss relative to the same-loss best constant baseline, per-record output spread, real/zero/noise input sensitivity in eval mode, and first-layer task gradients/weight norms. Tiny-set success is learnability evidence, not generalization or paper performance. If centered priors still collapse, report failure and stop this narrow task without automatically proceeding to lower decay.

This audit made no production edits and ran no experiment.
