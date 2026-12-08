# HEAD-COMPARE-20261208 protocol audit

Authorized scope: isolated comparison of current PGFA, ECG global-average-pooling plus Linear(D,5), and an adapter of the public `Query2Label_Head`. Keep revision-2 backbone, raw ClinicalBERT, Adam .001, weight decay .1, batch 8, loss smoothing .1 and 400 updates. This is a diagnostic head comparison, not reproduction of the full author model or a paper-prescribed replacement. Do not alter production network/training code.

## Matched comparison

Create one reference revision-2 backbone and copy every non-head state tensor exactly into each model. Verify equality by key/value before training; resetting the seed alone is insufficient because head constructors consume different random numbers. Remove unused PGFA modules from comparison models or exclude their parameters explicitly so reported parameter counts/optimizer contents describe the active model. Save head/backbone configuration separately and clearly.

The three heads necessarily have different parameter shapes and cannot share identical initial heads. Report identical **backbone** initialization, fixed head seeds and exact head initialization policies. Different capacity, dropout, normalizations, positional encoding and text treatment are intended head-level confounds; success cannot isolate a single one of them. Hold training records/order, criterion/class frequencies, seed, learning rate/decay and optimizer updates fixed. Adam starts fresh for every arm; no optimizer state or collapsed checkpoint is carried over.

The pooling baseline should compute `fused.mean(dim=(2,3))` then one `Linear(D,5)`, with no added nonlinearities, dropout or normalization unless separately labeled. It intentionally removes text priors. Current PGFA retains its raw prior and H+Q; the author head retains its own query residuals and norms rather than being modified to resemble current PGFA.

## Author adapter fidelity

Source: local `models/MSS-Net/MSS_Net.py`, `Query2Label_Head` lines 227 onward and `ConditionalPositionalEncoding`. Flatten fused `[B,D,12,T]` to `[B,D,12*T]` with lead-major ordering, then invoke the head's original forward. Preserve CPE kernel15, memory LayerNorm, bias-free text projection, text LayerNorm plus zero-initialized query_bias, two norm-first TransformerDecoder layers (FFN=4D, dropout=.1, default ReLU), final LayerNorm, dropout=.5 and shared Linear(D,1). Load the exact same frozen raw ClinicalBERT rows; do not permit silent fallback to random label embeddings on a file-loading exception.

Flattening makes CPE convolve across lead boundaries; this is a disclosed adapter consequence, not a claim that the original author model processes separate leads this way. Match requested D16/head count2 for the small experiment; the public default dimension/head count is not being reproduced.

**Initialization policy:** standalone `Query2Label_Head` uses PyTorch constructor defaults, but public `MSS_Net` immediately calls `_init_weights()`, which recursively applies `trunc_normal_(std=.02)` to every Conv1d and Linear weight and zeros their biases. For the author-head arm, instantiate head then apply that exact policy to the head only, including CPE, text projection, decoder FFN, decoder attention out_proj and classifier. Do not reinitialize the shared backbone. This function does not explicitly overwrite `MultiheadAttention.in_proj_weight` (a parameter on the attention module, not a Linear child), LayerNorm, query_bias or decoder-layer cloning behavior; preserve those constructor states. Record this policy explicitly; applying generic Xavier or resetting all attention parameters is not equivalent.

Text LayerNorm makes raw prior scale behave differently from current PGFA and changes the head's initialized effective queries. This is part of the author head. Do not remove or rescale it to force identical queries, and do not describe the different heads as identically initialized.

## Required checks and interpretation

- Import/load upstream head safely in a test, provide a temporary tensor prior, apply the exact public head initialization policy, and copy its state into the adapter. Given identical flattened input, compare eval logits (and preferably input gradients) with tight/exact CPU tolerances. Assert state keys/shapes and frozen raw anchors agree. This proves adapter equivalence to that local head, not the full upstream model.
- Test pooling against direct mean+linear and verify all three arms share identical initial backbone state. Verify the author head uses text priors rather than fallback embeddings.
- Perform sensitivity and gradient diagnostics in `eval()` mode: author dropout .5/.1 otherwise produces differences for identical inputs and cannot establish input dependence. Train each arm in `train()` mode with its original dropout. Record dropout as a head-level difference.
- Log loss against the same best constant-predictor baseline, across-record probability spread, real/zero/noise differences, and backbone task gradients/weight norms. Do not call a falling loss or stochastic logits proof of learning.
- Expand only an arm that actually beats the constant baseline with record-dependent learning in the matched experiment. Any small-set improvement remains an overfit/learnability finding until independent validation; no inference about full paper AUC follows.

This read-only audit changes no production model and makes no experimental-success claim.
