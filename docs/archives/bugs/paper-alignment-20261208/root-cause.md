# Paper-aligned collapse audit — 2026-12-08

## Root Cause

The existing saved runs demonstrate loss of ECG dependence, not merely a CSV or threshold problem. `runs/training-diagnosis-20261208/cpu_checkpoint_diagnosis.json` and the prior diagnosis report contain real/zero/noise comparisons, feature statistics and gradients. Fixed class priors still drive predictions through `models/mssnet_paper.py:149`, while the ECG pathway has near-zero task gradients and strongly contracted weights. The `H + Q` residual is explicitly required by paper section 3.4 and must remain. Coupled Adam weight decay reinforces a weak ECG pathway; however, Adam, initial learning rate 0.001 and weight decay 0.1 are explicit paper settings and must remain for this task.

This audit does **not** establish that any single architecture difference caused the original run to collapse. The proposed alignment changes remain hypotheses until the controlled comparison completes. No training, checkpoint modification, or production edit was performed by this audit.

## Evidence and paper boundary

Primary evidence: `runs/paper-reproduction-20261207/source-inspection/paper.txt`, PDF pages 4–7 (printed 470–473), and visually inspected `architecture.png` (Figure 2). Current local source was read directly. Author checkout source is secondary evidence and is not interchangeable with paper prose.

| Item | Explicit paper evidence | Current implementation and action |
| --- | --- | --- |
| DCI output normalization | Figure 2 shows NORM after residual addition. Equation 3 omits it. | `mssnet_paper.py:93` directly returns `rhythm + alpha * h`. Add normalization after the addition to honor the figure. Channel LayerNorm is a defensible implementation choice, but NORM type/axis/epsilon are unspecified. Document the figure/equation discrepancy. |
| DCI K/V downsampling | Equation 2 uses denoised F2 directly. Figure pool/conv/sigmoid branch generates the spatial mask; it is not an instruction to average-pool attention K/V by eight. | Lines 85–86 introduce extra temporal average pooling. Set aligned default `kv_stride=1`; preserve stride 8 only as an explicitly named computational approximation and for old checkpoints. |
| DCI repetition | Figure 2 has an `×5` annotation beside the cross-attention path. Section 3.3 does not explain exactly which operations repeat or whether weights are shared. | This annotation is insufficient to uniquely define a five-interaction stack: repeated operations and weight sharing are unexplained. Preserve current multiplicity in the minimal revision; record this unresolved discrepancy. Do not call five full Transformer decoder layers mandatory. |
| Morphology depth | Section 3.2 says the encoder comprises three layers using large 31×1 kernels. Equation 1 includes LN, GELU, expansion/projection and GRN. | Current `stages` constructs two MorphologyBlocks at each of three resolutions (six large-kernel blocks). Three stages plausibly correspond to three layers: the paper does not define layer as exactly one residual block. There is insufficient evidence to require `(1,1,1)` rather than `(2,2,2)`. Preserve current depth in the minimal revision, record the ambiguity, and reserve a one-block interpretation for a separately labeled ablation. Widths, strides and stem details are also unspecified. |
| Label smoothing | Section 3.4 and Eq. 5 explicitly integrate smoothed labels. | `options.py:47` defaults to 0, disabling it. Enable nonzero smoothing for aligned runs; 0.1 is a reasonable declared assumption, not a recovered paper value. Keep tau/gamma values separately identified as unspecified defaults. Recompute the constant-prediction baseline for each loss configuration. |
| AGSI | Pooling and normalization on spectrum, learned channel response, inverse FFT residual are explicit. | Current normalized mean magnitudes supply a consistent interpretation. Paper does not specify Hann window, log amplitude, frequency bands or exact nonlinearity; do not import those from author code as mandatory corrections. |
| PGFA | Frozen ClinicalBERT descriptions, cross-attention and `LN(H+Q)` plus linear classifier are explicit. | Preserve existing mathematical residual. Two-layer TransformerDecoder, FFN, text/memory normalization and positional encodings occur in author code but are not explicit paper requirements. |
| Training | Adam, initial lr .001, wd .1, 100 epochs, batch 64, 500 Hz/10 seconds; patient-separated 8:1:1. | User authorizes batch 8 as the exception. Keep Adam/lr/wd; local reduced-size experiments are diagnostics, not final paper settings. Warmup/cosine appear in author `main.py:86–92` but not paper. Do not quietly activate them. Official PTB-XL folds preserve patients but are not proof of the paper's exact split. |

The projection widths, attention head count, diagnostic text wording, ClinicalBERT checkpoint/pooling, smoothing coefficient, focal exponents, prior strength, normalization details and initialization are not fully disclosed. No finite edit can justify “exact reproduction” of all omitted details.

## Reproduction

1. Inspect the immutable original `best.pt` and `last.pt` with the existing CPU diagnosis script and verify SHA256 against recorded values before/after any new work.
2. Run real validation ECGs, zero inputs and noise through each in evaluation mode. Compare logits and Vout directly, not only thresholded labels.
3. Backpropagate the same classification loss for one real sample; inspect input/first-convolution gradients and distinguish task gradient from `weight_decay * parameter`.
4. The existing controlled experiment uses five fixed training records, 1250 samples, C8/D16 and batch 5. It reproduces the failure pathway but is not a batch-8/full-length performance claim. The existing centered-prior and no-query-residual successes also used weight decay zero and cannot be presented as success of the required Adam/.1 setting.

## Suggested Fix

Implement a **versioned paper-aligned architecture** with DCI output NORM and full K/V. Preserve current DCI multiplicity and morphology depth because the paper does not uniquely define either. Enable nonzero label smoothing with its assumed coefficient prominently recorded. Preserve old checkpoint construction via legacy defaults/config migration: old state dictionaries must not silently acquire new modules or altered forward behavior. Update `models/factory.py` defaults, CLI resolution and checkpoint settings together; architecture settings must travel with the checkpoint. Avoid overwriting original server checkpoints or resuming their collapsed weights for the new experiment.

Minimum experimentally interpretable comparison: original implementation versus DCI-NORM only, then the minimal aligned implementation including full K/V and smoothing, using the same initialization seed, fixed **eight** training records spanning all five labels, same batch 8, Adam .001/.1, fixed priors, identical training steps and data order. Use additional isolated K/V/depth/smoothing comparisons if combined changes help and attribution is desired. Reduced width/length is acceptable for initial CPU diagnostics only when explicitly labeled; subsequently check full 5000-sample forward/backward and architecture construction.

## Validation and impact assessment

- Track raw/calibrated logits, per-class across-record spread, real-versus-zero/noise differences, input and first-convolution task gradients, first-convolution/normalization/PGFA attention weight norms, and finite loss/gradients. Nonzero sensitivity alone does not prove learning.
- Compare training loss to the best input-independent constant predictor under the **same loss, smoothing and empirical class frequencies**. Require clear improvement plus correct record-dependent separation; a loss decrease toward the constant baseline does not fix collapse.
- Evaluate in `eval()` mode so dropout cannot manufacture input sensitivity. Repeated identical inputs must remain identical; real-input replacement should change trained outputs materially above float noise.
- A tiny fixed-batch overfit success establishes learnability under that diagnostic setting only. A small independent validation cohort can expose obvious failure, but cannot establish generalization or the paper's 96.88% AUC / 79.55% F1. Do not use fold 10 for tuning.
- If all paper-grounded changes still collapse, report that result. Do not remove H+Q, change Adam/weight decay, center priors, or introduce warmup under the name of strict alignment. Those require separately labeled improvement ablations.
- Full K/V increases CPU/memory cost. New normalization parameters change state-dictionary layout; old checkpoint tests are mandatory. Preserve old outputs numerically and fail clearly on incompatible architecture metadata.

No successful fix is claimed here; the parent task's new experiment results must determine the outcome.
