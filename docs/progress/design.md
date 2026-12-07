# MSS-Net paper mechanism implementation design

Date: 2026-12-07. Scope approved by user; implement without another confirmation. Equations (1)-(5) and section 3.4 take precedence over differences in the author checkout. This is a documented reconstruction of published mechanisms, not an assertion of undisclosed parameter equivalence or paper scores.

## 1. Summary

Add an independent `MSSNetPaper` while retaining `models/MSS_net.py` and existing legacy checkpoints. Keep the lead axis explicit through morphology, spectrum and DCI; permit cross-lead aggregation only when PGFA attends to flattened lead/time tokens. This follows the paper's stated independent temporal lead modeling more closely than the author stem's early lead mixing. Use three stages of two blocks, widths C/2C/4C: depth is inherited from available code and is an engineering assumption because the paper does not resolve block counts. Once-only AGSI after the final morphological stage follows the text, rather than the author's repeated spectral injection inside blocks.

## 2. Affected modules and ownership

- R1: `models/mssnet_paper.py`, `tests/test_mssnet_paper.py`: complete standalone tensor network, no file I/O or prior generation.
- R2: `utils/clinical_prior.py`, `scripts/generate_clinical_prior.py`, `configs/ptbxl_class_descriptions.json`, `tests/test_clinical_prior.py`: strict provenance-aware prior artifact generation/loading. No edits to model, CLI, or training files.
- R3: `models/factory.py`, `utils/paper_loss.py`, `options.py`, `train_interface.py`, `inference.py`, `tests/test_paper_integration.py`: factory, loss, CLI, checkpoint integration. Import R1/R2 interfaces below; do not modify their implementations. Existing dataset needs no mutation.
- R4: `README_zh.md`, `docs/reproduction/implementation-2026-12-07.md`, dependency file and focused integration fixes after R1-R3; root coordinates fixes with original owners. Preserve user's `.gitignore` edit; add ignored reports explicitly if required.

## 3. Data flow and mathematical decisions

Input `[B,12,L]` -> unsqueeze `[B,1,12,L]` -> Conv2d kernel `(1,15)`, stride `(1,2)` -> two morphology blocks -> **F1** `[B,C,12,ceil(L/2)]` -> temporal downsample 2 -> two blocks -> temporal downsample 2 -> two blocks -> **F2** `[B,4C,12,T]` -> AGSI once -> **Frhy** same shape -> DCI(Frhy,F2) -> **F3** same shape. Stage2 is an internal encoding stage, not a separately fused feature.

Each morphology block: depthwise `(1,31)` convolution, channel LayerNorm, Linear C->4C, GELU, GRN, Linear 4C->C, residual (optional DropPath). GRN uses channels-last tensor; L2 spatial response over lead/time, normalize response by mean across channels, trainable zero-initialized gamma/beta. No LayerScale substitutes for GRN.

AGSI: rFFT along time in float32, no Hann window. Statistics are mean absolute spectrum across lead and frequency per channel, normalized across channels with epsilon. `gamma=W3(GELU(W4(s)))` has shape `[B,C,1,1]` and is not silently bounded by a final sigmoid; sigma here is taken as a hidden activation. `Frhy=F2+irFFT(gamma*FFT(F2),n=T)`. Declare this statistic/activation choice as unspecified by the paper. Zero final projection makes AGSI identity for test; odd lengths are preserved.

DCI: saliency `sigmoid(Conv2d(concat(channel_mean(F2),channel_max(F2))))`; multiply F2 to get denoised morphology. Project K/V and temporal-average-pool with `kv_stride`, `ceil_mode=True`; no lead pooling. Perform multihead attention independently for each lead by reshape to `[B*12,T,D]`, Q from Frhy and K/V from denoised F2. No full decoder, FFN, or modified Q residual. `alpha=sigmoid(MLP(concat(Frhy,H)))` per token and channel, `[B,D,12,T]`; `F3=Frhy+alpha*H`. Need not add positional encodings to equation-based default; document their omission. `need_weights=False` bounds allocations. Pooling is an explicit approximation, default stride 8; stride 1 is equation-resolution mode and is expensive.

Fusion: project F1,F2,F3 to `fusion_dim`, resize F1 time to F2 with linear temporal interpolation (lead axis unchanged), optional average pool all three with `fusion_stride`. Concatenate projected tensors, global-average lead/time, bottleneck MLP -> THREE scalars per sample -> softmax dimension 1. Weighted sum gives Vout. Do not produce per-channel gates or concatenate as final representation.

PGFA: frozen artifact embeddings `[K,E]`, trainable Linear E->fusion_dim gives Q; flatten Vout to `[B,12*T,D]` and cross-attend Q over Vout K/V. `logits=Linear(LayerNorm(H+Q),1).squeeze(-1)` with shared class token classifier. Q has no learned random class embedding fallback. No TransformerDecoder or class-query self-attention. ClinicalBERT runs only during offline artifact generation.

## 4. Exact interfaces

```python
# R1
class MSSNetPaper(nn.Module):
    def __init__(self, nOUT: int, *, prior_embeddings: torch.Tensor,
                 base_dim: int = 64, fusion_dim: int = 128,
                 num_heads: int = 8, kv_stride: int = 8,
                 fusion_stride: int = 1, dropout: float = 0.0): ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ... # raw [B,K]
# prior_embeddings is cloned/detached, persistent buffer; not optimized.
# Expose standalone GRN, AdaptiveGatedSpectralInjection,
# DualCrossScaleInteraction, GatedScaleFusion, PriorGuidedFeatureAggregation
# so semantic tests can inspect modules without fragile hooks.

# R2; mapping payload always contains embeddings and metadata
validate_clinical_prior(payload: dict, labels, *, allow_synthetic=False) -> dict
load_clinical_prior(path, labels, *, allow_synthetic=False) -> dict

# R3
build_model(model_name: str, *, labels, model_config: dict,
            prior_payload: dict | None = None) -> nn.Module
build_model_from_checkpoint(checkpoint: dict, *, labels) -> nn.Module
class PaperClassificationLoss(nn.Module):
    def __init__(self, class_frequencies, tau=1.0, gamma_pos=0.0,
                 gamma_neg=4.0, label_smoothing=0.0): ...
    def calibrated_logits(self, logits): ...
    def forward(self, logits, targets): ...
```

Model names `legacy` and `paper`; unrecognized names fail. Paper constructor validates finite nonempty K,E, positive dimensions/strides, head divisibility, 12 leads and sufficient time length. R1 tensor constructor supports synthetic tensors for offline tests only; actual CLI must pass R2 validator, default synthetic forbidden.

Prior artifact schema (torch.save weights-only-compatible primitives): `{'embeddings': float32 CPU Tensor[K,E], 'metadata': {...}}`. Required metadata: `schema_version=1`, `labels` ordered list, `model_id`, `revision` resolved commit, `tokenizer_id`, `tokenizer_revision`, `pooling='mean_non_special_tokens'`, `max_length`, `descriptions` ordered string list, `description_source` explicitly project-authored class physiology descriptions, `description_sha256` canonical UTF-8 JSON digest, `embedding_dim`, `synthetic` boolean, `created_utc`. Validate exact order, K/E, finite/nonzero embeddings, required metadata types/content and digest consistency. Reject raw unannotated tensors, missing files, missing provenance and synthetic by default. Checkpoint embedding buffer plus complete metadata is self-contained; no external file needed at inference.

Generation default `emilyalsentzer/Bio_ClinicalBERT`, pinned `d5892b39a4adaed74b92212a44081509db72f87b`. Parent verified live existence and MIT; only pytorch_model.bin currently available. Load AutoTokenizer/AutoModel with same pinned revision, eval, requires_grad_(False), inference_mode. Mean last hidden states using attention_mask AND NOT special_tokens_mask; reject rows without retained tokens. No L2 normalization unless explicitly declared (default none). Script flags `--output`, `--descriptions`, `--model-id`, `--revision`, `--max-length` and optional local-files-only. Never create a fake artifact when download fails.

## 5. Loss, presets and checkpoint behavior

Equation 5: frequencies from **all eligible fold1-8 metadata before smoke truncation**, `pi=mean(target)` for each ordered class, epsilon clamp documented. `z=raw_logits-tau*log(pi)`, `p=sigmoid(z)`, `ysm=y*(1-eps)+eps/2`; stable log-sigmoid positive/negative terms, focal factors `(1-p)^gamma_pos`, `p^gamma_neg`. Sum over classes, mean over batch (paper writes class sum). Defaults tau=1, gamma_pos=0, gamma_neg=4, smoothing=0 are explicitly chosen assumptions, not reported paper constants. Tau=0,gammas=0,smoothing=0 must equal summed BCE averaged over batch. Inference and validation probabilities use the same calibrated logits for paper loss; export calibration metadata and preserve raw-logit model API. BCE legacy remains unmodified.

CLI add `--model {legacy,paper}`, `--prior-path`, `--loss {bce,paper}`, `--tau`, `--gamma-pos`, `--gamma-neg`, `--label-smoothing`, `--fusion-dim`, `--attention-heads`, `--kv-stride`, `--fusion-stride`, `--optimizer {adamw,adam}`, `--scheduler {step,none}`, `--selection-metric {macro_ap,macro_auc}`, `--preset {legacy,paper}`. Default legacy preserves current behavior. Paper preset: paper model/loss, samples5000, C64/D128/heads8, strides8/1, Adam lr.001 weight_decay.1, batch64 epochs100, scheduler none, macro_auc best with valid-loss fallback if undefined. Explicit CLI overrides preset values; preset is resolved after parsing without overwriting explicitly supplied arguments. Selecting preset only sets configuration and must never launch a long run without the ordinary training invocation. Smoke commands override batch/width/length/limits explicitly.

Save version3 checkpoint: existing model/optimizer/scheduler/epoch/progress/RNG unchanged plus `model_name`, `model_config` complete architectural kwargs, `prior_metadata`, `loss_config` (frequencies and calibration), and resolved optimizer/scheduler/selection config. Model buffer stores prior embeddings. Factory may derive paper prior tensor from state dict named persistent buffer, so R1 communicate exact key to R3. Absence of model_name only means legacy if recognizable legacy keys `inconv.*` and `q2l_head.*` are present; reject ambiguous or unknown architecture. Strict load_state_dict; label order always checked. Resume construct from checkpoint config BEFORE optimizer/model loading, reject contradictory explicit architecture/loss/optimizer settings; never silently rebuild with current CLI defaults. Scheduler none stores nullable state and all save/load sites support it. Preserve mid-epoch sampler/RNG and interrupt semantics. Metadata and prior retained without transformers at inference.

## 6. Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Undisclosed original hyperparameters | certain | strict numerical reproduction impossible | publish all assumptions and differentiate mechanism replication |
| Long-sequence attention CPU cost | high | OOM/time | explicit KV pooling, smoke width/length, no automatic massive run |
| Different label or embedding provenance | medium | invalid priors | strict ordered artifact validation and self-contained checkpoint |
| Calibration inconsistency | medium | wrong evaluation | share loss calibration for validation/inference and persist frequencies |
| Legacy regression/resume mismatch | medium | lost progress | legacy factory fixture, exact split-step resume and strict config restore |

## 7. Implementation order and verification

**R1 — tensor network.** Files/classes above. Dependencies none. Parallel yes with R2/R3 because signatures fixed. Verify shapes and finite forward/backward, nonzero ECG gradient, GRN channels axis, identity AGSI with zero response, odd FFT length, alpha input dependence/bounds and zero-H residual, three softmax weights sum1, explicit PGFA residual equation and distinct class responses. Test small width8 D16 heads2 lengths128/129. Persistent frozen anchors must survive state_dict round trip. No downloads.

**R2 — real prior pipeline.** Files/functions above. Dependencies none. Parallel yes. Verify order/dimension/finite/digest/provenance rejection, synthetic default rejection and explicit test allowance, deterministic special-token-masked pooling using local fixture. Root performs actual pinned-model generation separately and records success/failure as real-prior validation. Return produced artifact and metadata, never fabricate claimed live evidence.

**R3 — training integration.** Files/functions above. Dependencies fixed APIs, final integration awaits R1/R2. Parallel yes, no production-symbol overlap. Verify exact loss equation versus manual formula and BCE limit; priors frequencies full train metadata unaffected by smoke subset; new/legacy checkpoint round trips; wrong labels/model config fail; custom Adam/no scheduler resumes; existing deterministic resume tests still pass; CLI explicit override precedence. Keep dataset code unchanged by reading load_ptbxl_metadata in training.

**R4 — integration, independent review and documentation.** Root and original owners; dependencies R1/R2/R3, parallel no for integration mutations. Run focused tests then existing suite in mssnet. Generate real prior using frozen pinned model; run bounded actual PTB-XL train/valid and checkpoint test inference with small width/batch, retain report of artifact provenance and exact commands. Distinguish synthetic software checks, real text prior, actual ECG smoke, and absent full performance experiment. Do not start 100 epochs or claim paper metrics. Update Chinese instructions and optional dependencies, resolve independent review findings, report limitations and no-CUDA status.

## 8. Lead identity clarification (required R1/R4)

The shared leadwise convolutions, lead/time-pooled GRN statistics, and shared leadwise DCI are equivariant to reordering the 12 leads. PGFA attention over an unordered flattened memory would then make final predictions invariant to swapping named leads. This loses clinically meaningful lead identity. Preserve the separate lead axis but add a trainable positional embedding in `PriorGuidedFeatureAggregation`: `lead_embedding` is a parameter of shape `[1,D,12,1]`, initialized with truncated normal std 0.02. Form `memory=(Vout+lead_embedding).flatten(2).transpose(1,2)` and use it as both K and V. The prior query Q and `LN(H+Q)` stay unchanged. Time embedding is not necessary to fix lead identity and remains omitted from the default design.

This is an explicit engineering addition, conceptually inherited from the local model's learned lead embedding, rather than a claim that the paper specified positional encoding. Artifact/config documentation must mention it. Inputs retain the dataset's canonical lead order; check a real WFDB record has expected I, II, III, aVR, aVL, aVF, V1-V6 ordering during integration. R1 tests permutation sensitivity using deliberately asymmetric nonconstant lead embeddings and lead features rather than relying on a random initial output difference. The parameter persists in checkpoints. This clarification supersedes the paragraph above only where it says PGFA directly flattens Vout: it now adds lead identity first; the decision not to add DCI positional encoding is unchanged.
