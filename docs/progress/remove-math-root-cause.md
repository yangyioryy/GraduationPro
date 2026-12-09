# Remove forced math attention: diagnosis (2026-12-09)

## Root cause and evidence

The current paper entrypoints force math SDPA rather than leaving kernel selection to PyTorch. `options.py:31` sets `attention_backend="math"` in the paper preset, and `options.py:39-40` repeats this default for `--model paper`. `train_interface.py:363-366` restores saved backend metadata and selects math for old paper checkpoints without that metadata. Thus deleting only a command-line argument from a launch command does not remove forced math, including on resume.

`utils/attention.py:15-16` returns `sdpa_kernel([SDPBackend.MATH])`. Training wraps forward/loss/backward in this context at `train_interface.py:186`; validation wraps forward at line 284. This is a runtime policy, not a model parameter or architecture change. This inspection confirms the forcing path; it does not reproduce GPU OOM or measure server speed. The historical audit `stable-attention-audit.md:28` already calculates that B=8, 12 leads, 8 heads and T=625 produces 300 million score elements, or 1.20 GB for one float32 tensor alone.

## Minimal complete removal

1. Remove CLI declaration, preset field and post-parse paper default from `options.py`.
2. Remove the attention helper import, train/validation keyword parameters, wrappers and call-site arguments from `train_interface.py`; preserve the exact order of loss finite check, backward, gradient finite check, optimizer step and progress updates.
3. Remove resume backend restoration/validation entirely. Ignore old `config.attention_backend` values, including math, auto, absent or unknown values. Backend metadata is not strict architecture metadata; leave all weights, model configs, optimizer/scheduler/progress restoration untouched.
4. Remove backend fields in new config, batch and epoch logs. `_save_numerical_failure` directly indexes `config["attention_backend"]` at line 89: remove this field so diagnostics work with backend-free config instead of raising KeyError while handling the original numerical error.
5. Delete `utils/attention.py` after removing imports. Do not replace it with another forced backend, batch reduction or architecture change.
6. Update current reproduction commands and explanations in `docs/reproduction/全量训练复现指令.md` and `resume-best5-lr3e-4.md`; remove both math flags and obsolete upload instructions for the deleted helper. Clearly mark `stable-attention-fix-2026-12-08.md` as historical/superseded if retained. Preserve prior evidence/report artifacts instead of rewriting their historical results.

## Tests and verification gaps

`tests/test_attention_stability.py` contains three backend-specific tests (defaults/resume override, context restoration, synthetic math-vs-double reference). Remove obsolete math tests and replace defaults/resume coverage with absence/rejection of CLI plus old-checkpoint metadata ignoring for both legacy and paper architectures. Old checkpoint values math/auto/absent/unknown must not re-enable a policy or fail restoration.

Keep and adapt the parametrized loss/backward nonfinite test. Remove its train keyword and pass backend-free config to the saver. It already verifies optimizer not called, unchanged weights and progress, input/target/gradient/runtime/RNG evidence, and best/last preservation. Current test starts with empty Adam state, so populated Adam invariance is a meaningful additional verification if practical. A finite train and validation smoke verifies removed contexts did not alter API wiring; inspect new saved config and logs for absence of backend fields. Full suite should cover remaining resume/scheduler/model compatibility.

No CUDA allocation/timing/convergence conclusions follow from CPU tests. Removing forced math delegates backend selection to PyTorch and does not prohibit PyTorch choosing math when appropriate. The numerical fail-fast protection remains necessary because the previously observed fused CPU failure can recur; it aborts and records evidence rather than repairing gradients.

## Reproduction boundary

Static reproduction: parse `--preset paper` or `--model paper`, or resume an old paper checkpoint lacking backend metadata, then inspect the selected backend and context paths above. Actual server OOM/slowness was user-reported and was not executed here. No production code or existing report was edited by this diagnosis.
