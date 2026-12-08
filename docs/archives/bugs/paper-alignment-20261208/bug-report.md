# Paper-aligned collapse fix — 2026-12-08

User confirmed: align implementation with explicit paper mechanisms/settings except retain practical batch size 8; use local CPU experiments to test whether collapse improves. Do not silently substitute AdamW, lower weight decay, remove H+Q, or call undocumented author-code details explicit paper requirements.

Reproduction and cause evidence: docs/reproduction/training-collapse-diagnosis-2026-12-08.md; runs/training-diagnosis-20261208/{cpu_checkpoint_diagnosis,controlled_cpu_experiment,head_ablation}.json. Downloaded best (epoch 28) and last (epoch 84) give identical predictions for real/zero/noise inputs. ECG weights and gradients collapse; fixed text shortcut plus coupled L2 contributes. Optimizer-only changes were insufficient on a fixed five-record CPU experiment.

Acceptance: evidence-grounded changes with versioned checkpoint compatibility; preserve original server checkpoints; meaningful pre/post tests and local training comparison; document remaining unknowns honestly. Prior user .gitignore/workflow-state changes and nested author checkout must be preserved. No new server training is authorized or needed.
