# Remove forced math attention — completed 2026-12-09

User requested removing forced math attention due to GPU memory and speed costs, while aborting numerical failures.

Removed --attention-backend, paper defaults, resume policy, train/validation contexts, new backend metadata and utils/attention.py. Old checkpoint backend metadata is ignored. Preserved nonfinite loss and gradient checks before optimizer.step and separate failure.pt/json evidence without overwriting best/last. Updated fresh baseLR3e-4/100-epoch and branch-resume commands; historical investigation marked superseded.

Verification: 115 pytest tests passed (17.08s); regressions cover removed CLI, old metadata including unknown values, external PyTorch selection, NaN/Inf loss and gradients, populated Adam invariance and failure evidence. Actual real-prior paper CPU small training epoch1 and obsolete-math-metadata resume epoch2 passed. Five documented train commands parse. Regression verified original HEAD paper parser forces math and current parser no longer has backend field. Independent debugger reviewed final diff and approved with no findings.

Evidence: runs/remove-math-validation/verification.json and verify.py; diagnosis docs/progress/remove-math-root-cause.md. Local PyTorch 2.15.0+cpu; no server/CUDA memory/timing or full convergence verification. Runtime selection delegates to PyTorch and may use math when its normal dispatch requires it.

Prior user edits and reports preserved. No server training launched.
