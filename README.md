# MSS-Net on PTB-XL

This repository trains the supplied MSS-Net architecture on the local PTB-XL 500 Hz release. It predicts the five diagnostic superclasses `NORM`, `MI`, `STTC`, `CD`, and `HYP` as a multilabel task. The official patient-respecting split is used: folds 1-8 for training, fold 9 for validation, and fold 10 for final evaluation.

## Environment

Use the `mssnet` Conda environment for every command. From PowerShell:

```powershell
conda activate mssnet
python -m pip install -r requirements.txt
```

The default data root points to the PTB-XL copy in `datasets/ptb-xl-1.0.3/...`. It must contain `ptbxl_database.csv`, `scp_statements.csv`, and `records500/`.

## Bounded CPU smoke run

This uses actual records while keeping sequence length, width, and batch counts small. It verifies forward/backward training, checkpoint writing, fold-10 inference, and CSV/JSON export; it is not a convergence or model-quality result.

```powershell
python train_interface.py --device cpu --epochs 1 --batch-size 1 --samples 512 --base-dim 8 --max-train-records 2 --max-valid-records 2 --max-train-batches 1 --max-valid-batches 1 --output-dir runs/smoke
python inference.py --device cpu --checkpoint runs/smoke/best.pt --samples 512 --batch-size 1 --max-test-records 2 --max-test-batches 1 --output-prefix runs/smoke/test_predictions
```

Expected outputs are `runs/smoke/best.pt`, `runs/smoke/last.pt`, `runs/smoke/train_log.jsonl`, `runs/smoke/test_predictions.csv`, and `runs/smoke/test_predictions.json`.

## Full training and test evaluation

```powershell
python -u train_interface.py --device auto --epochs 30 --batch-size 8 --samples 5000 --log-every-steps 20 --checkpoint-every-steps 100 --output-dir runs/mssnet
python inference.py --device auto --checkpoint runs/mssnet/best.pt --samples 5000 --batch-size 8 --output-prefix runs/mssnet/test_predictions
```

Training prints loss, progress, elapsed time, speed, and estimated time remaining every 20 batches by default. It appends these records to `runs/mssnet/train_log.jsonl` and atomically updates `runs/mssnet/last.pt` every 100 batches by default; both intervals can be changed with `--log-every-steps` and `--checkpoint-every-steps`.

Press Ctrl+C to stop gracefully. The trainer finishes the current training batch, saves its state, and exits; if interrupted during validation, it saves the completed training batches and reruns validation after resuming. Resume with the same model/data options and output directory:

```powershell
python -u train_interface.py --device auto --epochs 30 --batch-size 8 --samples 5000 --log-every-steps 20 --checkpoint-every-steps 100 --checkpoint runs/mssnet/last.pt --output-dir runs/mssnet
```

The checkpoint records the epoch and next batch, optimizer and scheduler, data-loader shuffle state, and random-number-generator states so a mid-epoch resume continues from the saved batch. A sudden power loss or forced process termination can lose work since the most recent periodic checkpoint. `--device auto` uses CUDA when available and otherwise falls back to CPU. On CPU, full training and fold-10 evaluation may take a long time; lower `--samples`, `--base-dim`, or explicit record/batch limits only for smoke checks. Test predictions include each `ecg_id`, ground truth, probability, and thresholded prediction for every class. Undefined per-class ranking metrics (for example, a smoke subset with only one target value) are written as JSON `null`.

## Scope and limitations

This code is an engineering/training pipeline, not a clinically validated diagnostic system. Results on the PTB-XL test fold alone do not establish external-dataset generalization or clinical effectiveness.
