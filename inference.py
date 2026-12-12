"""Evaluate a saved ECG checkpoint on PTB-XL fold 10."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataloader import DEFAULT_LABELS, create_dataloaders
from models.factory import build_model_from_checkpoint, checkpoint_architecture
from utils.paper_loss import build_loss, prediction_logits, restore_checkpoint_loss_options
from options import build_parser
from train_interface import resolve_device
from utils.metrics import compute_multilabel_metrics


def build_inference_parser():
    parser = build_parser("Run ECG checkpoint inference on the official PTB-XL test fold")
    parser.set_defaults(batch_size=1)
    parser.add_argument(
        "--output-prefix", type=Path, default=Path("runs/mssnet/test_predictions")
    )
    parser.add_argument(
        "--progress-every-batches",
        type=int,
        default=10,
        help="Print inference progress every N batches",
    )
    return parser


def write_prediction_outputs(
    output_prefix: str | Path,
    record_ids,
    targets: np.ndarray,
    probabilities: np.ndarray,
    labels=DEFAULT_LABELS,
    threshold: float = 0.5,
) -> tuple[Path, Path]:
    """Write per-record targets, probabilities, and predictions plus metrics."""
    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities)
    predictions = (probabilities >= threshold).astype(np.int32)
    table = {"ecg_id": [int(value) for value in record_ids]}
    for index, label in enumerate(labels):
        table[f"{label}_true"] = targets[:, index].astype(int)
        table[f"{label}_probability"] = probabilities[:, index]
        table[f"{label}_prediction"] = predictions[:, index]
    csv_path = output_prefix.with_suffix(".csv")
    json_path = output_prefix.with_suffix(".json")
    pd.DataFrame(table).to_csv(csv_path, index=False)
    summary = {
        "split": "test",
        "fold": 10,
        "record_count": len(record_ids),
        "labels": list(labels),
        "threshold": threshold,
        "metrics": compute_multilabel_metrics(targets, probabilities, labels, threshold),
    }
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    return csv_path, json_path


@torch.no_grad()
def main(argv=None) -> int:
    parser = build_inference_parser()
    args = parser.parse_args(argv)
    if args.checkpoint is None:
        parser.error("--checkpoint is required")
    if args.max_test_batches is not None and args.max_test_batches <= 0:
        parser.error("--max-test-batches must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.progress_every_batches <= 0:
        parser.error("--progress-every-batches must be positive")
    device = resolve_device(args.device)
    print(f"Preparing fold-10 inference on {device}...", flush=True)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    loss_config = checkpoint.get("loss_config", {"name": "bce"})
    restore_checkpoint_loss_options(args, loss_config, len(DEFAULT_LABELS))
    print("Resolved loss_config: " + json.dumps(loss_config, allow_nan=False), flush=True)
    if checkpoint.get("labels") != list(DEFAULT_LABELS):
        raise ValueError("Checkpoint label order does not match the configured PTB-XL labels")
    name, architecture = checkpoint_architecture(checkpoint)
    for key, default in (("fusion_value_norm", "none"), ("morphology_residual_scale", 1.0)):
        value = getattr(args, key)
        if (key in args._explicit and value != architecture.get(key, default)) or (name != "paper" and value != default):
            raise ValueError(f"Explicit --{key.replace(chr(95), chr(45))} contradicts checkpoint architecture")
    saved_config = checkpoint.get("config", {})
    samples = int(saved_config.get("samples", args.samples))
    base_dim = int(saved_config.get("base_dim", args.base_dim))
    _, _, test_loader = create_dataloaders(
        args.data_root,
        batch_size=args.batch_size,
        samples=samples,
        num_workers=args.num_workers,
        seed=args.seed,
        max_test_records=args.max_test_records,
    )
    model = build_model_from_checkpoint(checkpoint, labels=DEFAULT_LABELS).to(device)
    criterion = build_loss(checkpoint.get("loss_config", {"name": "bce"})).to(device)
    model.eval()

    ids, targets_all, probabilities_all = [], [], []
    total_batches = len(test_loader)
    if args.max_test_batches is not None:
        total_batches = min(total_batches, args.max_test_batches)
    total_records = min(len(test_loader.dataset), total_batches * args.batch_size)
    started = time.perf_counter()
    print(
        f"Starting fold-10 inference: {total_records} records, {total_batches} batches, "
        f"batch_size={args.batch_size}, progress_every={args.progress_every_batches} batches",
        flush=True,
    )
    for batch_index, (inputs, targets, record_ids) in enumerate(test_loader):
        if batch_index >= total_batches:
            break
        logits = model(inputs.to(device))
        ids.extend(int(value) for value in record_ids)
        targets_all.append(targets.numpy())
        probabilities_all.append(torch.sigmoid(prediction_logits(logits, criterion)).cpu().numpy())
        completed_batches = batch_index + 1
        if (
            completed_batches % args.progress_every_batches == 0
            or completed_batches == total_batches
        ):
            elapsed = time.perf_counter() - started
            processed_records = len(ids)
            records_per_second = processed_records / max(elapsed, 1e-9)
            remaining_records = max(total_records - processed_records, 0)
            eta_seconds = remaining_records / max(records_per_second, 1e-9)
            print(
                f"Inference progress: batch {completed_batches}/{total_batches}, "
                f"records {processed_records}/{total_records}, elapsed={elapsed:.1f}s, "
                f"speed={records_per_second:.2f} records/s, ETA={eta_seconds:.1f}s",
                flush=True,
            )
    if not ids:
        raise RuntimeError("No test records were evaluated; check fold 10 and smoke limits")

    targets = np.concatenate(targets_all)
    probabilities = np.concatenate(probabilities_all)
    output_prefix = args.output_prefix
    if not output_prefix.is_absolute():
        output_prefix = Path.cwd() / output_prefix
    csv_path, json_path = write_prediction_outputs(
        output_prefix, ids, targets, probabilities, DEFAULT_LABELS, args.threshold
    )
    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "split": "test",
        "fold": 10,
        "record_count": len(ids),
        "device": str(device),
        "labels": list(DEFAULT_LABELS),
        "threshold": args.threshold,
        "smoke_max_test_batches": args.max_test_batches,
        "loss_config": checkpoint.get("loss_config", {"name": "bce"}),
        "probability_logits": "calibrated" if checkpoint.get("loss_config", {}).get("name") == "paper" else "raw",
    }
    with json_path.open("r", encoding="utf-8") as stream:
        output_summary = json.load(stream)
    output_summary.update(summary)
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(output_summary, stream, indent=2, allow_nan=False)
    print(f"Evaluated {len(ids)} fold-10 records on {device}")
    print(f"Predictions: {csv_path}")
    print(f"Metrics: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
