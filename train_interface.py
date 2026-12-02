"""Train MSS-Net on official PTB-XL folds 1-8 with fold 9 validation."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dataloader import DEFAULT_LABELS, create_dataloaders
from models import MSS_net
from options import build_parser
from utils.metrics import compute_multilabel_metrics


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in the mssnet environment")
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _batches(loader, limit):
    for index, batch in enumerate(loader):
        if limit is not None and index >= limit:
            break
        yield batch


def _run_train_epoch(model, loader, optimizer, criterion, device, max_batches=None):
    model.train()
    losses = []
    for inputs, targets, _ in _batches(loader, max_batches):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        if not torch.isfinite(loss):
            raise RuntimeError("Training loss became non-finite")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    if not losses:
        raise RuntimeError("Training loader produced no batches; check fold and smoke limits")
    return float(np.mean(losses))


@torch.no_grad()
def _run_validation(model, loader, criterion, device, max_batches=None):
    model.eval()
    losses, targets_all, probs_all = [], [], []
    for inputs, targets, _ in _batches(loader, max_batches):
        inputs, targets = inputs.to(device), targets.to(device)
        logits = model(inputs)
        losses.append(float(criterion(logits, targets).cpu()))
        targets_all.append(targets.cpu().numpy())
        probs_all.append(torch.sigmoid(logits).cpu().numpy())
    if not losses:
        raise RuntimeError("Validation loader produced no batches; check fold and smoke limits")
    return (
        float(np.mean(losses)),
        np.concatenate(targets_all),
        np.concatenate(probs_all),
    )


def _save_checkpoint(path, model, optimizer, scheduler, epoch, best_metric, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
            "labels": list(DEFAULT_LABELS),
            "config": config,
        },
        temporary,
    )
    temporary.replace(path)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.epochs <= 0 or args.batch_size <= 0:
        raise SystemExit("--epochs and --batch-size must be positive")
    if args.base_dim < 2 or args.base_dim % 2:
        raise SystemExit("--base-dim must be an even integer (the model uses 8 attention heads)")
    if args.max_train_batches is not None and args.max_train_batches <= 0:
        raise SystemExit("--max-train-batches must be positive")
    if args.max_valid_batches is not None and args.max_valid_batches <= 0:
        raise SystemExit("--max-valid-batches must be positive")

    seed_everything(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_loader, valid_loader, _ = create_dataloaders(
        args.data_root,
        batch_size=args.batch_size,
        samples=args.samples,
        num_workers=args.num_workers,
        seed=args.seed,
        max_train_records=args.max_train_records,
        max_valid_records=args.max_valid_records,
        max_test_records=args.max_test_records,
    )
    model = MSS_net(nOUT=len(DEFAULT_LABELS), base_dim=args.base_dim).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=max(args.epochs // 2, 1), gamma=0.1
    )
    start_epoch = 1
    best_metric = float("-inf")
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        if checkpoint.get("labels") != list(DEFAULT_LABELS):
            raise ValueError("Checkpoint label order does not match the configured PTB-XL labels")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_metric = float(checkpoint.get("best_metric", best_metric))

    config = {
        "data_root": str(args.data_root.resolve()),
        "samples": args.samples,
        "base_dim": args.base_dim,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": str(device),
        "labels": list(DEFAULT_LABELS),
        "train_folds": "1-8",
        "validation_fold": 9,
        "smoke_limits": {
            "train_records": args.max_train_records,
            "valid_records": args.max_valid_records,
            "train_batches": args.max_train_batches,
            "valid_batches": args.max_valid_batches,
        },
    }
    log_path = args.output_dir / "train_log.jsonl"
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.perf_counter()
        train_loss = _run_train_epoch(
            model, train_loader, optimizer, criterion, device, args.max_train_batches
        )
        valid_loss, targets, probabilities = _run_validation(
            model, valid_loader, criterion, device, args.max_valid_batches
        )
        metrics = compute_multilabel_metrics(targets, probabilities)
        scheduler.step()
        val_ap = metrics["macro_average_precision"]
        score = float(val_ap) if val_ap is not None else -valid_loss
        if score > best_metric:
            best_metric = score
            _save_checkpoint(
                args.output_dir / "best.pt", model, optimizer, scheduler, epoch, best_metric, config
            )
        _save_checkpoint(
            args.output_dir / "last.pt", model, optimizer, scheduler, epoch, best_metric, config
        )
        result = {
            "epoch": epoch,
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "validation_metrics": metrics,
            "seconds": time.perf_counter() - started,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "device": str(device),
        }
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, allow_nan=False) + "\n")
        print(
            f"epoch {epoch}/{args.epochs}: train_loss={train_loss:.5f} "
            f"valid_loss={valid_loss:.5f} macro_AP={val_ap} device={device}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
