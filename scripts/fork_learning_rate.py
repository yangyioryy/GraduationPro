"""Fork a completed-epoch warmup/cosine checkpoint with a lower base LR.

Weights, Adam moments, RNG and epoch progress are retained. Only the optimizer
learning rates and matching scheduler state are rebuilt at the existing phase.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from utils.schedulers import build_scheduler


def fork_checkpoint(source, output_dir, learning_rate):
    source, output_dir = Path(source).resolve(), Path(output_dir).resolve()
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if source.parent == output_dir:
        raise ValueError("Use a new output directory, separate from the source checkpoint")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Output directory must be new or empty; no existing run will be overwritten")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    saved = torch.load(source, map_location="cpu", weights_only=False)
    checkpoint = copy.deepcopy(saved)
    progress = checkpoint.get("training_progress", {})
    if not progress.get("epoch_complete", False):
        raise ValueError("This helper requires a completed-epoch checkpoint, such as best.pt")
    config = checkpoint["config"]
    schedule = checkpoint.get("scheduler_config") or config.get("scheduler_config")
    if not schedule or schedule["name"] != "warmup_cosine":
        raise ValueError("This helper supports warmup_cosine checkpoints only")
    epoch = checkpoint["epoch"]
    if not 0 <= epoch < schedule["schedule_epochs"]:
        raise ValueError("Checkpoint must precede the end of its saved scheduler horizon")
    if checkpoint["scheduler"]["last_epoch"] != epoch:
        raise ValueError("Checkpoint epoch and scheduler position disagree")
    opt_config = checkpoint.get("optimizer_config") or config["optimizer_config"]
    if learning_rate >= opt_config["lr"]:
        raise ValueError("Choose a base learning rate lower than the source checkpoint")
    if learning_rate < schedule["min_lr"]:
        raise ValueError("Base learning rate cannot be below the saved minimum learning rate")
    groups = checkpoint["optimizer"]["param_groups"]
    if len(groups) != 1:
        raise ValueError("This helper requires the project's single optimizer parameter group")

    # Reproduce the scheduler's existing position using a scalar dummy parameter;
    # the trained model and real optimizer moments are never stepped or reset.
    dummy = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.Adam([dummy], lr=learning_rate)
    scheduler = build_scheduler(optimizer, schedule)
    for _ in range(epoch):
        optimizer.step()
        scheduler.step()
    next_lr = optimizer.param_groups[0]["lr"]
    checkpoint["scheduler"] = scheduler.state_dict()
    groups[0]["lr"] = next_lr
    groups[0]["initial_lr"] = learning_rate
    old_base_lr = opt_config["lr"]
    checkpoint["optimizer_config"] = {**opt_config, "lr": learning_rate}
    config["optimizer_config"] = dict(checkpoint["optimizer_config"])
    config["scheduler_config"] = dict(schedule)
    checkpoint["scheduler_config"] = dict(schedule)
    checkpoint["training_progress"]["pending_best"] = False
    provenance = dict(source=str(source), source_sha256=digest, source_epoch=epoch,
                      old_base_learning_rate=old_base_lr, base_learning_rate=learning_rate,
                      next_epoch_learning_rate=next_lr, schedule_epochs=schedule["schedule_epochs"],
                      note="LR intervention; same weights/Adam moments/RNG and scheduler phase; no repeated warmup")
    checkpoint["learning_rate_fork"] = provenance
    config["learning_rate_fork"] = provenance
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("start.pt", "best.pt"):
        temporary = output_dir / (filename + ".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(output_dir / filename)
    (output_dir / "fork.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Source checkpoint changed during fork")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--learning-rate", type=float, required=True,
                        help="New BASE learning rate; next-epoch LR follows the existing cosine phase")
    args = parser.parse_args()
    result = fork_checkpoint(args.checkpoint, args.output_dir, args.learning_rate)
    print(json.dumps(result, indent=2))
    print("Resume from:", args.output_dir / "start.pt")


if __name__ == "__main__":
    main()
