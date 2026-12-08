"""Epoch schedulers with a fixed, checkpointed warmup/cosine horizon."""
import math
import torch


def scheduler_config(args, checkpoint=None):
    saved = (checkpoint or {}).get("scheduler_config") or (checkpoint or {}).get("config", {}).get("scheduler_config")
    if saved is not None:
        config = dict(saved)
    elif args.scheduler == "warmup_cosine":
        config = dict(name=args.scheduler, schedule_epochs=args.schedule_epochs if args.schedule_epochs is not None else args.epochs,
                      warmup_epochs=args.warmup_epochs, warmup_start_factor=args.warmup_start_factor, min_lr=args.min_lr)
    else:
        config = dict(name=args.scheduler, step_size=max(args.epochs // 2, 1), gamma=.1)
        state = (checkpoint or {}).get("scheduler")
        if state:
            config.update(step_size=state["step_size"], gamma=state["gamma"])
    if config["name"] == "warmup_cosine":
        if checkpoint is not None and not checkpoint.get("scheduler"):
            raise ValueError("warmup_cosine checkpoint requires scheduler state")
        required = {"name", "schedule_epochs", "warmup_epochs", "warmup_start_factor", "min_lr"}
        if set(config) != required:
            raise ValueError("Incomplete or unknown warmup_cosine configuration")
        horizon, warmup = config["schedule_epochs"], config["warmup_epochs"]
        if type(horizon) is not int or horizon <= 0:
            raise ValueError("schedule_epochs must be positive")
        if type(warmup) is not int or not 0 <= warmup < horizon:
            raise ValueError("warmup_epochs must be nonnegative and less than schedule_epochs; use 0 for pure cosine")
        factor, minimum = config["warmup_start_factor"], config["min_lr"]
        if not math.isfinite(factor) or not 0 < factor <= 1:
            raise ValueError("warmup_start_factor must be in (0,1]")
        if not math.isfinite(minimum) or not 0 <= minimum <= args.learning_rate:
            raise ValueError("min_lr must be between zero and the base learning rate")
        if args.epochs > horizon:
            raise ValueError("--epochs must not exceed --schedule-epochs")
    elif config["name"] not in ("none", "step"):
        raise ValueError("Unknown scheduler")
    return config


def build_scheduler(optimizer, config):
    if config["name"] == "none":
        return None
    if config["name"] == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["step_size"], gamma=config["gamma"])
    warmup = config["warmup_epochs"]
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["schedule_epochs"] - warmup, eta_min=config["min_lr"])
    if warmup == 0:
        return cosine
    linear = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=config["warmup_start_factor"], total_iters=warmup)
    return torch.optim.lr_scheduler.SequentialLR(optimizer, [linear, cosine], milestones=[warmup])
