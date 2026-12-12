"""Train MSS-Net on official PTB-XL folds 1-8 with fold 9 validation."""

from __future__ import annotations

import json
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dataloader import DEFAULT_LABELS, create_dataloaders
from models.factory import build_model, build_model_from_checkpoint, checkpoint_architecture
from utils.clinical_prior import load_clinical_prior
from utils.paper_loss import (build_loss, prediction_logits, make_bce_loss_config,
                             restore_checkpoint_loss_options, validate_loss_config)
from dataloader import load_ptbxl_metadata, TRAIN_FOLDS
from options import build_parser
from utils.metrics import compute_multilabel_metrics
from utils.schedulers import scheduler_config as resolve_scheduler_config, build_scheduler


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


class TrainingNumericalError(RuntimeError):
    """Nonfinite loss/gradients: abort before the optimizer can corrupt state."""

    def __init__(self, *, stage, epoch, batch, inputs, targets, record_ids,
                 bad_gradient_names=(), loss=None):
        self.inputs = inputs.detach().cpu().clone()
        self.targets = targets.detach().cpu().clone()
        if isinstance(record_ids, torch.Tensor):
            record_ids = record_ids.detach().cpu().tolist()
        self.diagnostics = {
            "stage": stage, "epoch": epoch, "batch": batch,
            "record_ids": list(record_ids),
            "bad_gradient_names": list(bad_gradient_names),
            "loss": float(loss.detach().cpu()) if loss is not None and torch.isfinite(loss) else None,
            "loss_repr": str(float(loss.detach().cpu())) if loss is not None else None,
        }
        super().__init__(f"Nonfinite training {stage} at epoch {epoch}, batch {batch}, "
                         f"ECG IDs {self.diagnostics['record_ids']}; "
                         f"bad gradients: {list(bad_gradient_names)}")


def _save_numerical_failure(output_dir, error, model, optimizer, scheduler,
                            best_metric, config, progress_state):
    """Write separate evidence without replacing last.pt or best.pt."""
    path = output_dir / "failure.pt"
    _save_checkpoint(path, model, optimizer, scheduler, error.diagnostics["epoch"],
                     best_metric, config, progress_state)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    gradients = {name: parameter.grad.detach().cpu().clone()
                 for name, parameter in model.named_parameters() if parameter.grad is not None}
    runtime = {"torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
               "device": str(next(model.parameters()).device),
               "dtype": str(next(model.parameters()).dtype)}
    payload["failure"] = {**error.diagnostics, "inputs": error.inputs,
                          "targets": error.targets, "gradients": gradients, "runtime": runtime}
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    metadata = {**error.diagnostics, "runtime": runtime,
                "checkpoint": str(path), "input_shape": list(error.inputs.shape),
                "target_shape": list(error.targets.shape)}
    (output_dir / "failure.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    return path


class TrainingInterrupted(Exception):
    """Raised after a requested stop has reached a safe checkpoint boundary."""


def _capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def _append_jsonl(path: Path, result: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(result, allow_nan=False) + "\n")
        stream.flush()


def _nonfinite_gradient_names(model):
    """Check gradients on the model device, with one host decision when finite."""
    names, checks = [], []
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        if gradient is not None:
            values = gradient.coalesce().values() if gradient.is_sparse else gradient
            names.append(name)
            checks.append(torch.isfinite(values).all())
    if not checks:
        return []
    finite = torch.stack(checks)
    if bool(finite.all()):
        return []
    # Transfer per-parameter flags only on failure, for the existing diagnostics.
    return [name for name, is_finite in zip(names, finite.tolist()) if not is_finite]


def _run_train_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    max_batches=None,
    *,
    epoch=1,
    total_epochs=1,
    progress_state=None,
    log_every_steps=20,
    checkpoint_every_steps=100,
    log_path=None,
    checkpoint_callback=None,
    stop_requested=None,
):
    model.train()
    total_batches = min(len(loader), max_batches) if max_batches is not None else len(loader)
    if total_batches <= 0:
        raise RuntimeError("Training loader produced no batches; check fold and smoke limits")
    if log_every_steps <= 0 or checkpoint_every_steps <= 0:
        raise ValueError("log and checkpoint intervals must be positive")

    if progress_state is None:
        generator = getattr(loader, "generator", None)
        progress_state = {
            "epoch": epoch,
            "epoch_complete": False,
            "next_batch": 0,
            "loss_sum": 0.0,
            "loss_count": 0,
            "elapsed_seconds": 0.0,
            "train_loader_generator_state": generator.get_state().clone()
            if generator is not None else None,
        }
    start_batch = int(progress_state.get("next_batch", 0))
    if not 0 <= start_batch <= total_batches:
        raise ValueError(
            f"Checkpoint batch {start_batch} is outside this epoch's {total_batches} batches"
        )
    loss_sum = float(progress_state.get("loss_sum", 0.0))
    loss_count = int(progress_state.get("loss_count", 0))
    previous_elapsed = float(progress_state.get("elapsed_seconds", 0.0))
    session_started = time.perf_counter()
    iterator = iter(loader)
    batch_ready_at = time.perf_counter()

    for batch_index, batch in enumerate(iterator):
        if batch_index >= total_batches:
            break
        batch_started = batch_ready_at
        if batch_index < start_batch:
            batch_ready_at = time.perf_counter()
            continue

        inputs, targets, record_ids = batch
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        if not torch.isfinite(loss):
            raise TrainingNumericalError(stage="loss", epoch=epoch, batch=batch_index + 1,
                inputs=inputs, targets=targets, record_ids=record_ids, loss=loss)
        batch_loss = float(loss.detach().cpu())
        loss.backward()
        bad_gradients = _nonfinite_gradient_names(model)
        if bad_gradients:
            raise TrainingNumericalError(stage="backward", epoch=epoch, batch=batch_index + 1,
                inputs=inputs, targets=targets, record_ids=record_ids,
                bad_gradient_names=bad_gradients, loss=loss)
        optimizer.step()
        loss_sum += batch_loss
        loss_count += 1

        step = batch_index + 1
        elapsed = time.perf_counter() - session_started
        epoch_elapsed = previous_elapsed + elapsed
        processed_this_session = max(step - start_batch, 1)
        seconds_per_batch = elapsed / processed_this_session
        remaining = max(total_batches - step, 0)
        progress_state.update(
            {
                "epoch": epoch,
                "epoch_complete": False,
                "next_batch": step,
                "loss_sum": loss_sum,
                "loss_count": loss_count,
                "elapsed_seconds": epoch_elapsed,
            }
        )

        should_log = step % log_every_steps == 0 or step == total_batches
        should_checkpoint = step % checkpoint_every_steps == 0 or step == total_batches
        if should_log:
            average_loss = loss_sum / loss_count
            batch_seconds = time.perf_counter() - batch_started
            speed = processed_this_session / max(elapsed, 1e-9)
            eta_seconds = remaining * seconds_per_batch
            record = {
                "event": "batch",
                "epoch": epoch,
                "total_epochs": total_epochs,
                "batch": step,
                "total_batches": total_batches,
                "batch_loss": batch_loss,
                "train_loss_running": average_loss,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "batch_seconds": batch_seconds,
                "elapsed_seconds": epoch_elapsed,
                "batches_per_second": speed,
                "eta_seconds": eta_seconds,
                "device": str(device),
            }
            print(
                f"epoch {epoch}/{total_epochs} batch {step}/{total_batches}: "
                f"loss={batch_loss:.5f} avg_loss={average_loss:.5f} "
                f"elapsed={epoch_elapsed:.1f}s speed={speed:.2f} batch/s "
                f"ETA={eta_seconds:.1f}s device={device}",
                flush=True,
            )
            if log_path is not None:
                _append_jsonl(log_path, record)

        if should_checkpoint and checkpoint_callback is not None:
            checkpoint_callback(progress_state)

        batch_ready_at = time.perf_counter()
        if stop_requested is not None and stop_requested():
            if checkpoint_callback is not None and not should_checkpoint:
                checkpoint_callback(progress_state)
            raise TrainingInterrupted("Stop requested after saving the current batch")

    if loss_count == 0:
        raise RuntimeError("Training loader produced no batches; check fold and smoke limits")
    if int(progress_state.get("next_batch", 0)) != total_batches:
        raise RuntimeError("Training loader ended before the requested batches were processed")
    return loss_sum / loss_count


@torch.no_grad()
def _run_validation(model, loader, criterion, device, max_batches=None, stop_requested=None,
                    fusion_stats=None, fusion_value_stats=None):
    model.eval()
    losses, targets_all, probs_all = [], [], []
    fusion = getattr(model, "fusion", None)
    gate = getattr(fusion, "gate", None)
    value_reductions = {}
    sink_installed = False
    if fusion_value_stats is not None:
        fusion_value_stats.clear()
    def collect_values(values):
        if not value_reductions:
            value_reductions.update(values)
        fusion.diagnostic_sink = None
    totals = {}
    record_count = 0
    if fusion_stats is not None:
        fusion_stats.clear()

    def collect_gate(module, inputs, scores):
        nonlocal record_count
        weights = scores.detach().softmax(dim=-1)
        record_count += weights.shape[0]
        batch = {"sum": weights.sum(dim=0), "min": weights.amin(dim=0),
                 "max": weights.amax(dim=0),
                 "near_single": (weights.amax(dim=1) >= .999).sum(),
                 "entropy": -(weights * weights.clamp_min(torch.finfo(weights.dtype).tiny).log()).sum()}
        if not totals:
            totals.update(batch)
        else:
            totals["sum"].add_(batch["sum"])
            totals["min"] = torch.minimum(totals["min"], batch["min"])
            totals["max"] = torch.maximum(totals["max"], batch["max"])
            totals["near_single"].add_(batch["near_single"])
            totals["entropy"].add_(batch["entropy"])

    hook = gate.register_forward_hook(collect_gate) if fusion_stats is not None and gate is not None else None
    try:
        if fusion_value_stats is not None and hasattr(fusion, "diagnostic_sink"):
            if fusion.diagnostic_sink is not None:
                raise ValueError("Fusion diagnostic sink already installed")
            fusion.diagnostic_sink = collect_values
            sink_installed = True
        for inputs, targets, _ in _batches(loader, max_batches):
            if stop_requested is not None and stop_requested():
                raise TrainingInterrupted("Stop requested during validation")
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            losses.append(float(criterion(logits, targets).cpu()))
            targets_all.append(targets.cpu().numpy())
            probs_all.append(torch.sigmoid(prediction_logits(logits, criterion)).cpu().numpy())
        if not losses:
            raise RuntimeError("Validation loader produced no batches; check fold and smoke limits")
        if record_count:
            # One device-to-host transfer after validation; no hook synchronizations.
            packed = torch.cat((totals["sum"] / record_count, totals["min"], totals["max"],
                                (totals["near_single"] / record_count).reshape(1),
                                (totals["entropy"] / record_count).reshape(1))).cpu().tolist()
            width = totals["sum"].numel()
            fusion_stats.update(record_count=record_count, mean=packed[:width],
                                min=packed[width:2 * width], max=packed[2 * width:3 * width],
                                near_single_branch_fraction=packed[-2],
                                scope="full_validation", entropy_mean=packed[-1],
                                entropy_normalized_mean=packed[-1] / np.log(width),
                                near_single_branch_threshold=.999)
        if value_reductions:
            fusion_value_stats.update(scope="first_validation_batch", batch_count=1,
                                      record_count=value_reductions["record_count"], branches=["F1", "F2", "F3"])
            keys = ("feature_rms", "projected_pre_norm_rms", "projected_post_norm_rms")
            packed_values = torch.stack([value_reductions[k] for k in keys]).cpu().tolist()
            fusion_value_stats.update(zip(keys, packed_values))
        return float(np.mean(losses)), np.concatenate(targets_all), np.concatenate(probs_all)
    finally:
        if sink_installed:
            fusion.diagnostic_sink = None
        if hook is not None:
            hook.remove()


def _save_checkpoint(
    path, model, optimizer, scheduler, epoch, best_metric, config, progress_state=None
):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    progress = progress_state or {
        "epoch": epoch,
        "epoch_complete": True,
        "next_batch": 0,
        "loss_sum": 0.0,
        "loss_count": 0,
        "elapsed_seconds": 0.0,
        "train_loader_generator_state": None,
    }
    torch.save(
        {
            "checkpoint_version": 3,
            "model_name": getattr(model, "model_name", config.get("model_name", "legacy")),
            "model_config": getattr(model, "model_config", config.get("model_config", {})),
            "prior_metadata": getattr(model, "prior_metadata", None),
            "loss_config": config.get("loss_config", {"name": "bce"}),
            "optimizer_config": config.get("optimizer_config"),
            "scheduler_config": config.get("scheduler_config"),
            "selection_metric": config.get("selection_metric", "macro_ap"),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": int(progress.get("epoch", epoch)),
            "best_metric": best_metric,
            "labels": list(DEFAULT_LABELS),
            "config": config,
            "training_progress": {
                key: value.clone() if isinstance(value, torch.Tensor) else value
                for key, value in progress.items()
            },
            "rng_state": _capture_rng_state(),
        },
        temporary,
    )
    temporary.replace(path)


def architecture_config(args):
    config = {"base_dim": args.base_dim}
    if args.model == "paper":
        config.update(fusion_dim=args.fusion_dim, num_heads=args.attention_heads,
                      kv_stride=args.kv_stride, fusion_stride=args.fusion_stride, dropout=getattr(args, "dropout", 0.0),
                      revision=args.paper_revision, prior_mode=args.prior_mode,
                      fusion_gate_norm=args.fusion_gate_norm, dci_input_norm=args.dci_input_norm,
                      backbone_dropout=args.backbone_dropout, dci_mode=args.dci_mode,
                      fusion_value_norm=args.fusion_value_norm, morphology_residual_scale=args.morphology_residual_scale)
    return config


def training_class_frequencies(data_root):
    """All supported records in folds 1-8; deliberately before smoke truncation."""
    metadata = load_ptbxl_metadata(data_root)
    train = metadata.loc[metadata["strat_fold"].isin(TRAIN_FOLDS)]
    if train.empty:
        raise ValueError("No eligible training records for class frequencies")
    return np.stack(train["target"]).mean(axis=0).tolist()


def restore_resume_options(args, checkpoint):
    restore_checkpoint_loss_options(args, checkpoint.get("loss_config", {"name": "bce"}), len(DEFAULT_LABELS))
    name, architecture = checkpoint_architecture(checkpoint)
    if "preset" in args._explicit and args.preset != name:
        raise ValueError("Explicit --preset contradicts checkpoint architecture")
    saved = checkpoint.get("config", {})
    values = dict(model=name, loss=checkpoint.get("loss_config", {}).get("name", "bce"),
                  exclude_norm_bias_from_weight_decay=False)
    names = {"num_heads": "attention_heads", "revision": "paper_revision"}
    values.update({names.get(k, k): v for k, v in architecture.items()})
    for key in ("samples", "batch_size", "seed"):
        if key in saved:
            values[key] = saved[key]
    loss = checkpoint.get("loss_config", {})
    values.update({k: loss[k] for k in ("tau", "gamma_pos", "gamma_neg", "label_smoothing") if k in loss})
    opt = checkpoint.get("optimizer_config") or saved.get("optimizer_config")
    if opt:
        values.update(optimizer=opt["name"], learning_rate=opt["lr"], weight_decay=opt["weight_decay"])
        values["exclude_norm_bias_from_weight_decay"] = opt.get("exclude_norm_bias", False)
    elif checkpoint.get("optimizer"):
        group = checkpoint["optimizer"]["param_groups"][0]
        values.update(optimizer="adamw", learning_rate=group["lr"], weight_decay=group["weight_decay"])
        values["exclude_norm_bias_from_weight_decay"] = False
    sched = checkpoint.get("scheduler_config") or saved.get("scheduler_config")
    values["scheduler"] = sched["name"] if sched else ("step" if checkpoint.get("scheduler") is not None else "none")
    if sched and sched["name"] == "warmup_cosine":
        values.update({key: sched[key] for key in ("schedule_epochs", "warmup_epochs", "warmup_start_factor", "min_lr")})
    values["selection_metric"] = checkpoint.get("selection_metric", "macro_ap")
    for key in ("early_stopping_patience", "early_stopping_min_delta"):
        if key in saved:
            values[key] = saved[key]
    for key, value in values.items():
        if key in args._explicit and getattr(args, key) != value:
            raise ValueError(f"Explicit --{key.replace('_', '-')} contradicts checkpoint ({value})")
        setattr(args, key, value)
    if args.model != "paper" and (args.backbone_dropout != 0 or args.dci_mode != "full" or args.fusion_value_norm != "none" or args.morphology_residual_scale != 1.0):
        raise ValueError("nondefault paper controls require a paper checkpoint")
    if "prior_path" in args._explicit:
        raise ValueError("Resume uses its embedded prior; --prior-path is contradictory")


def update_early_stopping(state, score, patience, min_delta):
    """Advance only after completed validation; best.pt uses its own strict maximum."""
    if patience == 0:
        return dict(state)
    result = dict(state)
    reference = result.get("reference")
    if reference is None or score > reference + min_delta:
        result.update(reference=float(score), wait=0)
    else:
        result["wait"] = result.get("wait", 0) + 1
    result["stopped"] = result["wait"] >= patience
    return result


def optimizer_parameters(model, optimizer_name, weight_decay, exclude_norm_bias=False):
    """Keep historical single-group optimizers intact unless explicitly requested."""
    if not exclude_norm_bias:
        return model.parameters()
    if optimizer_name != "adamw":
        raise ValueError("--exclude-norm-bias-from-weight-decay requires --optimizer adamw")
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if name.endswith("bias") or parameter.ndim <= 1 or ".grn." in name:
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.}]


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.epochs <= 0 or args.batch_size <= 0:
        raise SystemExit("--epochs and --batch-size must be positive")
    if args.max_train_batches is not None and args.max_train_batches <= 0:
        raise SystemExit("--max-train-batches must be positive")
    if args.max_valid_batches is not None and args.max_valid_batches <= 0:
        raise SystemExit("--max-valid-batches must be positive")
    if args.log_every_steps <= 0 or args.checkpoint_every_steps <= 0:
        raise SystemExit("--log-every-steps and --checkpoint-every-steps must be positive")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False) if args.checkpoint else None
    if checkpoint is not None:
        restore_resume_options(args, checkpoint)
    if args.exclude_norm_bias_from_weight_decay and args.optimizer != "adamw":
        raise ValueError("--exclude-norm-bias-from-weight-decay requires --optimizer adamw")
    if args.base_dim <= 0 or (args.model == "legacy" and (args.base_dim < 2 or args.base_dim % 2)):
        raise ValueError("Invalid --base-dim for the selected model")
    scheduler_config = resolve_scheduler_config(args, checkpoint)
    seed_everything(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_loader, valid_loader, _ = create_dataloaders(
        args.data_root, batch_size=args.batch_size, samples=args.samples,
        num_workers=args.num_workers, seed=args.seed,
        max_train_records=args.max_train_records, max_valid_records=args.max_valid_records,
        max_test_records=args.max_test_records,
    )
    model_config = architecture_config(args)
    if checkpoint is not None:
        model = build_model_from_checkpoint(checkpoint, labels=DEFAULT_LABELS).to(device)
        loss_config = checkpoint.get("loss_config", {"name": "bce"})
    else:
        if args.model == "paper" and args.prior_path is None:
            raise ValueError("New paper training requires --prior-path with a validated real clinical prior")
        prior = load_clinical_prior(args.prior_path, DEFAULT_LABELS) if args.model == "paper" else None
        model = build_model(args.model, labels=DEFAULT_LABELS, model_config=model_config, prior_payload=prior).to(device)
        loss_config = {"name": args.loss}
        if args.loss == "paper":
            loss_config.update(class_frequencies=training_class_frequencies(args.data_root),
                tau=args.tau, gamma_pos=args.gamma_pos, gamma_neg=args.gamma_neg,
                label_smoothing=args.label_smoothing)
        else:
            frequencies = training_class_frequencies(args.data_root) if args.bce_positive_weight_power else None
            loss_config = make_bce_loss_config(frequencies, args.bce_positive_weight_power)
    model_config = dict(model.model_config)
    validate_loss_config(loss_config, len(DEFAULT_LABELS))
    print("Resolved loss_config: " + json.dumps(loss_config, allow_nan=False), flush=True)
    criterion = build_loss(loss_config).to(device)
    optimizer_config = dict(name=args.optimizer, lr=args.learning_rate, weight_decay=args.weight_decay,
                            exclude_norm_bias=args.exclude_norm_bias_from_weight_decay)
    optimizer_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[args.optimizer]
    optimizer = optimizer_cls(optimizer_parameters(model, args.optimizer, args.weight_decay,
                              args.exclude_norm_bias_from_weight_decay),
                              lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = build_scheduler(optimizer, scheduler_config)
    start_epoch = 1
    best_metric = float("-inf")
    resume_progress = None
    early_stopping_state = {"reference": None, "wait": 0, "stopped": False}
    if args.checkpoint:
        if checkpoint.get("labels") != list(DEFAULT_LABELS):
            raise ValueError("Checkpoint label order does not match the configured PTB-XL labels")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None and checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
        saved_progress = checkpoint.get("training_progress", {})
        early_stopping_state.update(saved_progress.get("early_stopping_state", {}))
        epoch_complete = bool(saved_progress.get("epoch_complete", True))
        if epoch_complete:
            start_epoch = int(checkpoint["epoch"]) + 1
        else:
            start_epoch = int(checkpoint["epoch"])
            resume_progress = dict(saved_progress)
        loader_state = saved_progress.get("train_loader_generator_state")
        if loader_state is not None:
            train_loader.generator.set_state(loader_state.cpu())
        if checkpoint.get("rng_state") is not None:
            _restore_rng_state(checkpoint["rng_state"])
        best_metric = float(checkpoint.get("best_metric", best_metric))

    config = {
        "model_name": args.model, "model_config": model_config, "loss_config": loss_config,
        "backbone_dropout": model_config.get("backbone_dropout", 0.0),
        "dci_mode": model_config.get("dci_mode", "full"),
        "optimizer_config": optimizer_config, "scheduler_config": scheduler_config,
        "selection_metric": args.selection_metric,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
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
    config["progress"] = {
        "log_every_steps": args.log_every_steps,
        "checkpoint_every_steps": args.checkpoint_every_steps,
    }
    log_path = args.output_dir / "train_log.jsonl"
    current_progress = None
    stop_state = {"requested": False}
    previous_sigint_handler = signal.getsignal(signal.SIGINT)

    def request_stop(_signum, _frame):
        stop_state["requested"] = True
        print("\nCtrl+C received; saving after the current batch...", flush=True)

    signal.signal(signal.SIGINT, request_stop)
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            if args.early_stopping_patience and early_stopping_state["stopped"]:
                print("Early stopping was already reached in the resumed checkpoint.", flush=True)
                break
            started = time.perf_counter()
            epoch_learning_rate = optimizer.param_groups[0]["lr"]
            if resume_progress is not None and epoch == start_epoch:
                current_progress = dict(resume_progress)
                current_progress["epoch"] = epoch
                current_progress["epoch_complete"] = False
                saved_generator_state = current_progress.get("train_loader_generator_state")
                if saved_generator_state is not None:
                    train_loader.generator.set_state(saved_generator_state.cpu())
                resume_progress = None
            else:
                current_progress = {
                    "epoch": epoch,
                    "epoch_complete": False,
                    "next_batch": 0,
                    "loss_sum": 0.0,
                    "loss_count": 0,
                    "elapsed_seconds": 0.0,
                    "train_loader_generator_state": train_loader.generator.get_state().clone(),
                }
            current_progress["early_stopping_state"] = dict(early_stopping_state)

            def save_last(progress):
                _save_checkpoint(
                    args.output_dir / "last.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best_metric,
                    config,
                    progress,
                )

            train_loss = _run_train_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
                args.max_train_batches,
                epoch=epoch,
                total_epochs=args.epochs,
                progress_state=current_progress,
                log_every_steps=args.log_every_steps,
                checkpoint_every_steps=args.checkpoint_every_steps,
                log_path=log_path,
                checkpoint_callback=save_last,
                stop_requested=lambda: stop_state["requested"],
            )
            validation_fusion_gate = {}
            validation_fusion_values = {}
            valid_loss, targets, probabilities = _run_validation(
                model,
                valid_loader,
                criterion,
                device,
                args.max_valid_batches,
                fusion_stats=validation_fusion_gate,
                fusion_value_stats=validation_fusion_values,
                stop_requested=lambda: stop_state["requested"],
            )
            metrics = compute_multilabel_metrics(targets, probabilities)
            val_ap = metrics["macro_average_precision"]
            selected = metrics["macro_roc_auc"] if args.selection_metric == "macro_auc" else val_ap
            score = float(selected) if selected is not None else -valid_loss
            is_best = score > best_metric
            if is_best:
                best_metric = score
            early_stopping_state = update_early_stopping(
                early_stopping_state, score, args.early_stopping_patience,
                args.early_stopping_min_delta)
            current_progress["early_stopping_state"] = dict(early_stopping_state)

            # Mark completion before the scheduler step so a stop during final
            # checkpoint I/O resumes at the next epoch instead of stepping twice.
            current_progress.update(
                {
                    "epoch_complete": True,
                    "next_batch": 0,
                    "train_loader_generator_state": train_loader.generator.get_state().clone(),
                    "pending_best": is_best,
                }
            )
            if scheduler is not None:
                scheduler.step()
            if is_best:
                _save_checkpoint(
                    args.output_dir / "best.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best_metric,
                    config,
                    current_progress,
                )
                current_progress["pending_best"] = False
            save_last(current_progress)

            result = {
                "event": "epoch",
                "epoch": epoch,
                "train_loss": train_loss,
                "valid_loss": valid_loss,
                "validation_metrics": metrics,
                "validation_fusion_gate": validation_fusion_gate,
                "validation_fusion_values": validation_fusion_values,
                "loss_config": loss_config,
                "probability_logits": "calibrated" if args.loss == "paper" else "raw",
                "seconds": time.perf_counter() - started,
                "learning_rate": epoch_learning_rate,
                "next_learning_rate": optimizer.param_groups[0]["lr"],
                "device": str(device),
                "early_stopping": {
                    "patience": args.early_stopping_patience,
                    "min_delta": args.early_stopping_min_delta,
                    **early_stopping_state,
                },
            }
            _append_jsonl(log_path, result)
            gate_message = (" fusion_gate=[" + ",".join(f"{w:.4f}" for w in validation_fusion_gate["mean"]) + "]"
                            if validation_fusion_gate else "")
            print(
                f"epoch {epoch}/{args.epochs}: train_loss={train_loss:.5f} "
                f"valid_loss={valid_loss:.5f} macro_AP={val_ap} "
                f"macro_AUC={metrics['macro_roc_auc']} "
                f"macro_F1={metrics['macro_f1']} lr={epoch_learning_rate:.8g} "
                f"next_lr={optimizer.param_groups[0]['lr']:.8g} device={device}{gate_message}",
                flush=True,
            )
            if stop_state["requested"]:
                raise TrainingInterrupted("Stop requested after completing the epoch")
            if early_stopping_state["stopped"]:
                print(f"Early stopping at epoch {epoch}: no score improvement greater than "
                      f"{args.early_stopping_min_delta} for {args.early_stopping_patience} "
                      "completed validation epochs; use best.pt for selected weights.", flush=True)
                break
    except TrainingNumericalError as error:
        failure_path = _save_numerical_failure(
            args.output_dir, error, model, optimizer, scheduler, best_metric, config, current_progress)
        print(f"Training aborted before optimizer step; evidence: {failure_path} "
              f"and {args.output_dir / 'failure.json'}", flush=True)
        raise
    except (TrainingInterrupted, KeyboardInterrupt):
        if current_progress is not None:
            if current_progress.get("pending_best"):
                _save_checkpoint(
                    args.output_dir / "best.pt",
                    model,
                    optimizer,
                    scheduler,
                    int(current_progress["epoch"]),
                    best_metric,
                    config,
                    current_progress,
                )
                current_progress["pending_best"] = False
            _save_checkpoint(
                args.output_dir / "last.pt",
                model,
                optimizer,
                scheduler,
                int(current_progress["epoch"]),
                best_metric,
                config,
                current_progress,
            )
            print(
                f"Training interrupted; saved {args.output_dir / 'last.pt'} "
                f"(epoch {current_progress['epoch']}, "
                f"next batch {current_progress.get('next_batch', 0)}). Resume with --checkpoint.",
                flush=True,
            )
        else:
            print("Training interrupted before a checkpointable state was ready.", flush=True)
        return 130
    finally:
        signal.signal(signal.SIGINT, previous_sigint_handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
