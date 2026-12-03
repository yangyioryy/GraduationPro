import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from options import build_parser
from train_interface import (
    TrainingInterrupted,
    _restore_rng_state,
    _run_train_epoch,
    _save_checkpoint,
)


def _training_setup():
    torch.manual_seed(123)
    inputs = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 10
    targets = torch.tensor(
        [[0, 1], [1, 0], [1, 1], [0, 0], [1, 0], [0, 1], [1, 1], [0, 0]],
        dtype=torch.float32,
    )
    dataset = TensorDataset(inputs, targets, torch.arange(len(inputs)))
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        generator=torch.Generator().manual_seed(456),
    )
    model = nn.Sequential(nn.Dropout(p=0.25), nn.Linear(3, 2))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    return model, loader, optimizer, scheduler, nn.BCEWithLogitsLoss()


def _initial_progress(loader):
    return {
        "epoch": 1,
        "epoch_complete": False,
        "next_batch": 0,
        "loss_sum": 0.0,
        "loss_count": 0,
        "elapsed_seconds": 0.0,
        "train_loader_generator_state": loader.generator.get_state().clone(),
    }


def test_mid_epoch_checkpoint_resumes_at_the_next_batch(tmp_path):
    log_path = tmp_path / "train_log.jsonl"
    expected_log_path = tmp_path / "expected_train_log.jsonl"

    expected_model, expected_loader, expected_optimizer, _, expected_loss = _training_setup()
    expected_progress = _initial_progress(expected_loader)
    expected_train_loss = _run_train_epoch(
        expected_model,
        expected_loader,
        expected_optimizer,
        expected_loss,
        torch.device("cpu"),
        epoch=1,
        progress_state=expected_progress,
        log_every_steps=1,
        checkpoint_every_steps=10,
        log_path=expected_log_path,
    )

    model, loader, optimizer, scheduler, criterion = _training_setup()
    progress = _initial_progress(loader)
    checkpoint_path = tmp_path / "last.pt"

    def save_then_stop(state):
        _save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            scheduler,
            epoch=1,
            best_metric=0.0,
            config={},
            progress_state=state,
        )
        if state["next_batch"] == 1:
            raise TrainingInterrupted("test stop")

    with pytest.raises(TrainingInterrupted):
        _run_train_epoch(
            model,
            loader,
            optimizer,
            criterion,
            torch.device("cpu"),
            epoch=1,
            progress_state=progress,
            log_every_steps=1,
            checkpoint_every_steps=1,
            log_path=log_path,
            checkpoint_callback=save_then_stop,
        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    resumed_progress = checkpoint["training_progress"]
    assert resumed_progress["next_batch"] == 1
    assert resumed_progress["epoch_complete"] is False

    resumed_model, resumed_loader, resumed_optimizer, _, resumed_loss = _training_setup()
    resumed_model.load_state_dict(checkpoint["model"])
    resumed_optimizer.load_state_dict(checkpoint["optimizer"])
    resumed_loader.generator.set_state(
        resumed_progress["train_loader_generator_state"]
    )
    _restore_rng_state(checkpoint["rng_state"])
    resumed_train_loss = _run_train_epoch(
        resumed_model,
        resumed_loader,
        resumed_optimizer,
        resumed_loss,
        torch.device("cpu"),
        epoch=1,
        progress_state=resumed_progress,
        log_every_steps=1,
        checkpoint_every_steps=10,
        log_path=log_path,
    )

    assert resumed_train_loss == pytest.approx(expected_train_loss)
    for expected, actual in zip(expected_model.parameters(), resumed_model.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    batch_numbers = [record["batch"] for record in records if record["event"] == "batch"]
    assert batch_numbers == [1, 2, 3, 4]
    assert all("eta_seconds" in record for record in records if record["event"] == "batch")


def test_stop_request_checkpoints_after_the_current_batch():
    model, loader, optimizer, _, criterion = _training_setup()
    progress = _initial_progress(loader)
    saved_batches = []

    with pytest.raises(TrainingInterrupted):
        _run_train_epoch(
            model,
            loader,
            optimizer,
            criterion,
            torch.device("cpu"),
            epoch=1,
            progress_state=progress,
            checkpoint_callback=lambda state: saved_batches.append(state["next_batch"]),
            stop_requested=lambda: True,
        )

    assert saved_batches == [1]
    assert progress["next_batch"] == 1


def test_training_progress_intervals_have_long_run_defaults():
    args = build_parser().parse_args([])
    assert args.log_every_steps == 20
    assert args.checkpoint_every_steps == 100
