import copy

import pytest
import torch

from options import build_parser
from train_interface import restore_resume_options, _run_train_epoch, _save_checkpoint, TrainingInterrupted
from utils.schedulers import build_scheduler, scheduler_config


def setup_schedule(tokens=()):
    args = build_parser().parse_args(["--preset", "paper", *tokens])
    config = scheduler_config(args)
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    return args, config, model, optimizer, build_scheduler(optimizer, config)


def advance(optimizer, scheduler):
    optimizer.step()
    scheduler.step()


def test_author_learning_rates_and_fixed_horizon():
    args, config, _, optimizer, scheduler = setup_schedule(["--epochs", "5"])
    assert config["schedule_epochs"] == 100
    assert (args.optimizer, args.learning_rate, args.weight_decay) == ("adam", .001, 0.)
    rates = []
    for _ in range(100):
        rates.append(optimizer.param_groups[0]["lr"])
        advance(optimizer, scheduler)
    assert rates[:4] == pytest.approx([1e-5, .00034, .00067, .001])
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-6)


@pytest.mark.parametrize("completed", [0, 1, 2, 3, 4, 70])
def test_exact_scheduler_restore(completed):
    _, config, _, optimizer, scheduler = setup_schedule()
    for _ in range(completed):
        advance(optimizer, scheduler)
    opt_state, state = copy.deepcopy(optimizer.state_dict()), copy.deepcopy(scheduler.state_dict())
    _, _, _, restored_opt, _ = setup_schedule()
    restored = build_scheduler(restored_opt, config)
    restored_opt.load_state_dict(opt_state)
    restored.load_state_dict(state)
    for _ in range(7):
        assert restored_opt.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
        advance(optimizer, scheduler)
        advance(restored_opt, restored)


@pytest.mark.parametrize("tokens", [
    ["--schedule-epochs", "0"], ["--warmup-epochs", "-1"],
    ["--schedule-epochs", "3", "--epochs", "3"],
    ["--warmup-start-factor", "0"], ["--warmup-start-factor", "1.1"],
    ["--min-lr", "-.1"], ["--min-lr", ".1"], ["--min-lr", "nan"],
    ["--schedule-epochs", "10", "--epochs", "11"]])
def test_invalid_schedule(tokens):
    with pytest.raises(ValueError):
        setup_schedule(tokens)


def test_zero_warmup_and_nonpaper_horizon():
    _, config, _, optimizer, schedule = setup_schedule(["--warmup-epochs", "0"])
    assert isinstance(schedule, torch.optim.lr_scheduler.CosineAnnealingLR)
    assert optimizer.param_groups[0]["lr"] == .001
    args = build_parser().parse_args(["--scheduler", "warmup_cosine", "--epochs", "12"])
    assert scheduler_config(args)["schedule_epochs"] == 12


def test_resume_horizon_and_explicit_conflicts():
    _, config, _, _, scheduler = setup_schedule(["--epochs", "5"])
    checkpoint = dict(model_name="legacy", model_config={"base_dim": 8}, scheduler_config=config,
                      optimizer_config=dict(name="adam", lr=.001, weight_decay=.1), scheduler=scheduler.state_dict())
    resumed = build_parser().parse_args(["--epochs", "100"])
    restore_resume_options(resumed, checkpoint)
    assert scheduler_config(resumed, checkpoint) == config
    with pytest.raises(ValueError, match="requires scheduler state"):
        scheduler_config(resumed, {**checkpoint, "scheduler": None})
    for switch, value in [("--schedule-epochs", "101"), ("--warmup-epochs", "4"),
                          ("--warmup-start-factor", ".02"), ("--min-lr", "0"), ("--scheduler", "none")]:
        with pytest.raises(ValueError, match="contradicts"):
            restore_resume_options(build_parser().parse_args([switch, value]), checkpoint)


@pytest.mark.parametrize("name", ["none", "step"])
def test_old_scheduler_restore(name):
    config = dict(name=name, step_size=50, gamma=.1)
    checkpoint = dict(model_name="legacy", model_config={"base_dim": 8}, scheduler_config=config)
    args = build_parser().parse_args(["--preset", "paper"])
    args._explicit.remove("preset")
    restore_resume_options(args, checkpoint)
    assert args.scheduler == name
    assert scheduler_config(args, checkpoint) == config


def test_mid_epoch_checkpoint_does_not_advance_schedule(tmp_path):
    _, config, model, optimizer, scheduler = setup_schedule()
    dataset = torch.utils.data.TensorDataset(torch.randn(4, 2), torch.randn(4, 1), torch.arange(4))
    loader = torch.utils.data.DataLoader(dataset, batch_size=2)
    path = tmp_path / "interrupted.pt"
    def stop(progress):
        _save_checkpoint(path, model, optimizer, scheduler, 1, 0, {"scheduler_config": config}, progress)
        raise TrainingInterrupted()
    with pytest.raises(TrainingInterrupted):
        _run_train_epoch(model, loader, optimizer, torch.nn.MSELoss(), torch.device("cpu"),
                         checkpoint_every_steps=1, checkpoint_callback=stop)
    saved = torch.load(path, weights_only=False)
    _, _, resumed_model, resumed_opt, resumed = setup_schedule()
    resumed_model.load_state_dict(saved["model"])
    resumed_opt.load_state_dict(saved["optimizer"])
    resumed.load_state_dict(saved["scheduler"])
    assert resumed_opt.param_groups[0]["lr"] == 1e-5
    _run_train_epoch(resumed_model, loader, resumed_opt, torch.nn.MSELoss(), torch.device("cpu"),
                     progress_state=saved["training_progress"])
    assert resumed_opt.param_groups[0]["lr"] == 1e-5
    advance(resumed_opt, resumed)
    assert resumed_opt.param_groups[0]["lr"] == pytest.approx(.00034)
