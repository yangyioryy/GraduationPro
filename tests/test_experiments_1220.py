"""Controlled experiment architecture and historical resume regressions."""
import copy

import pytest
import torch
from torch.nn import functional as F

from dataloader import DEFAULT_LABELS
from models.factory import build_model, build_model_from_checkpoint, checkpoint_architecture
from models.mssnet_paper import MSSNetPaper, MorphologyBlock, DualCrossScaleInteraction
from options import build_parser
from train_interface import architecture_config, restore_resume_options


def paper(**kwargs):
    return MSSNetPaper(5, prior_embeddings=torch.randn(5, 6), base_dim=4,
                       fusion_dim=8, num_heads=2, **kwargs)


@pytest.mark.parametrize("length", [65, 5000])
def test_resnet_shapes_backward_roundtrip(length):
    model = build_model("resnet1d18", labels=DEFAULT_LABELS, model_config={"base_dim": 4})
    x = torch.randn(2, 12, length)
    logits = model(x)
    F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits)).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    checkpoint = dict(model_name="resnet1d18", model_config=model.model_config,
                      model=model.state_dict(), labels=list(DEFAULT_LABELS))
    restored = build_model_from_checkpoint(checkpoint, labels=DEFAULT_LABELS).eval()
    assert torch.equal(model(x), restored(x.unsqueeze(1)))
    for bad in [torch.randn(2, 11, length), torch.randn(2, 2, 12, length)]:
        with pytest.raises(ValueError):
            model(bad)
    del checkpoint["model_config"]
    with pytest.raises(ValueError):
        checkpoint_architecture(checkpoint)


@pytest.mark.parametrize("value", [-.1, 1., float("nan"), float("inf")])
def test_bad_backbone_dropout(value):
    with pytest.raises(ValueError):
        paper(backbone_dropout=value)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--model", "paper", "--backbone-dropout", str(value)])


def test_dropout_only_backbone_and_eval_parity():
    torch.manual_seed(12)
    reference = paper()
    torch.manual_seed(12)
    dropped = paper(backbone_dropout=.2)
    assert list(reference.state_dict()) == list(dropped.state_dict())
    for module in dropped.modules():
        if isinstance(module, MorphologyBlock):
            assert module.dropout.p == 0 and module.backbone_dropout.p == .2
    assert dropped.dci.attention.dropout == dropped.pgfa.attention.dropout == 0
    x = torch.randn(2, 12, 65)
    reference.eval(); dropped.eval()
    assert torch.equal(reference(x), dropped(x))
    dropped.train()
    a, b = dropped(x), dropped(x)
    assert not torch.equal(a, b)
    a.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in dropped.parameters() if p.grad is not None)


@pytest.mark.parametrize("normalize_output", [False, True])
@pytest.mark.parametrize("input_norm", ["none", "layernorm"])
def test_bypass_exact_norm_and_inactive_modules(normalize_output, input_norm):
    module = DualCrossScaleInteraction(8, 2, normalize_output=normalize_output,
                                       dci_input_norm=input_norm, dci_mode="bypass")
    full = DualCrossScaleInteraction(8, 2, normalize_output=normalize_output,
                                     dci_input_norm=input_norm)
    assert list(module.state_dict()) == list(full.state_dict())
    def fail(*args):
        raise AssertionError("inactive branch executed")
    for inactive in (module.saliency, module.attention, module.gate):
        inactive.register_forward_hook(fail)
    rhythm = torch.randn(2, 8, 12, 9, requires_grad=True)
    morphology = torch.randn_like(rhythm, requires_grad=True)
    result, diagnostics = module(rhythm, morphology, True)
    expected = rhythm
    if input_norm == "layernorm":
        expected = F.layer_norm(expected.permute(0, 2, 3, 1), (8,)).permute(0, 3, 1, 2)
    if normalize_output:
        expected = module.output_norm(expected.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    assert torch.equal(result, expected)
    assert diagnostics == dict(dci_mode="bypass", attention_output=None, alpha=None, saliency=None)
    result.square().sum().backward()
    assert rhythm.grad is not None and torch.isfinite(rhythm.grad).all()
    assert morphology.grad is None
    assert all(p.grad is None for child in (module.saliency, module.attention, module.gate)
               for p in child.parameters())


def test_bypass_active_model_gradients():
    model = paper(dci_mode="bypass")
    model(torch.randn(2, 12, 65)).square().sum().backward()
    for child in (model.stem, model.fusion, model.pgfa):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in child.parameters())


def paper_checkpoint():
    args = build_parser().parse_args(["--model", "paper", "--base-dim", "4",
                                     "--fusion-dim", "8", "--attention-heads", "2"])
    config = architecture_config(args)
    config["dropout"] = .15
    model = paper(dropout=.15)
    return dict(model_name="paper", model_config=config, model=model.state_dict(),
                labels=list(DEFAULT_LABELS), loss_config={"name": "bce"})


def test_historical_migration_global_dropout_and_preset_resume():
    checkpoint = paper_checkpoint()
    del checkpoint["model_config"]["backbone_dropout"]
    del checkpoint["model_config"]["dci_mode"]
    args = build_parser().parse_args(["--preset", "paper", "--checkpoint", "unused"])
    restore_resume_options(args, checkpoint)
    assert args.loss == "bce" and args.dropout == .15
    assert args.backbone_dropout == 0 and args.dci_mode == "full"
    assert architecture_config(args) == checkpoint_architecture(checkpoint)[1]
    for field in ("base_dim", "dropout", "kv_stride"):
        broken = copy.deepcopy(checkpoint)
        del broken["model_config"][field]
        with pytest.raises(ValueError):
            checkpoint_architecture(broken)


@pytest.mark.parametrize("flag,value", [("--backbone-dropout", ".2"), ("--dci-mode", "bypass"),
                                         ("--model", "resnet1d18")])
def test_resume_conflicts(flag, value):
    args = build_parser().parse_args(["--checkpoint", "unused", flag, value])
    with pytest.raises(ValueError):
        restore_resume_options(args, paper_checkpoint())


def test_baseline_resume_without_preset():
    model = build_model("resnet1d18", labels=DEFAULT_LABELS, model_config={"base_dim": 4})
    checkpoint = dict(model_name="resnet1d18", model_config=model.model_config,
                      model=model.state_dict(), loss_config={"name": "bce"})
    args = build_parser().parse_args(["--checkpoint", "unused"])
    restore_resume_options(args, checkpoint)
    assert args.model == "resnet1d18" and architecture_config(args) == {"base_dim": 4}


@pytest.mark.parametrize("flag,value", [("--backbone-dropout", ".2"), ("--dci-mode", "bypass")])
def test_nonpaper_options_rejected(flag, value):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--model", "resnet1d18", flag, value])
