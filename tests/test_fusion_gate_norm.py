import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from models.factory import (_paper_config, checkpoint_architecture, build_model,
                            build_model_from_checkpoint)
from models.mssnet_paper import GatedScaleFusion, MSSNetPaper
from options import build_parser
from train_interface import architecture_config, restore_resume_options, _run_validation, TrainingInterrupted


def controlled_fusion(mode):
    module = GatedScaleFusion((64, 256, 256), 128, fusion_gate_norm=mode)
    with torch.no_grad():
        for projection in module.projections:
            projection.weight.zero_()
            projection.bias.zero_()
            for i in range(128):
                projection.weight[i, i % projection.in_channels, 0, 0] = 1
        for parameter in module.gate.parameters():
            parameter.zero_()
        module.gate[0].weight[0, 128] = 1
        module.gate[2].weight[0, 0] = 1
    return module


def test_large_f2_descriptor_reopens_deep_gradient():
    features = [torch.randn(2, c, 12, t) * .1 for c, t in ((64, 40), (256, 10), (256, 10))]
    features[1] += 100
    old = controlled_fusion('none')
    normalized = controlled_fusion('layernorm')
    normalized.load_state_dict(old.state_dict(), strict=True)
    gradients = []
    for module in (old, normalized):
        values = [x.clone().requires_grad_() for x in features]
        fused, weights = module(values, return_weights=True)
        fused.mean().backward()
        gradients.append(values[2].grad.abs().mean())
        if module is old:
            assert weights[:, 0].min() > .999
        else:
            assert weights.max() < .99
            assert weights[:, 2].min() > .05
    assert gradients[1] > 1e-6
    assert gradients[0] < 1e-30


def test_none_exact_old_formula_and_layernorm_matches_trial_hook():
    torch.manual_seed(3)
    old = GatedScaleFusion((4, 8, 8), 6, fusion_gate_norm='none')
    features = [torch.randn(2, c, 12, 9) for c in (4, 8, 8)]
    projected = [p(x) for p, x in zip(old.projections, features)]
    weights = old.gate(torch.cat(projected, 1).mean((2, 3))).softmax(1)
    expected = sum(h * weights[:, i, None, None, None] for i, h in enumerate(projected))
    torch.testing.assert_close(old(features), expected, rtol=0, atol=0)
    normalized = copy.deepcopy(old)
    normalized.fusion_gate_norm = 'layernorm'
    def trial_hook(module, args):
        return (torch.cat([F.layer_norm(x, x.shape[-1:]) for x in args[0].chunk(3, -1)], -1),)
    handle = old.gate.register_forward_pre_hook(trial_hook)
    try:
        torch.testing.assert_close(old(features), normalized(features), rtol=0, atol=0)
    finally:
        handle.remove()
    assert set(old.state_dict()) == set(normalized.state_dict())


@pytest.mark.parametrize('revision', [1, 2])
@pytest.mark.parametrize('mode', ['none', 'layernorm'])
def test_architecture_roundtrip_historical_and_resume(mode, revision, monkeypatch):
    args = build_parser().parse_args(['--preset', 'paper', '--paper-revision', str(revision), '--fusion-gate-norm', mode])
    config = architecture_config(args)
    state = {'dci.output_norm.weight': torch.ones(1)} if revision == 2 else {}
    checkpoint = dict(model_name='paper', model_config=config, model=state)
    assert checkpoint_architecture(checkpoint)[1]['fusion_gate_norm'] == mode
    resume = build_parser().parse_args([])
    restore_resume_options(resume, checkpoint)
    assert resume.fusion_gate_norm == mode
    other = 'none' if mode == 'layernorm' else 'layernorm'
    with pytest.raises(ValueError, match='fusion-gate-norm.*contradicts'):
        restore_resume_options(build_parser().parse_args(['--fusion-gate-norm', other]), checkpoint)
    del checkpoint['model_config']['fusion_gate_norm']
    assert checkpoint_architecture(checkpoint)[1]['fusion_gate_norm'] == 'none'
    restore_resume_options(resume, checkpoint)
    assert resume.fusion_gate_norm == 'none'
    # Strict state round-trip in both modes, without changing revision semantics.
    monkeypatch.setattr('models.factory.validate_clinical_prior', lambda payload, labels: payload)
    model = build_model('paper', labels=list(range(5)),
                        model_config=dict(base_dim=8, fusion_dim=16, num_heads=2,
                                          revision=revision, fusion_gate_norm=mode),
                        prior_payload=dict(embeddings=torch.randn(5, 9), metadata={})).eval()
    saved = dict(model_name='paper', model_config=model.model_config,
                 model=model.state_dict(), labels=list(range(5)), prior_metadata={})
    restored = build_model_from_checkpoint(saved, labels=list(range(5))).eval()
    assert restored.fusion.fusion_gate_norm == mode
    x = torch.randn(2, 12, 41)
    with torch.no_grad():
        torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)


def test_fresh_defaults_and_invalid_mode():
    assert build_parser().parse_args(['--preset', 'paper']).fusion_gate_norm == 'layernorm'
    assert _paper_config({})['fusion_gate_norm'] == 'layernorm'
    assert GatedScaleFusion((4, 8, 8)).fusion_gate_norm == 'layernorm'
    with pytest.raises(SystemExit):
        build_parser().parse_args(['--fusion-gate-norm', 'bad'])
    with pytest.raises(ValueError, match='fusion_gate_norm'):
        _paper_config({'fusion_gate_norm': 'bad'})
    with pytest.raises(ValueError, match='fusion_gate_norm'):
        GatedScaleFusion((4, 8, 8), fusion_gate_norm='bad')


class GateModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion = nn.Module()
        self.fusion.gate = nn.Identity()
    def forward(self, x):
        return self.fusion.gate(x)


def test_validation_stats_weight_records_and_remove_hook_on_stop():
    model = GateModel()
    x = torch.tensor([[12., 0., 0.], [0., 0., 0.], [0., 0., 3.]])
    loader = [(x[:2], torch.zeros(2, 3), []), (x[2:], torch.zeros(1, 3), [])]
    stats = {}
    result = _run_validation(model, loader, nn.BCEWithLogitsLoss(), 'cpu', fusion_stats=stats)
    assert len(result) == 3
    assert stats['record_count'] == 3
    weights = x.softmax(-1)
    torch.testing.assert_close(torch.tensor(stats['mean']), weights.mean(0))
    torch.testing.assert_close(torch.tensor(stats['min']), weights.amin(0))
    torch.testing.assert_close(torch.tensor(stats['max']), weights.amax(0))
    assert stats['near_single_branch_fraction'] == pytest.approx(1 / 3)
    assert stats['near_single_branch_threshold'] == .999
    assert not model.fusion.gate._forward_hooks
    stops = iter([False, True])
    with pytest.raises(TrainingInterrupted):
        _run_validation(model, loader, nn.BCEWithLogitsLoss(), 'cpu',
                        stop_requested=lambda: next(stops), fusion_stats=stats)
    assert not model.fusion.gate._forward_hooks
    assert stats == {}
