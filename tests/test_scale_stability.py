"""Independent arithmetic and checkpoint/telemetry compatibility checks."""
import copy
import types

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from models.mssnet_paper import MorphologyBlock, GatedScaleFusion, MSSNetPaper
from models.factory import build_model, build_model_from_checkpoint, checkpoint_architecture, _paper_config
from options import build_parser
from train_interface import _run_validation, restore_resume_options, TrainingInterrupted


def historical_morph(self, x):
    h = self.norm(self.depthwise(x).permute(0, 2, 3, 1))
    h = self.project(self.grn(F.gelu(self.expand(h))))
    return x + self.backbone_dropout(self.dropout(h.permute(0, 3, 1, 2)))


def historical_fusion(self, features, return_weights=False):
    aligned = []
    target = features[1].shape[-1]
    for p, x in zip(self.projections, features):
        h = p(x)
        if h.shape[-1] != target:
            b, c, leads, t = h.shape
            h = F.interpolate(h.reshape(b, c * leads, t), size=target,
                              mode='linear', align_corners=False).reshape(b, c, leads, target)
        if self.fusion_stride > 1:
            h = F.avg_pool2d(h, (1, self.fusion_stride), ceil_mode=True)
        aligned.append(h)
    descriptor = torch.cat(aligned, 1).mean((2, 3))
    if self.fusion_gate_norm == 'layernorm':
        descriptor = torch.cat([F.layer_norm(h, h.shape[-1:]) for h in descriptor.chunk(3, -1)], -1)
    weights = self.gate(descriptor).softmax(1)
    out = sum(h * weights[:, i, None, None, None] for i, h in enumerate(aligned))
    return (out, weights) if return_weights else out


@pytest.mark.parametrize('dropout', [0., .2])
@pytest.mark.parametrize('revision', [1, 2])
def test_default_historical_construction_rng_outputs_gradients(monkeypatch, dropout, revision):
    prior = torch.arange(45).reshape(5, 9).float()
    kwargs = dict(nOUT=5, prior_embeddings=prior, base_dim=4, fusion_dim=8,
                  num_heads=2, revision=revision, dropout=dropout, backbone_dropout=dropout)
    torch.manual_seed(40)
    actual = MSSNetPaper(**kwargs)
    constructed_rng = torch.get_rng_state().clone()
    # Replace constructors' forward methods, retaining identical historical initialization.
    with monkeypatch.context() as m:
        m.setattr(MorphologyBlock, 'forward', historical_morph)
        m.setattr(GatedScaleFusion, 'forward', historical_fusion)
        torch.manual_seed(40)
        old = MSSNetPaper(**kwargs)
        assert torch.equal(constructed_rng, torch.get_rng_state())
        for key, value in actual.state_dict().items():
            assert torch.equal(value, old.state_dict()[key])
        x = torch.randn(2, 12, 37)
        for training in (True, False):
            actual.train(training); old.train(training)
            torch.manual_seed(80)
            expected = old(x)
            expected.sum().backward()
            expected_rng = torch.get_rng_state().clone()
            # Bind current methods explicitly while class patches are active.
            with m.context() as current:
                current.setattr(MorphologyBlock, 'forward', CURRENT_MORPH)
                current.setattr(GatedScaleFusion, 'forward', CURRENT_FUSION)
                torch.manual_seed(80)
                observed = actual(x)
                observed.sum().backward()
            assert torch.equal(expected, observed)
            assert torch.equal(expected_rng, torch.get_rng_state())
            for a, b in zip(actual.parameters(), old.parameters()):
                assert torch.equal(a.grad, b.grad)
            actual.zero_grad(); old.zero_grad()


CURRENT_MORPH = MorphologyBlock.forward
CURRENT_FUSION = GatedScaleFusion.forward


def test_nondefault_actual_values_and_residual():
    fusion = GatedScaleFusion((3, 5, 7), 6, 2, fusion_value_norm='layernorm')
    features = [torch.randn(2, c, 12, t, requires_grad=True) for c, t in ((3, 17), (5, 7), (7, 11))]
    received = {}
    fusion.diagnostic_sink = received.update
    values, pre = [], []
    for p, x in zip(fusion.projections, features):
        h = p(x)
        b, c, leads, t = h.shape
        if t != 7:
            h = F.interpolate(h.reshape(b, c * leads, t), size=7, mode='linear', align_corners=False).reshape(b, c, leads, 7)
        h = F.avg_pool2d(h, (1, 2), ceil_mode=True)
        pre.append(h)
        values.append(F.layer_norm(h.permute(0, 2, 3, 1), (6,)).permute(0, 3, 1, 2))
    out, w = fusion(features, return_weights=True)
    descriptor = torch.cat(values, 1).mean((2, 3))
    descriptor = torch.cat([F.layer_norm(h, h.shape[-1:]) for h in descriptor.chunk(3, -1)], -1)
    expected_w = fusion.gate(descriptor).softmax(1)
    torch.testing.assert_close(w, expected_w, rtol=0, atol=0)
    torch.testing.assert_close(out, sum(h * w[:, i, None, None, None] for i, h in enumerate(values)), rtol=0, atol=0)
    for key, tensors in [('feature_rms', features), ('projected_pre_norm_rms', pre), ('projected_post_norm_rms', values)]:
        torch.testing.assert_close(received[key], torch.stack([h.detach().float().square().mean().sqrt() for h in tensors]))
    out.square().mean().backward()
    assert all(torch.isfinite(x.grad).all() for x in features)
    block = MorphologyBlock(4)
    scaled = copy.deepcopy(block); scaled.morphology_residual_scale = .1
    x = torch.randn(2, 4, 12, 13)
    torch.testing.assert_close(scaled(x), x + (block(x) - x) * .1)
    assert block.state_dict().keys() == scaled.state_dict().keys()


@pytest.mark.parametrize('bad', [True, None, '0.1', 0, -1, 1.1, float('nan'), float('inf')])
def test_invalid_programmatic_scale(bad):
    with pytest.raises(ValueError, match='morphology_residual_scale'):
        MorphologyBlock(4, morphology_residual_scale=bad)
    with pytest.raises(ValueError, match='morphology_residual_scale'):
        _paper_config({'morphology_residual_scale': bad})


@pytest.mark.parametrize('revision', [1, 2])
@pytest.mark.parametrize('missing', [(), ('fusion_value_norm',), ('morphology_residual_scale',), ('fusion_value_norm', 'morphology_residual_scale')])
def test_strict_checkpoint_migration_resume(monkeypatch, revision, missing):
    monkeypatch.setattr('models.factory.validate_clinical_prior', lambda p, labels: p)
    config = dict(base_dim=4, fusion_dim=8, num_heads=2, revision=revision,
                  fusion_value_norm='none' if 'fusion_value_norm' in missing else 'layernorm',
                  morphology_residual_scale=1. if 'morphology_residual_scale' in missing else .1)
    model = build_model('paper', labels=list(range(5)), model_config=config,
                        prior_payload=dict(embeddings=torch.randn(5, 9), metadata={})).eval()
    saved_config = dict(model.model_config)
    for key in missing:
        del saved_config[key]
    checkpoint = dict(model_name='paper', model_config=saved_config, model=model.state_dict(), labels=list(range(5)), prior_metadata={})
    restored = build_model_from_checkpoint(checkpoint, labels=list(range(5))).eval()
    x = torch.randn(2, 12, 29)
    with torch.no_grad():
        assert torch.equal(model(x), restored(x))
    args = build_parser().parse_args(['--checkpoint', 'unused.pt'])
    restore_resume_options(args, checkpoint)
    for key in ('fusion_value_norm', 'morphology_residual_scale'):
        assert getattr(args, key) == model.model_config[key]
    conflict = build_parser().parse_args(['--checkpoint', 'unused.pt', '--morphology-residual-scale', '.5'])
    with pytest.raises(ValueError, match='contradicts'):
        restore_resume_options(conflict, checkpoint)
    same = build_parser().parse_args(['--checkpoint', 'unused.pt', '--fusion-value-norm', args.fusion_value_norm])
    restore_resume_options(same, checkpoint)


@pytest.mark.parametrize('tokens', [['--model', 'resnet1d18', '--fusion-value-norm', 'layernorm'], ['--morphology-residual-scale', '.1'], ['--model', 'paper', '--morphology-residual-scale', 'nan'], ['--model', 'paper', '--morphology-residual-scale', '0']])
def test_cli_invalid(tokens):
    with pytest.raises(SystemExit):
        build_parser().parse_args(tokens)


class TelemetryModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion = GatedScaleFusion((3, 3, 3), 6, 2, fusion_value_norm='layernorm')
        self.calls = 0
    def forward(self, x):
        self.calls += 1
        return self.fusion((x, x * 2, x * 3)).mean((2, 3))


def test_validation_telemetry_unchanged_rng_and_cleanup():
    model = TelemetryModel()
    x = torch.randn(3, 3, 12, 7)
    loader = [(x[:2], torch.zeros(2, 6), []), (x[2:], torch.zeros(1, 6), [])]
    criterion = nn.BCEWithLogitsLoss()
    rng = torch.get_rng_state().clone()
    expected = _run_validation(model, loader, criterion, 'cpu')
    stats, values = {}, {}
    scores = []
    hook = model.fusion.gate.register_forward_hook(lambda m, a, o: scores.append(o.detach()))
    actual = _run_validation(model, loader, criterion, 'cpu', fusion_stats=stats, fusion_value_stats=values)
    hook.remove()
    assert model.calls == 4
    assert torch.equal(rng, torch.get_rng_state())
    assert np.array_equal(expected[2], actual[2])
    weights = torch.cat(scores).softmax(-1)
    assert stats['entropy_mean'] == pytest.approx(float(-(weights * weights.log()).sum(-1).mean()))
    assert stats['record_count'] == 3
    assert values['record_count'] == 2 and values['batch_count'] == 1
    assert model.fusion.diagnostic_sink is None
    assert not model.fusion.gate._forward_hooks
    assert all(p.grad is None for p in model.parameters())
    for error in (RuntimeError, KeyboardInterrupt):
        def fail(*args):
            raise error('injected')
        with pytest.raises(error):
            _run_validation(model, loader, fail, 'cpu', fusion_stats=stats, fusion_value_stats=values)
        assert stats == {} and values == {}
        assert model.fusion.diagnostic_sink is None
        assert not model.fusion.gate._forward_hooks
    existing = lambda values: None
    model.fusion.diagnostic_sink = existing
    with pytest.raises(ValueError, match='already installed'):
        _run_validation(model, loader, criterion, 'cpu', fusion_stats=stats, fusion_value_stats=values)
    assert model.fusion.diagnostic_sink is existing
    assert not model.fusion.gate._forward_hooks


def test_portable_metadata_paths(tmp_path):
    import pandas as pd
    from dataloader.dataloader import load_ptbxl_metadata
    (tmp_path / 'records500').mkdir()
    pd.DataFrame([dict(ecg_id=i, patient_id=i, filename_hr=name, strat_fold=1, scp_codes="{'NORM': 100}")
                  for i, name in enumerate(['records500/00000/1_hr', r'records500\00000\1_hr'], 1)]).to_csv(tmp_path / 'ptbxl_database.csv', index=False)
    pd.DataFrame([dict(code='NORM', diagnostic=1, diagnostic_class='NORM')]).set_index('code').to_csv(tmp_path / 'scp_statements.csv')
    paths = load_ptbxl_metadata(tmp_path)['record_path'].tolist()
    assert paths == [str((tmp_path / 'records500' / '00000' / '1_hr').resolve())] * 2


@pytest.mark.parametrize('flag,value', [('--fusion-value-norm', 'layernorm'), ('--morphology-residual-scale', '.1')])
def test_nonpaper_resume_rejects(flag, value):
    checkpoint = dict(model_name='resnet1d18', model_config={'base_dim': 4}, model={})
    args = build_parser().parse_args(['--checkpoint', 'unused.pt', flag, value])
    with pytest.raises(ValueError, match='paper checkpoint'):
        restore_resume_options(args, checkpoint)


@pytest.mark.parametrize('flag,value', [('--fusion-value-norm', 'none'), ('--morphology-residual-scale', '1')])
def test_inference_conflicts_before_data_loading(monkeypatch, flag, value):
    import inference
    from dataloader import DEFAULT_LABELS
    model = MSSNetPaper(5, prior_embeddings=torch.randn(5, 9), base_dim=4, fusion_dim=8, num_heads=2)
    config = _paper_config(dict(base_dim=4, fusion_dim=8, num_heads=2,
                                fusion_value_norm='layernorm', morphology_residual_scale=.1))
    checkpoint = dict(model_name='paper', model_config=config, model=model.state_dict(), labels=list(DEFAULT_LABELS))
    monkeypatch.setattr(inference.torch, 'load', lambda *a, **kw: checkpoint)
    monkeypatch.setattr(inference, 'create_dataloaders', lambda *a, **kw: pytest.fail('loaded data before rejecting conflict'))
    with pytest.raises(ValueError, match='contradicts'):
        inference.main(['--checkpoint', 'unused.pt', '--device', 'cpu', flag, value])


def test_validation_interrupt_removes_value_sink_and_hook():
    model = TelemetryModel()
    loader = [(torch.randn(1, 3, 12, 7), torch.zeros(1, 6), [])] * 2
    stops = iter([False, True])
    stats, values = {}, {}
    with pytest.raises(TrainingInterrupted):
        _run_validation(model, loader, nn.BCEWithLogitsLoss(), 'cpu',
                        stop_requested=lambda: next(stops), fusion_stats=stats, fusion_value_stats=values)
    assert stats == {} and values == {}
    assert model.fusion.diagnostic_sink is None and not model.fusion.gate._forward_hooks


@pytest.mark.parametrize('bad', [True, None, 1, 'bad'])
def test_invalid_value_norm(bad):
    with pytest.raises(ValueError, match='fusion_value_norm'):
        GatedScaleFusion((3, 3, 3), fusion_value_norm=bad)
    with pytest.raises(ValueError, match='fusion_value_norm'):
        _paper_config({'fusion_value_norm': bad})
