import copy

import pytest
import torch
from torch.nn import functional as F

from models.factory import build_model, build_model_from_checkpoint, checkpoint_architecture, _paper_config
from models.mssnet_paper import DualCrossScaleInteraction
from options import build_parser
from train_interface import architecture_config, optimizer_parameters, restore_resume_options


def test_none_exact_old_formula_and_normalized_matches_experiment_hook():
    torch.manual_seed(123)
    old = DualCrossScaleInteraction(8, 2, kv_stride=2).eval()
    rhythm, morphology = torch.randn(2, 8, 12, 9), torch.randn(2, 8, 12, 9)
    mask = old.saliency(torch.cat((morphology.mean(1, keepdim=True),
                                  morphology.amax(1, keepdim=True)), 1)).sigmoid()
    context = F.avg_pool2d(morphology * mask, (1, 2), ceil_mode=True)
    q = rhythm.permute(0, 2, 3, 1).reshape(24, 9, 8)
    kv = context.permute(0, 2, 3, 1).reshape(24, 5, 8)
    h = old.attention(q, kv, kv, need_weights=False)[0].reshape(2, 12, 9, 8).permute(0, 3, 1, 2)
    alpha = old.gate(torch.cat((rhythm, h), 1)).sigmoid()
    expected = old.output_norm((rhythm + alpha * h).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    torch.testing.assert_close(old(rhythm, morphology), expected, rtol=0, atol=0)
    normalized = copy.deepcopy(old)
    normalized.dci_input_norm = 'layernorm'
    def hook(module, args, kwargs):
        return tuple(F.layer_norm(t.permute(0, 2, 3, 1), (t.shape[1],)).permute(0, 3, 1, 2)
                     for t in args), kwargs
    handle = old.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        actual, diagnostics = normalized(rhythm, morphology, return_diagnostics=True)
        hooked, expected_diagnostics = old(rhythm, morphology, return_diagnostics=True)
        torch.testing.assert_close(actual, hooked, rtol=0, atol=0)
        assert set(diagnostics) == {'attention_output', 'alpha', 'saliency'}
        for key in diagnostics:
            torch.testing.assert_close(diagnostics[key], expected_diagnostics[key], rtol=0, atol=0)
    finally:
        handle.remove()
    assert set(old.state_dict()) == set(normalized.state_dict())
    # LayerNorm epsilon means scale invariance is approximate.
    scales = torch.rand(2, 1, 12, 9) + 1
    torch.testing.assert_close(normalized(rhythm * scales, morphology * scales), actual,
                               rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize('revision', [1, 2])
def test_config_inference_and_historical_resume(revision, monkeypatch):
    monkeypatch.setattr('models.factory.validate_clinical_prior', lambda payload, labels: payload)
    args = build_parser().parse_args(['--preset', 'paper', '--base-dim', '8',
                                     '--fusion-dim', '16', '--attention-heads', '2',
                                     '--paper-revision', str(revision), '--dci-input-norm', 'layernorm'])
    model = build_model('paper', labels=list(range(5)), model_config=architecture_config(args),
                        prior_payload=dict(embeddings=torch.randn(5, 9), metadata={})).eval()
    saved = dict(model_name='paper', model_config=model.model_config.copy(), model=model.state_dict(),
                 labels=list(range(5)), prior_metadata={})
    restored = build_model_from_checkpoint(saved, labels=list(range(5))).eval()
    x = torch.randn(2, 12, 41)
    with torch.no_grad():
        torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)
    assert not restored.dci._forward_pre_hooks
    resume = build_parser().parse_args([])
    restore_resume_options(resume, saved)
    assert resume.dci_input_norm == 'layernorm'
    with pytest.raises(ValueError, match='dci-input-norm.*contradicts'):
        restore_resume_options(build_parser().parse_args(['--dci-input-norm', 'none']), saved)
    del saved['model_config']['dci_input_norm']
    assert checkpoint_architecture(saved)[1]['dci_input_norm'] == 'none'
    assert build_model_from_checkpoint(saved, labels=list(range(5))).dci.dci_input_norm == 'none'


def test_defaults_and_invalid():
    assert build_parser().parse_args(['--preset', 'paper']).dci_input_norm == 'none'
    assert _paper_config({})['dci_input_norm'] == 'none'
    with pytest.raises(ValueError, match='dci_input_norm'):
        DualCrossScaleInteraction(8, 2, dci_input_norm='bad')
    with pytest.raises(ValueError, match='dci_input_norm'):
        _paper_config(dict(dci_input_norm='bad'))


def test_exact_decay_membership_and_optimizer_roundtrip():
    from models.mssnet_paper import MSSNetPaper
    model = MSSNetPaper(5, prior_embeddings=torch.randn(5, 9), base_dim=8, fusion_dim=16, num_heads=2)
    groups = optimizer_parameters(model, 'adamw', .01, True)
    names = {id(p): n for n, p in model.named_parameters()}
    actual = [{names[id(p)] for p in group['params']} for group in groups]
    expected_no_decay = {n for n, p in model.named_parameters()
                         if n.endswith('bias') or p.ndim <= 1 or '.grn.' in n}
    assert actual[1] == expected_no_decay
    assert actual[0] == set(names.values()) - expected_no_decay
    assert 'pgfa.classifier.weight' in actual[0]
    assert groups[1]['weight_decay'] == 0
    optimizer = torch.optim.AdamW(groups, lr=.001)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    restored = torch.optim.AdamW(optimizer_parameters(model, 'adamw', .01, True), lr=.001)
    restored.load_state_dict(optimizer.state_dict())
    assert len(restored.param_groups) == 2
    for parameter, state in optimizer.state.items():
        for key in state:
            torch.testing.assert_close(restored.state[parameter][key], state[key], rtol=0, atol=0)
    for name, cls in [('adam', torch.optim.Adam), ('adamw', torch.optim.AdamW)]:
        legacy = cls(optimizer_parameters(model, name, 0., False), weight_decay=0.)
        assert len(legacy.param_groups) == 1
        assert list(legacy.param_groups[0]['params']) == list(model.parameters())
    with pytest.raises(ValueError, match='requires --optimizer adamw'):
        optimizer_parameters(model, 'adam', .01, True)


def test_decay_resume_config_and_old_checkpoint():
    saved = dict(model_name='legacy', model_config={'base_dim': 8},
                 optimizer_config=dict(name='adamw', lr=.001, weight_decay=.01, exclude_norm_bias=True))
    args = build_parser().parse_args([])
    restore_resume_options(args, saved)
    assert args.exclude_norm_bias_from_weight_decay
    saved['optimizer_config'].pop('exclude_norm_bias')
    args = build_parser().parse_args([])
    restore_resume_options(args, saved)
    assert not args.exclude_norm_bias_from_weight_decay
    with pytest.raises(ValueError, match='exclude-norm-bias.*contradicts'):
        restore_resume_options(build_parser().parse_args(['--exclude-norm-bias-from-weight-decay']), saved)
