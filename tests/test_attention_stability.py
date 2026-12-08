import json
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from models.factory import PAPER_DEFAULTS
from options import build_parser
from train_interface import (TrainingNumericalError, _run_train_epoch,
                             _save_numerical_failure, restore_resume_options)
from utils.attention import attention_context


def test_backend_defaults_and_resume_override():
    assert build_parser().parse_args([]).attention_backend == 'auto'
    assert build_parser().parse_args(['--preset', 'paper']).attention_backend == 'math'
    assert build_parser().parse_args(['--model', 'paper']).attention_backend == 'math'
    assert build_parser().parse_args(['--model', 'paper', '--attention-backend', 'auto']).attention_backend == 'auto'
    assert build_parser().parse_args(['--preset', 'paper', '--attention-backend', 'auto']).attention_backend == 'auto'
    for name, expected in [('legacy', 'auto'), ('paper', 'math')]:
        checkpoint = dict(model_name=name, model_config=dict(PAPER_DEFAULTS) if name == 'paper' else {'base_dim': 8}, config={})
        if name == 'paper':
            checkpoint['model'] = {'dci.output_norm.weight': torch.ones(1)}
        args = build_parser().parse_args([])
        restore_resume_options(args, checkpoint)
        assert args.attention_backend == expected
        checkpoint['config']['attention_backend'] = 'auto'
        restore_resume_options(args, checkpoint)
        assert args.attention_backend == 'auto'
        args = build_parser().parse_args(['--attention-backend', 'math'])
        restore_resume_options(args, checkpoint)
        assert args.attention_backend == 'math'


def test_math_context_restores_even_on_error():
    original = (torch.backends.cuda.flash_sdp_enabled(),
                torch.backends.cuda.mem_efficient_sdp_enabled(),
                torch.backends.cuda.math_sdp_enabled())
    with pytest.raises(RuntimeError, match='test'):
        with attention_context('math'):
            assert not torch.backends.cuda.flash_sdp_enabled()
            assert not torch.backends.cuda.mem_efficient_sdp_enabled()
            assert torch.backends.cuda.math_sdp_enabled()
            raise RuntimeError('test')
    assert original == (torch.backends.cuda.flash_sdp_enabled(),
                        torch.backends.cuda.mem_efficient_sdp_enabled(),
                        torch.backends.cuda.math_sdp_enabled())


def test_extreme_scores_math_agrees_with_double_reference():
    # Large common scores with an exactly representable tied maximum. No
    # assertion about auto's failure: fused behavior varies by device/version.
    q0 = torch.tensor([[[[20000., 20000.]]]])
    k0 = torch.tensor([[[[20000., 20000.], [20000., 20000.], [-20000., -20000.]]]])
    v0 = torch.tensor([[[[1., 3.], [2., -1.], [7., 4.]]]])
    results = []
    for dtype in (torch.float32, torch.float64):
        q, k, v = [x.detach().to(dtype).clone().requires_grad_() for x in (q0, k0, v0)]
        with attention_context('math'):
            output = F.scaled_dot_product_attention(q, k, v)
            output.sum().backward()
        assert all(torch.isfinite(x.grad).all() for x in (q, k, v))
        results.append((output, q.grad, k.grad, v.grad))
    for actual, expected in zip(*results):
        torch.testing.assert_close(actual.double(), expected, rtol=2e-6, atol=.002)


@pytest.mark.parametrize('stage', ['loss', 'backward'])
def test_nonfinite_aborts_before_update_and_saves_evidence(tmp_path, stage):
    model = nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters())
    optimizer.step = Mock(wraps=optimizer.step)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    inputs, targets, ids = torch.ones(1, 2), torch.ones(1, 1), torch.tensor([411])
    if stage == 'backward':
        model.weight.register_hook(lambda grad: torch.full_like(grad, float('nan')))
        criterion = nn.MSELoss()
    else:
        criterion = lambda logits, target: logits.sum() * float('nan')
    progress = dict(epoch=3, epoch_complete=False, next_batch=0, loss_sum=0., loss_count=0)
    with pytest.raises(TrainingNumericalError) as caught:
        _run_train_epoch(model, [(inputs, targets, ids)], optimizer, criterion, 'cpu',
                         epoch=3, progress_state=progress, attention_backend='math')
    error = caught.value
    assert error.diagnostics['stage'] == stage
    assert error.diagnostics['record_ids'] == [411]
    assert error.diagnostics['batch'] == 1
    if stage == 'backward':
        assert error.diagnostics['bad_gradient_names'] == ['weight']
    optimizer.step.assert_not_called()
    assert optimizer.state_dict()['state'] == {}
    assert progress['next_batch'] == 0
    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(parameter, initial[name], rtol=0, atol=0)
    (tmp_path / 'last.pt').write_bytes(b'known-good')
    (tmp_path / 'best.pt').write_bytes(b'best-good')
    path = _save_numerical_failure(tmp_path, error, model, optimizer, None, .5,
                                   {'attention_backend': 'math'}, progress)
    payload = torch.load(path, weights_only=False)
    assert payload['failure']['stage'] == stage
    assert payload['failure']['runtime']['torch_version'] == str(torch.__version__)
    if stage == 'backward':
        assert torch.isnan(payload['failure']['gradients']['weight']).all()
    torch.testing.assert_close(payload['failure']['inputs'], inputs)
    torch.testing.assert_close(payload['failure']['targets'], targets)
    assert payload['training_progress']['next_batch'] == 0
    assert 'rng_state' in payload
    assert json.loads((tmp_path / 'failure.json').read_text())['stage'] == stage
    assert (tmp_path / 'last.pt').read_bytes() == b'known-good'
    assert (tmp_path / 'best.pt').read_bytes() == b'best-good'
