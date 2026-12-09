import copy
import json
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from models.factory import PAPER_DEFAULTS
from options import build_parser
from train_interface import (TrainingNumericalError, _run_train_epoch,
                             _run_validation, _save_numerical_failure,
                             _nonfinite_gradient_names, restore_resume_options)


@pytest.mark.parametrize('parameter_count', [1, 16])
def test_finite_gradient_check_has_one_host_scalar_read(parameter_count):
    model = nn.ParameterList([nn.Parameter(torch.ones(2)) for _ in range(parameter_count)])
    for parameter in model:
        parameter.grad = torch.ones_like(parameter)
    before = [parameter.grad.clone() for parameter in model]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        assert _nonfinite_gradient_names(model) == []
    scalar_reads = sum(event.count for event in profile.key_averages()
                       if event.key == 'aten::_local_scalar_dense')
    assert scalar_reads == 1
    for parameter, expected in zip(model, before):
        torch.testing.assert_close(parameter.grad, expected, rtol=0, atol=0)


def test_gradient_check_handles_missing_sparse_and_multiple_bad_gradients():
    model = nn.Module()
    model.dense = nn.Linear(2, 1)
    model.sparse = nn.Embedding(4, 2, sparse=True)
    assert _nonfinite_gradient_names(model) == []
    model.dense.weight.grad = torch.full_like(model.dense.weight, float('nan'))
    # Uncoalesced COO gradient includes duplicate indices, as embeddings can do.
    model.sparse.weight.grad = torch.sparse_coo_tensor(
        torch.tensor([[1, 1, 2]]),
        torch.tensor([[1., 2.], [3., 4.], [float('inf'), 0.]]), (4, 2),
        check_invariants=True)
    assert _nonfinite_gradient_names(model) == ['dense.weight', 'sparse.weight']
    model.dense.weight.grad = torch.ones_like(model.dense.weight)
    model.sparse.weight.grad = torch.sparse_coo_tensor(
        torch.tensor([[1, 1]]), torch.ones(2, 2), (4, 2), check_invariants=True)
    assert _nonfinite_gradient_names(model) == []


@pytest.mark.parametrize('tokens', [[], ['--preset', 'paper'], ['--model', 'paper']])
def test_backend_option_removed(tokens):
    assert not hasattr(build_parser().parse_args(tokens), 'attention_backend')
    with pytest.raises(SystemExit):
        build_parser().parse_args(tokens + ['--attention-backend', 'math'])


@pytest.mark.parametrize('backend', [None, 'math', 'auto', 'obsolete-runtime-policy'])
@pytest.mark.parametrize('name', ['legacy', 'paper'])
def test_resume_ignores_old_backend_metadata(backend, name):
    architecture = dict(PAPER_DEFAULTS) if name == 'paper' else {'base_dim': 8}
    checkpoint = dict(model_name=name, model_config=architecture, config={},
                      optimizer_config={'name': 'adam', 'lr': .002, 'weight_decay': .01})
    if name == 'paper':
        checkpoint['model'] = {'dci.output_norm.weight': torch.ones(1)}
    if backend is not None:
        checkpoint['config']['attention_backend'] = backend
    args = build_parser().parse_args([])
    restore_resume_options(args, checkpoint)
    assert not hasattr(args, 'attention_backend')
    assert args.model == name
    assert args.base_dim == architecture['base_dim']
    assert (args.optimizer, args.learning_rate, args.weight_decay) == ('adam', .002, .01)
    if name == 'paper':
        assert args.paper_revision == architecture['revision']
        assert args.kv_stride == architecture['kv_stride']


@pytest.mark.parametrize('phase', ['train', 'validation'])
def test_attention_respects_external_pytorch_policy(phase):
    class AttentionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(()))

        def forward(self, inputs):
            # With every SDPA backend disabled, a plain attention call must fail.
            # Any local math override would incorrectly make this call succeed.
            return F.scaled_dot_product_attention(inputs, inputs, inputs) * self.scale

    model = AttentionModel()
    inputs = torch.ones(1, 1, 2, 2)
    loader = [(inputs, torch.zeros_like(inputs), torch.tensor([1]))]
    from torch.nn.attention import sdpa_kernel
    with sdpa_kernel([]), pytest.raises(RuntimeError, match='No viable backend'):
        if phase == 'train':
            _run_train_epoch(model, loader, torch.optim.Adam(model.parameters()), nn.MSELoss(), 'cpu')
        else:
            _run_validation(model, loader, nn.MSELoss(), 'cpu')


@pytest.mark.parametrize('stage', ['loss', 'backward'])
@pytest.mark.parametrize('bad_value', [float('nan'), float('inf')])
@pytest.mark.parametrize('populated_optimizer', [False, True])
def test_nonfinite_aborts_before_update_and_saves_evidence(tmp_path, stage, bad_value, populated_optimizer):
    model = nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters())
    if populated_optimizer:
        nn.MSELoss()(model(torch.ones(1, 2)), torch.ones(1, 1)).backward()
        optimizer.step()
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    optimizer.step = Mock(wraps=optimizer.step)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    inputs, targets, ids = torch.ones(1, 2), torch.ones(1, 1), torch.tensor([411])
    if stage == 'backward':
        model.weight.register_hook(lambda grad: torch.full_like(grad, bad_value))
        criterion = nn.MSELoss()
    else:
        criterion = lambda logits, target: logits.sum() * 0 + bad_value
    progress = dict(epoch=3, epoch_complete=False, next_batch=0, loss_sum=0., loss_count=0)
    with pytest.raises(TrainingNumericalError) as caught:
        _run_train_epoch(model, [(inputs, targets, ids)], optimizer, criterion, 'cpu',
                         epoch=3, progress_state=progress)
    error = caught.value
    assert error.diagnostics['stage'] == stage
    assert error.diagnostics['record_ids'] == [411]
    assert error.diagnostics['batch'] == 1
    if stage == 'backward':
        assert error.diagnostics['bad_gradient_names'] == ['weight']
    optimizer.step.assert_not_called()
    optimizer_after = optimizer.state_dict()
    assert optimizer_after['param_groups'] == optimizer_before['param_groups']
    assert optimizer_after['state'].keys() == optimizer_before['state'].keys()
    for parameter_id, state in optimizer_before['state'].items():
        for key, value in state.items():
            torch.testing.assert_close(optimizer_after['state'][parameter_id][key], value, rtol=0, atol=0)
    assert progress['next_batch'] == 0
    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(parameter, initial[name], rtol=0, atol=0)
    (tmp_path / 'last.pt').write_bytes(b'known-good')
    (tmp_path / 'best.pt').write_bytes(b'best-good')
    path = _save_numerical_failure(tmp_path, error, model, optimizer, None, .5,
                                   {}, progress)
    payload = torch.load(path, weights_only=False)
    assert payload['failure']['stage'] == stage
    assert payload['failure']['runtime']['torch_version'] == str(torch.__version__)
    if stage == 'backward':
        assert not torch.isfinite(payload['failure']['gradients']['weight']).any()
    torch.testing.assert_close(payload['failure']['inputs'], inputs)
    torch.testing.assert_close(payload['failure']['targets'], targets)
    assert payload['training_progress']['next_batch'] == 0
    assert 'rng_state' in payload
    metadata = json.loads((tmp_path / 'failure.json').read_text())
    assert metadata['stage'] == stage
    assert 'attention_backend' not in metadata
    assert 'attention_backend' not in payload['config']
    assert (tmp_path / 'last.pt').read_bytes() == b'known-good'
    assert (tmp_path / 'best.pt').read_bytes() == b'best-good'
