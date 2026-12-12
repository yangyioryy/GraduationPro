"""Weighted BCE math, saved contracts, leakage boundaries and launch safety."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

import inference
import train_interface as training
from options import build_parser
from utils.paper_loss import (bce_positive_weights, build_loss, make_bce_loss_config,
                              prediction_logits, restore_checkpoint_loss_options,
                              validate_loss_config)


def weighted():
    return make_bce_loss_config([.5, .2, .1, .8, 0], .5)


def test_formula_and_saturated_gradients():
    config = weighted()
    x = torch.tensor([[-1000., -2., 0., 2., 1000.], [1000., 2., 0., -2., -1000.]], requires_grad=True)
    y = torch.tensor([[1., 0., 1., 0., 1.], [0., 1., 0., 1., 0.]])
    weights = torch.tensor(config['pos_weight'])
    manual = (y * weights * F.softplus(-x) + (1-y) * F.softplus(x)).mean()
    actual = build_loss(config)(x, y)
    reference = F.binary_cross_entropy_with_logits(x, y, pos_weight=weights)
    torch.testing.assert_close(actual, manual)
    torch.testing.assert_close(actual, reference)
    gradients = [torch.autograd.grad(loss, x, retain_graph=True)[0] for loss in [actual, manual, reference]]
    for gradient in gradients:
        assert torch.isfinite(gradient).all()
        torch.testing.assert_close(gradient, gradients[0])


def test_power_zero_exact_loss_gradient_and_raw_logits():
    torch.manual_seed(43)
    x = torch.randn(7, 5, requires_grad=True)
    y = torch.randint(2, x.shape).float()
    criterion = build_loss(make_bce_loss_config(None, 0))
    assert criterion.pos_weight is None
    actual, expected = criterion(x, y), torch.nn.BCEWithLogitsLoss()(x, y)
    assert torch.equal(actual, expected)
    assert torch.equal(torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0])
    assert prediction_logits(x, build_loss(weighted())) is x
    assert torch.equal(torch.sigmoid(prediction_logits(x, criterion)), x.sigmoid())


def test_weights_endpoints_and_clamp():
    torch.testing.assert_close(bce_positive_weights([0, 1, .5, .2, .01], .5), torch.tensor([3., 1., 1., 2., 3.]))
    assert torch.equal(bce_positive_weights([0, 1], 0), torch.ones(2))


@pytest.mark.parametrize('power', [True, float('nan'), float('inf'), -.1, 1.1, '0.5'])
def test_bad_power(power):
    with pytest.raises(ValueError):
        make_bce_loss_config([.2], power)


@pytest.mark.parametrize('freq', [[], [[.2]], [float('nan')], [float('inf')], [-.1], [1.1]])
def test_bad_frequencies(freq):
    with pytest.raises(ValueError):
        bce_positive_weights(freq, .5)


@pytest.mark.parametrize('key,value', [
    ('pos_weight', [1]), ('pos_weight', [float('nan')]*5), ('pos_weight', [float('inf')]*5),
    ('pos_weight', [4]*5), ('pos_weight', [1]*5), ('class_frequencies', [.2]*4),
    ('frequency_source', 'fold9'), ('positive_weight_cap', 4), ('unknown', 1),
    ('bce_positive_weight_power', float('nan'))])
def test_bad_saved_config(key, value):
    config = weighted()
    config[key] = value
    with pytest.raises(ValueError):
        build_loss(config)


def test_schema_requires_provenance_and_entrypoint_class_count():
    with pytest.raises(ValueError):
        build_loss({'name': 'bce', 'pos_weight': [2]*5})
    with pytest.raises(ValueError, match='5 class'):
        validate_loss_config(make_bce_loss_config([.2], .5), 5)
    config = weighted()
    config['name'] = 'paper'
    with pytest.raises(ValueError, match='BCE weighting'):
        build_loss(config)
    for config in [{}, {'name': 'bce'}]:
        assert build_loss(config).pos_weight is None


@pytest.mark.parametrize('parser_factory', [build_parser, inference.build_inference_parser])
@pytest.mark.parametrize('saved', [{}, {'name': 'bce'}, weighted(),
    {'name': 'paper', 'class_frequencies': [.2]*5}])
def test_checkpoint_defaults_and_explicit_matching(parser_factory, saved):
    # Default paper preset must not override a weighted BCE checkpoint.
    args = parser_factory().parse_args(['--preset', 'paper', '--checkpoint', 'old.pt'])
    restore_checkpoint_loss_options(args, saved, 5)
    assert args.loss == saved.get('name', 'bce')
    power = saved.get('bce_positive_weight_power', 0)
    args = parser_factory().parse_args(['--checkpoint', 'old.pt', '--loss', args.loss,
                                       '--bce-positive-weight-power', str(power)])
    restore_checkpoint_loss_options(args, saved, 5)
    for flags in [['--loss', 'paper' if args.loss == 'bce' else 'bce'],
                  ['--bce-positive-weight-power', '0' if power else '.5']]:
        conflicting = parser_factory().parse_args(['--checkpoint', 'old.pt'] + flags)
        with pytest.raises(ValueError, match='contradicts checkpoint'):
            restore_checkpoint_loss_options(conflicting, saved, 5)


@pytest.mark.parametrize('value', ['nan', 'inf', '-.1', '1.1'])
def test_cli_invalid_power(value):
    with pytest.raises(SystemExit):
        build_parser().parse_args(['--bce-positive-weight-power', value])


def test_cli_fresh_paper_rejected_but_checkpoint_deferred():
    with pytest.raises(SystemExit):
        build_parser().parse_args(['--preset', 'paper', '--bce-positive-weight-power', '.5'])
    build_parser().parse_args(['--preset', 'paper', '--bce-positive-weight-power', '.5', '--checkpoint', 'saved.pt'])


def test_frequencies_exclude_heldout_and_smoke_limits(monkeypatch):
    frame = pd.DataFrame({'strat_fold': [1, 8, 9, 10],
                          'target': [np.array(x, dtype=np.float32) for x in [[1,0,0,1,0], [0,1,0,0,1], [1]*5, [1]*5]]})
    monkeypatch.setattr(training, 'load_ptbxl_metadata', lambda root: frame)
    args = build_parser().parse_args(['--max-train-records', '1'])
    before = make_bce_loss_config(training.training_class_frequencies(args.data_root), .5)
    frame.at[2, 'target'] = np.zeros(5)
    frame.at[3, 'target'] = np.zeros(5)
    assert make_bce_loss_config(training.training_class_frequencies(args.data_root), .5) == before
    assert before['class_frequencies'] == [.5, .5, 0., .5, .5]


def test_resume_no_frequency_read_and_exact_persisted_vector(tmp_path, monkeypatch):
    config = weighted()
    path = tmp_path/'saved.pt'
    checkpoint = {'model_name': 'legacy', 'model_config': {}, 'loss_config': config}
    torch.save(checkpoint, path)
    restored = torch.load(path, weights_only=False)
    monkeypatch.setattr(training, 'training_class_frequencies', lambda root: pytest.fail('resume read frequencies'))
    args = build_parser().parse_args(['--checkpoint', str(path)])
    training.restore_resume_options(args, restored)
    assert args.bce_positive_weight_power == .5
    assert restored['loss_config'] == config
    assert torch.equal(build_loss(restored['loss_config']).pos_weight, torch.tensor(config['pos_weight']))


def test_default_main_no_frequency_read(tmp_path, monkeypatch):
    monkeypatch.setattr(training, 'training_class_frequencies', lambda root: pytest.fail('power0 read frequencies'))
    monkeypatch.setattr(training, 'create_dataloaders', lambda *a, **kw: ([], [], []))
    # Stop after criterion construction, so no data/model training is required.
    class Built(Exception): pass
    original = training.build_loss
    def check(config):
        assert config == {'name': 'bce'}
        assert original(config).pos_weight is None
        raise Built
    monkeypatch.setattr(training, 'build_loss', check)
    with pytest.raises(Built):
        training.main(['--device', 'cpu', '--base-dim', '2', '--output-dir', str(tmp_path)])


def test_inference_rejects_conflict_before_loader(tmp_path, monkeypatch):
    path = tmp_path/'saved.pt'
    torch.save({'loss_config': weighted(), 'labels': list(training.DEFAULT_LABELS)}, path)
    monkeypatch.setattr(inference, 'create_dataloaders', lambda *a, **kw: pytest.fail('loader reached'))
    with pytest.raises(ValueError, match='contradicts checkpoint'):
        inference.main(['--checkpoint', str(path), '--device', 'cpu', '--loss', 'paper'])


def test_raw_probability_csv_regression(tmp_path):
    logits = torch.tensor([[0., -2., 3., 1., -1.], [1., 2., -3., -1., 0.]])
    y = np.array([[1,0,1,0,1], [0,1,0,1,0]])
    probabilities = torch.sigmoid(prediction_logits(logits, build_loss({}))).numpy()
    csv, _ = inference.write_prediction_outputs(tmp_path/'old', [1,2], y, probabilities)
    table = pd.read_csv(csv)
    for i, label in enumerate(training.DEFAULT_LABELS):
        np.testing.assert_allclose(table[f'{label}_probability'], probabilities[:, i], rtol=1e-7)


def bash_executable():
    candidate = Path('D:/Git/bin/bash.exe')
    return str(candidate) if candidate.exists() else shutil.which('bash')


def test_server_script_safety(tmp_path):
    bash = bash_executable()
    if not bash:
        pytest.skip('Bash unavailable')
    script = 'scripts/run_weighted_bce_20261213.sh'
    env = dict(os.environ, OUTPUT_ROOT=tmp_path.as_posix()+'/outputs', LOG_ROOT=tmp_path.as_posix()+'/logs', PYTHON=Path(sys.executable).as_posix())
    def run(*args):
        return subprocess.run([bash, script, *args], env=env, text=True, capture_output=True)
    assert subprocess.run([bash, '-n', script], capture_output=True).returncode == 0
    fresh = run('--dry-run', 'fresh', 'candidate')
    assert fresh.returncode == 0, fresh.stderr
    assert not (tmp_path/'outputs').exists() and not (tmp_path/'logs').exists()
    for token in ['--bce-positive-weight-power .5', '--schedule-epochs 100', '--epochs 30',
                  '--early-stopping-patience 8', '--early-stopping-min-delta .001', '--morphology-residual-scale 1']:
        assert token in fresh.stdout
    assert '--max-' not in fresh.stdout
    (tmp_path/'outputs'/'candidate').mkdir(parents=True)
    assert run('--dry-run', 'fresh', 'candidate').returncode != 0
    assert run('--dry-run', 'fresh', '../escape').returncode != 0
    assert run('--dry-run', 'resume', 'candidate', str(tmp_path/'missing.pt')).returncode != 0
    last = tmp_path/'outputs'/'candidate'/'last.pt'
    last.touch()
    resumed = run('--dry-run', 'resume', 'candidate', last.as_posix())
    assert resumed.returncode == 0, resumed.stderr
    assert '--checkpoint' in resumed.stdout and '--epochs 30' in resumed.stdout
    assert '--bce-positive-weight-power' not in resumed.stdout and '--loss' not in resumed.stdout
    best = last.with_name('best.pt')
    best.touch()
    assert run('--dry-run', 'resume', 'candidate', best.as_posix()).returncode != 0
    # Actual CPU-only launch must fail CUDA preflight without reserving output/logs.
    if not torch.cuda.is_available():
        data = tmp_path/'data'
        data.mkdir()
        (data/'ptbxl_database.csv').touch()
        (data/'scp_statements.csv').touch()
        (data/'records500').mkdir()
        prior = tmp_path/'prior.pt'
        prior.touch()
        env.update(DATA_ROOT=data.as_posix(), PRIOR_PATH=prior.as_posix())
        rejected = run('fresh', 'cpu-test')
        assert rejected.returncode != 0
        assert 'CUDA preflight failed' in rejected.stderr
        assert not (tmp_path/'outputs'/'cpu-test').exists()
        assert not (tmp_path/'logs').exists()
