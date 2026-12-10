"""Validation stopping is independent of best-weight selection and resumable."""
import json
from pathlib import Path

import pytest
import torch

from options import build_parser
from train_interface import _save_checkpoint, restore_resume_options, update_early_stopping


def initial():
    return dict(reference=None, wait=0, stopped=False)


def replay(scores, patience=10, delta=0., state=None, offset=0):
    state = initial() if state is None else state
    for epoch, score in enumerate(scores, offset + 1):
        state = update_early_stopping(state, score, patience, delta)
        if state['stopped']:
            return epoch, state
    return None, state


@pytest.mark.parametrize('directory,best_epoch,stop_epoch', [
    ('paper-fusion-ln-lr3e-4-100ep', 23, 33),
    ('paper-lr3e-4-100ep', 29, 39),
])
def test_replay_recorded_validation_curve(directory, best_epoch, stop_epoch):
    path = Path(__file__).resolve().parents[1] / 'runs' / directory / 'train_log.jsonl'
    if not path.exists():
        pytest.skip('Local historical run is not distributed with the repository')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [r for r in rows if r.get('event') == 'epoch']
    scores = [r['validation_metrics']['macro_roc_auc'] for r in rows]
    stopped, state = replay(scores)
    assert stopped == stop_epoch
    assert max(range(stopped), key=scores.__getitem__) + 1 == best_epoch
    assert state['wait'] == 10


def test_min_delta_does_not_replace_strict_best_weight_selection():
    scores = [.8, .8004, .8008, .8011, .8015, .8019]
    stopped, state = replay(scores, patience=2, delta=.001)
    assert stopped == 3
    assert state['reference'] == .8
    # The same strict comparison used by best.pt still selects epoch 3.
    assert max(range(stopped), key=scores.__getitem__) == 2
    state = update_early_stopping(initial(), .8, 2, .001)
    state = update_early_stopping(state, .8011, 2, .001)
    assert state == dict(reference=.8011, wait=0, stopped=False)


@pytest.mark.parametrize('epoch_complete', [False, True])
def test_checkpoint_restart_has_exact_same_stop(tmp_path, epoch_complete):
    scores = [.7, .8, .79, .78, .77, .76]
    expected, expected_state = replay(scores, patience=3)
    _, state = replay(scores[:3], patience=3)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    progress = dict(epoch=3 if epoch_complete else 4, epoch_complete=epoch_complete,
                    next_batch=0 if epoch_complete else 1, early_stopping_state=state)
    path = tmp_path / 'last.pt'
    _save_checkpoint(path, model, optimizer, None, progress['epoch'], .8, {}, progress)
    restored = torch.load(path, weights_only=False)['training_progress']
    # A partial training epoch has not yet contributed a validation score.
    start = restored['epoch'] + int(restored['epoch_complete'])
    stopped, actual = replay(scores[start - 1:], patience=3,
                             state=restored['early_stopping_state'], offset=start - 1)
    assert (stopped, actual) == (expected, expected_state)


def checkpoint(config=None):
    return dict(model_name='legacy', model_config={'base_dim': 8}, config=config or {})


def test_historical_resume_defaults_disabled_but_explicit_enable_is_allowed():
    args = build_parser().parse_args([])
    restore_resume_options(args, checkpoint())
    assert args.early_stopping_patience == 0
    assert replay([.9, .8, .7], patience=0) == (None, initial())
    args = build_parser().parse_args(['--early-stopping-patience', '2'])
    restore_resume_options(args, checkpoint())
    assert args.early_stopping_patience == 2


def test_resume_restores_settings_and_rejects_explicit_conflicts():
    saved = checkpoint(dict(early_stopping_patience=10, early_stopping_min_delta=.001))
    args = build_parser().parse_args([])
    restore_resume_options(args, saved)
    assert (args.early_stopping_patience, args.early_stopping_min_delta) == (10, .001)
    for tokens in (['--early-stopping-patience', '0'], ['--early-stopping-min-delta', '0']):
        with pytest.raises(ValueError, match='contradicts checkpoint'):
            restore_resume_options(build_parser().parse_args(tokens), saved)


@pytest.mark.parametrize('option,value', [
    ('patience', '-1'), ('patience', '1.5'), ('patience', 'nan'),
    ('min-delta', '-.01'), ('min-delta', 'nan'), ('min-delta', 'inf'),
])
def test_invalid_cli(option, value):
    with pytest.raises(SystemExit):
        build_parser().parse_args([f'--early-stopping-{option}={value}'])
