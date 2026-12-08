"""Offline integration tests; no actual ClinicalBERT generation is claimed."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from dataloader import DEFAULT_LABELS
from models.factory import build_model, build_model_from_checkpoint
from options import build_parser
from train_interface import (_save_checkpoint, architecture_config, restore_resume_options,
                             training_class_frequencies, _run_validation)
from utils.clinical_prior import DEFAULT_REVISION, description_digest, validate_clinical_prior
from utils.paper_loss import PaperClassificationLoss


def prior_fixture():
    texts = ["offline test " + label for label in DEFAULT_LABELS]
    return {"embeddings": torch.randn(5, 6), "metadata": {
        "schema_version": 1, "labels": list(DEFAULT_LABELS), "model_id": "offline-fixture",
        "revision": DEFAULT_REVISION, "tokenizer_id": "offline-fixture",
        "tokenizer_revision": DEFAULT_REVISION, "pooling": "mean_non_special_tokens",
        "max_length": 32, "descriptions": texts,
        "description_source": "project-authored class physiology descriptions",
        "description_sha256": description_digest(texts), "embedding_dim": 6,
        "synthetic": True, "created_utc": "2026-12-07T00:00:00+00:00"}}


def test_equation_five_and_bce_limit():
    z = torch.tensor([[-2., .3, 1.], [.5, -1., 2.]], requires_grad=True)
    y = torch.tensor([[1., 0., 1.], [0., 1., 0.]])
    frequencies = torch.tensor([.2, .5, .7])
    loss = PaperClassificationLoss(frequencies, tau=.4, gamma_pos=.5, gamma_neg=2., label_smoothing=.1)
    adjusted = z - .4 * frequencies.log()
    p = adjusted.sigmoid()
    smooth = y * .9 + .05
    expected = -(smooth * (1-p)**.5 * p.log() + (1-smooth)*p**2*(1-p).log()).sum(1).mean()
    torch.testing.assert_close(loss(z, y), expected)
    loss(z, y).backward()
    assert torch.isfinite(z.grad).all()
    bce = PaperClassificationLoss(frequencies, tau=0, gamma_pos=0, gamma_neg=0)
    torch.testing.assert_close(bce(z, y), F.binary_cross_entropy_with_logits(z, y, reduction="none").sum(1).mean())
    assert torch.isfinite(loss(torch.tensor([[1000., -1000., 0.]]), y[:1]))


@pytest.mark.parametrize("gamma_pos,gamma_neg", [(0.5, 0.5), (0.0, 4.0), (0.0, 0.0)])
@pytest.mark.parametrize("targets", [[[1., 0.]], [[0., 1.]]])
def test_extreme_logits_have_finite_loss_and_gradients(gamma_pos, gamma_neg, targets):
    logits = torch.tensor([[1000., -1000.]], requires_grad=True)
    criterion = PaperClassificationLoss([.2, .8], gamma_pos=gamma_pos, gamma_neg=gamma_neg)
    loss = criterion(logits, torch.tensor(targets))
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_preset_explicit_override_and_paper_default():
    args = build_parser().parse_args(["--preset", "paper", "--batch-size", "2", "--base-dim=8", "--epochs", "1"])
    assert (args.model, args.loss, args.optimizer, args.scheduler) == ("paper", "paper", "adam", "warmup_cosine")
    assert (args.batch_size, args.base_dim, args.epochs, args.weight_decay) == (2, 8, 1, 0.)
    assert build_parser().parse_args(["--preset", "paper", "--weight-decay", ".1"]).weight_decay == .1
    assert build_parser().parse_args([]).weight_decay == 1e-4
    assert build_parser().parse_args(["--model", "paper"]).loss == "paper"
    assert build_parser().parse_args([]).loss == "bce"


@pytest.mark.parametrize("switch", ["--base-d", "--base-d=8", "--learning-r"])
def test_abbreviated_switches_cannot_bypass_explicit_configuration(switch):
    tokens = ["--preset", "paper", switch]
    if "=" not in switch:
        tokens.append("8")
    with pytest.raises(SystemExit):
        build_parser().parse_args(tokens)


def test_frequencies_use_all_training_metadata(monkeypatch):
    frame = pd.DataFrame({"strat_fold": [1, 8, 9, 10], "target": [np.array([1,0]), np.array([0,1]), np.array([1,1]), np.array([1,1])]})
    monkeypatch.setattr("train_interface.load_ptbxl_metadata", lambda path: frame)
    assert training_class_frequencies("unused") == [.5, .5]


def test_paper_self_contained_round_trip_and_resume(tmp_path, monkeypatch):
    # Explicit test-only opt-in at the validator boundary; production stays strict.
    monkeypatch.setattr("models.factory.validate_clinical_prior", lambda p, labels: validate_clinical_prior(p, labels, allow_synthetic=True))
    args = build_parser().parse_args(["--preset", "paper", "--base-dim", "8", "--fusion-dim", "16", "--attention-heads", "2"])
    model = build_model("paper", labels=DEFAULT_LABELS, model_config=architecture_config(args), prior_payload=prior_fixture()).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=.002, weight_decay=.1)
    config = dict(model_name="paper", model_config=model.model_config, loss_config=PaperClassificationLoss([.1]*5).config(), optimizer_config=dict(name="adam", lr=.002, weight_decay=.1), scheduler_config=dict(name="none", step_size=50, gamma=.1), selection_metric="macro_auc", samples=129, batch_size=2, seed=1234)
    path = tmp_path / "saved.pt"
    _save_checkpoint(path, model, optimizer, None, 1, .5, config)
    checkpoint = torch.load(path, weights_only=False)
    assert checkpoint["scheduler"] is None
    restored = build_model_from_checkpoint(checkpoint, labels=DEFAULT_LABELS).eval()
    x = torch.randn(2, 12, 129)
    with torch.no_grad():
        torch.testing.assert_close(model(x), restored(x))
    resume = build_parser().parse_args([])
    restore_resume_options(resume, checkpoint)
    assert (resume.model, resume.base_dim, resume.fusion_dim, resume.attention_heads, resume.optimizer, resume.scheduler, resume.samples) == ("paper",8,16,2,"adam","none",129)
    assert resume.weight_decay == .1  # Existing checkpoints retain their original decay.
    with pytest.raises(ValueError, match="weight-decay.*contradicts"):
        restore_resume_options(build_parser().parse_args(["--weight-decay", "0"]), checkpoint)
    contradictory = build_parser().parse_args(["--base-dim", "16"])
    with pytest.raises(ValueError, match="contradicts"):
        restore_resume_options(contradictory, checkpoint)
    with pytest.raises(ValueError, match="label order"):
        build_model_from_checkpoint(checkpoint, labels=list(reversed(DEFAULT_LABELS)))
    bad = copy.deepcopy(checkpoint)
    bad["model_config"]["fusion_dim"] = 32
    with pytest.raises(RuntimeError):
        build_model_from_checkpoint(bad, labels=DEFAULT_LABELS)


def test_legacy_round_trip_and_unknown_rejection():
    model = build_model("legacy", labels=DEFAULT_LABELS, model_config={"base_dim": 8})
    checkpoint = dict(model=model.state_dict(), labels=list(DEFAULT_LABELS), config={"base_dim":8})
    restored = build_model_from_checkpoint(checkpoint, labels=DEFAULT_LABELS)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key])
    with pytest.raises(ValueError, match="Unrecognized"):
        build_model_from_checkpoint(dict(model={}, labels=list(DEFAULT_LABELS)), labels=DEFAULT_LABELS)


@pytest.mark.parametrize("revision", [1, 2])
def test_paper_revision_checkpoint_compatibility(revision, monkeypatch):
    monkeypatch.setattr("models.factory.validate_clinical_prior", lambda p, labels: validate_clinical_prior(p, labels, allow_synthetic=True))
    args = build_parser().parse_args(["--preset", "paper", "--paper-revision", str(revision),
                                     "--base-dim", "8", "--fusion-dim", "16", "--attention-heads", "2"])
    model = build_model("paper", labels=DEFAULT_LABELS, model_config=architecture_config(args), prior_payload=prior_fixture()).eval()
    checkpoint = dict(model_name="paper", model_config=dict(model.model_config),
                      model=model.state_dict(), labels=list(DEFAULT_LABELS), prior_metadata=model.prior_metadata)
    if revision == 1:
        # Exact shape of pre-revision architecture metadata, with no added parameters.
        del checkpoint["model_config"]["revision"]
        assert not any(k.startswith("dci.output_norm.") for k in checkpoint["model"])
    del checkpoint["model_config"]["prior_mode"]  # Both historical revisions predate this option.
    restored = build_model_from_checkpoint(checkpoint, labels=DEFAULT_LABELS).eval()
    assert restored.model_config["revision"] == revision
    assert restored.model_config["prior_mode"] == "raw"
    assert restored.dci.kv_stride == (8 if revision == 1 else 1)
    assert set(restored.state_dict()) == set(model.state_dict())
    x = torch.randn(2, 12, 129)
    with torch.no_grad():
        torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)
        features = restored.forward_features(x)
        raw = features["Frhy"] + features["alpha"] * features["attention_output"]
        expected = raw if revision == 1 else F.layer_norm(raw.permute(0, 2, 3, 1), (32,), eps=1e-6).permute(0, 3, 1, 2)
        torch.testing.assert_close(features["F3"], expected, rtol=0, atol=0)
    resume = build_parser().parse_args([])
    restore_resume_options(resume, checkpoint)
    assert resume.paper_revision == revision
    conflict = build_parser().parse_args(["--paper-revision", str(3 - revision)])
    with pytest.raises(ValueError, match="contradicts"):
        restore_resume_options(conflict, checkpoint)
    contradictory = copy.deepcopy(checkpoint)
    contradictory["model_config"]["revision"] = 3 - revision
    with pytest.raises(ValueError, match="contradicts"):
        build_model_from_checkpoint(contradictory, labels=DEFAULT_LABELS)
    for invalid in (0, 3, True, 1.0, "2"):
        invalid_config = {**model.model_config, "revision": invalid}
        with pytest.raises(ValueError, match="revision"):
            build_model("paper", labels=DEFAULT_LABELS, model_config=invalid_config, prior_payload=prior_fixture())


def test_centered_prior_checkpoint_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr("models.factory.validate_clinical_prior", lambda p, labels: validate_clinical_prior(p, labels, allow_synthetic=True))
    args = build_parser().parse_args(["--preset", "paper", "--prior-mode", "centered",
                                     "--base-dim", "8", "--fusion-dim", "16", "--attention-heads", "2"])
    assert (args.optimizer, args.learning_rate, args.weight_decay, args.paper_revision) == ("adam", .001, 0., 2)
    prior = prior_fixture()
    original = prior["embeddings"].clone()
    model = build_model("paper", labels=DEFAULT_LABELS, model_config=architecture_config(args), prior_payload=prior).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    config = dict(model_config=model.model_config, optimizer_config=dict(name="adam", lr=.001, weight_decay=args.weight_decay))
    path = tmp_path / "centered.pt"
    _save_checkpoint(path, model, optimizer, None, 1, .5, config)
    checkpoint = torch.load(path, weights_only=False)
    assert checkpoint["model_config"]["prior_mode"] == "centered"
    torch.testing.assert_close(checkpoint["model"]["pgfa.prior_embeddings"], original, rtol=0, atol=0)
    restored = build_model_from_checkpoint(checkpoint, labels=DEFAULT_LABELS).eval()
    x = torch.randn(2, 12, 129)
    with torch.no_grad():
        torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)
    torch.testing.assert_close(prior["embeddings"], original, rtol=0, atol=0)
    resume = build_parser().parse_args([])
    restore_resume_options(resume, checkpoint)
    assert (resume.prior_mode, resume.optimizer, resume.learning_rate, resume.weight_decay) == ("centered", "adam", .001, 0.)
    with pytest.raises(ValueError, match="prior-mode.*contradicts"):
        restore_resume_options(build_parser().parse_args(["--prior-mode", "raw"]), checkpoint)
    with pytest.raises(ValueError, match="prior_mode"):
        build_model("paper", labels=DEFAULT_LABELS, model_config={"prior_mode": "unknown"}, prior_payload=prior)


def test_validation_uses_calibrated_probabilities():
    model = torch.nn.Identity()
    loss = PaperClassificationLoss([.2, .8])
    raw = torch.tensor([[0., 0.]])
    _, _, probabilities = _run_validation(model, [(raw, torch.ones_like(raw), [1])], loss, torch.device("cpu"))
    np.testing.assert_allclose(probabilities, loss.calibrated_logits(raw).sigmoid().numpy())
