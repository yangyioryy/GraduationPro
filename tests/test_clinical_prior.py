import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from utils.clinical_prior import (DEFAULT_REVISION, description_digest,
                                  generate_clinical_prior, load_clinical_prior,
                                  mean_non_special_tokens, validate_clinical_prior)


def config():
    return json.loads((Path(__file__).resolve().parents[1] /
                       "configs/ptbxl_class_descriptions.json").read_text(encoding="utf-8"))


@pytest.fixture
def payload():
    cfg = config()
    texts = [cfg["descriptions"][label] for label in cfg["labels"]]
    return {"embeddings": torch.ones(5, 3), "metadata": {
        "schema_version": 1, "labels": cfg["labels"], "model_id": "fixture",
        "revision": DEFAULT_REVISION, "tokenizer_id": "fixture",
        "tokenizer_revision": DEFAULT_REVISION, "pooling": "mean_non_special_tokens",
        "max_length": 256, "descriptions": texts,
        "description_source": cfg["description_source"],
        "description_sha256": description_digest(texts), "embedding_dim": 3,
        "synthetic": True, "created_utc": "2026-12-07T00:00:00+00:00"}}


def test_pool_excludes_special_and_padding():
    hidden = torch.tensor([[[100.], [2.], [4.], [200.], [300.]]])
    result = mean_non_special_tokens(hidden, torch.tensor([[1, 1, 1, 1, 0]]),
                                    torch.tensor([[1, 0, 0, 1, 0]]))
    torch.testing.assert_close(result, torch.tensor([[3.]]))
    with pytest.raises(ValueError, match="no non-special"):
        mean_non_special_tokens(hidden, torch.ones(1, 5), torch.ones(1, 5))


def test_synthetic_opt_in_and_serialization(payload, tmp_path):
    labels = payload["metadata"]["labels"]
    with pytest.raises(ValueError, match="synthetic"):
        validate_clinical_prior(payload, labels)
    path = tmp_path / "prior.pt"
    torch.save(payload, path)
    loaded = load_clinical_prior(path, labels, allow_synthetic=True)
    torch.testing.assert_close(loaded["embeddings"], payload["embeddings"])


@pytest.mark.parametrize("change", ["missing", "order", "duplicate", "nan", "zero", "shape", "integer", "digest", "revision", "dimension"])
def test_reject_invalid(payload, change):
    labels = list(payload["metadata"]["labels"])
    if change == "missing":
        del payload["metadata"]["model_id"]
    elif change == "order":
        labels.reverse()
    elif change == "duplicate":
        labels[0] = labels[1]
    elif change == "nan":
        payload["embeddings"][0, 0] = float("nan")
    elif change == "zero":
        payload["embeddings"][0] = 0
    elif change == "shape":
        payload["embeddings"] = torch.ones(4, 3)
    elif change == "integer":
        payload["embeddings"] = torch.ones(5, 3, dtype=torch.long)
    elif change == "digest":
        payload["metadata"]["descriptions"][0] += "changed"
    elif change == "revision":
        payload["metadata"]["synthetic"] = False
        payload["metadata"]["revision"] = "main"
    elif change == "dimension":
        payload["metadata"]["embedding_dim"] = 4
    with pytest.raises(ValueError):
        validate_clinical_prior(payload, labels, allow_synthetic=True)


def test_reject_unannotated(payload):
    with pytest.raises(ValueError, match="metadata"):
        validate_clinical_prior(payload["embeddings"], payload["metadata"]["labels"])


def test_generation_freezes_encoder_and_roundtrips(tmp_path):
    cfg = config()
    calls = []

    class Tokenizer:
        def __call__(self, texts, **kwargs):
            assert texts == [cfg["descriptions"][x] for x in cfg["labels"]]
            assert kwargs["return_special_tokens_mask"]
            return {"input_ids": torch.ones(5, 4, dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 1, 1, 0]] * 5),
                    "special_tokens_mask": torch.tensor([[1, 0, 1, 0]] * 5)}

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, **kwargs):
            assert not self.training and not self.weight.requires_grad
            assert torch.is_inference_mode_enabled()
            assert "special_tokens_mask" not in kwargs
            return SimpleNamespace(last_hidden_state=torch.arange(60.).reshape(5, 4, 3))

    def loader(obj):
        def load(model_id, **kwargs):
            calls.append((model_id, kwargs))
            return obj
        return SimpleNamespace(from_pretrained=load)

    fake = SimpleNamespace(AutoTokenizer=loader(Tokenizer()), AutoModel=loader(Encoder()))
    with patch.dict(sys.modules, {"transformers": fake}):
        result = generate_clinical_prior(cfg, local_files_only=True, cache_dir="fixture-cache")
    assert len(calls) == 2
    assert all(c[1]["revision"] == DEFAULT_REVISION for c in calls)
    assert all(c[1]["local_files_only"] for c in calls)
    torch.testing.assert_close(result["embeddings"], torch.arange(60.).reshape(5, 4, 3)[:, 1])
    path = tmp_path / "generated.pt"
    torch.save(result, path)
    loaded = load_clinical_prior(path, cfg["labels"])
    assert loaded["metadata"]["synthetic"] is False
    assert loaded["metadata"]["sources"] == cfg["sources"]
