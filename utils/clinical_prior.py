"""Generate and validate frozen, provenance-bearing class text anchors."""
from datetime import datetime, timezone
import hashlib
import json
import re

import torch

DEFAULT_MODEL_ID = "emilyalsentzer/Bio_ClinicalBERT"
DEFAULT_REVISION = "d5892b39a4adaed74b92212a44081509db72f87b"
POOLING = "mean_non_special_tokens"


def description_digest(descriptions):
    return hashlib.sha256(json.dumps(descriptions, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_clinical_prior(payload, labels, *, allow_synthetic=False):
    """Validate structural provenance, not cryptographic model authenticity."""
    labels = list(labels)
    if not labels or any(not isinstance(x, str) or not x for x in labels) or len(set(labels)) != len(labels):
        raise ValueError("labels must be nonempty unique strings")
    if not isinstance(payload, dict) or not isinstance(payload.get("metadata"), dict):
        raise ValueError("clinical prior requires embeddings and provenance metadata")
    embeddings, metadata = payload.get("embeddings"), payload["metadata"]
    if not isinstance(embeddings, torch.Tensor) or not embeddings.is_floating_point():
        raise ValueError("embeddings must be a floating-point tensor")
    if embeddings.ndim != 2 or embeddings.shape[0] != len(labels) or embeddings.shape[1] <= 0:
        raise ValueError("embeddings must have shape [number of labels, positive embedding dimension]")
    if not torch.isfinite(embeddings).all() or (embeddings.abs().sum(dim=1) == 0).any():
        raise ValueError("embeddings must be finite and nonzero in every row")
    if metadata.get("labels") != labels:
        raise ValueError("clinical prior label order does not match requested labels")
    if type(metadata.get("synthetic")) is not bool:
        raise ValueError("metadata must explicitly declare synthetic boolean")
    if metadata["synthetic"] and not allow_synthetic:
        raise ValueError("synthetic clinical priors are only allowed explicitly for tests")
    if metadata.get("schema_version") != 1:
        raise ValueError("unsupported clinical prior schema_version")
    if type(metadata.get("embedding_dim")) is not int or metadata["embedding_dim"] != embeddings.shape[1]:
        raise ValueError("metadata embedding_dim mismatch")
    for key in ("model_id", "revision", "tokenizer_id", "tokenizer_revision", "description_source", "created_utc"):
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise ValueError(f"missing provenance field: {key}")
    if not metadata["synthetic"]:
        for key in ("revision", "tokenizer_revision"):
            if not re.fullmatch(r"[0-9a-f]{40}", metadata[key]):
                raise ValueError(f"{key} must be a resolved 40-character commit hash")
    if metadata.get("pooling") != POOLING:
        raise ValueError("unsupported pooling rule")
    if type(metadata.get("max_length")) is not int or metadata["max_length"] < 3:
        raise ValueError("max_length must be an integer >= 3")
    descriptions = metadata.get("descriptions")
    if not isinstance(descriptions, list) or len(descriptions) != len(labels) or any(not isinstance(s, str) or not s.strip() for s in descriptions):
        raise ValueError("descriptions must contain one nonempty string per label")
    if metadata.get("description_sha256") != description_digest(descriptions):
        raise ValueError("description_sha256 mismatch")
    return {"embeddings": embeddings.detach().cpu(), "metadata": dict(metadata)}


def load_clinical_prior(path, labels, *, allow_synthetic=False):
    return validate_clinical_prior(torch.load(path, map_location="cpu", weights_only=True),
                                   labels, allow_synthetic=allow_synthetic)


def mean_non_special_tokens(hidden, attention_mask, special_tokens_mask):
    """Mean over content tokens only, rejecting empty/truncated content."""
    keep = attention_mask.bool() & ~special_tokens_mask.bool()
    counts = keep.sum(dim=1, keepdim=True)
    if (counts == 0).any():
        raise ValueError("description has no non-special tokens")
    return (hidden * keep.unsqueeze(-1)).sum(dim=1) / counts.to(hidden.dtype)


def generate_clinical_prior(config, *, model_id=DEFAULT_MODEL_ID, revision=DEFAULT_REVISION,
                            device="cpu", max_length=256, local_files_only=False,
                            cache_dir=None):
    """Load transformers lazily. Fail on missing real weights; never fabricate anchors."""
    from transformers import AutoModel, AutoTokenizer

    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("revision must be a pinned 40-character commit hash")
    if type(max_length) is not int or max_length < 3:
        raise ValueError("max_length must be an integer >= 3")
    labels = config["labels"]
    descriptions = [config["descriptions"][label] for label in labels]
    kwargs = dict(revision=revision, local_files_only=local_files_only, cache_dir=cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
    model = AutoModel.from_pretrained(model_id, **kwargs).to(device)
    model.eval()
    model.requires_grad_(False)
    encoded = tokenizer(descriptions, padding=True, truncation=True, max_length=max_length,
                        return_tensors="pt", return_special_tokens_mask=True)
    special = encoded.pop("special_tokens_mask").to(device)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        hidden = model(**encoded).last_hidden_state
        embeddings = mean_non_special_tokens(hidden, encoded["attention_mask"], special).float().cpu()
    metadata = dict(schema_version=1, labels=list(labels), model_id=model_id, revision=revision,
                    tokenizer_id=model_id, tokenizer_revision=revision, pooling=POOLING,
                    max_length=max_length, descriptions=descriptions,
                    description_source=config["description_source"],
                    description_sha256=description_digest(descriptions),
                    sources=config.get("sources", []),
                    source_config_sha256=description_digest(config),
                    embedding_dim=embeddings.shape[1], synthetic=False,
                    created_utc=datetime.now(timezone.utc).isoformat())
    return validate_clinical_prior({"embeddings": embeddings, "metadata": metadata}, labels)
