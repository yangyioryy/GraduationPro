"""Strict architecture reconstruction, including self-contained clinical priors."""
from .MSS_net import MSS_net
from utils.clinical_prior import validate_clinical_prior

PAPER_DEFAULTS = dict(base_dim=64, fusion_dim=128, num_heads=8, kv_stride=8, fusion_stride=1, dropout=0.0)

def build_model(model_name, *, labels, model_config, prior_payload=None):
    config = dict(model_config)
    if model_name == "legacy":
        if set(config) - {"base_dim"}:
            raise ValueError("Unknown legacy architecture settings")
        config = {"base_dim": 64, **config}
        model = MSS_net(nOUT=len(labels), **config)
    elif model_name == "paper":
        from .mssnet_paper import MSSNetPaper
        prior = validate_clinical_prior(prior_payload, labels)
        if set(config) - set(PAPER_DEFAULTS):
            raise ValueError("Unknown paper architecture settings")
        config = {**PAPER_DEFAULTS, **config}
        model = MSSNetPaper(nOUT=len(labels), prior_embeddings=prior["embeddings"], **config)
        model.prior_metadata = prior["metadata"]
    else:
        raise ValueError(f"Unknown model: {model_name}")
    model.model_name, model.model_config = model_name, config
    return model

def checkpoint_architecture(checkpoint):
    if checkpoint.get("checkpoint_version", 1) not in (1, 2, 3):
        raise ValueError("Unsupported checkpoint format version")
    state = checkpoint.get("model", {})
    name = checkpoint.get("model_name")
    if name is None:
        if not any(k.startswith("inconv.") for k in state) or not any(k.startswith("q2l_head.") for k in state):
            raise ValueError("Unrecognized checkpoint architecture")
        name = "legacy"
    if name not in {"legacy", "paper"}:
        raise ValueError(f"Unknown checkpoint model: {name}")
    config = checkpoint.get("model_config")
    if config is None:
        if name == "paper":
            raise ValueError("Paper checkpoint requires complete model_config")
        config = {"base_dim": int(state["inconv.0.weight"].shape[0])}
    if name == "paper" and set(config) != set(PAPER_DEFAULTS):
        raise ValueError("Paper checkpoint requires complete architecture settings")
    return name, config

def build_model_from_checkpoint(checkpoint, *, labels):
    if checkpoint.get("labels") != list(labels):
        raise ValueError("Checkpoint label order does not match configured labels")
    name, config = checkpoint_architecture(checkpoint)
    prior = None
    if name == "paper":
        prior = {"embeddings": checkpoint["model"]["pgfa.prior_embeddings"].cpu(), "metadata": checkpoint.get("prior_metadata")}
    model = build_model(name, labels=labels, model_config=config, prior_payload=prior)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model
