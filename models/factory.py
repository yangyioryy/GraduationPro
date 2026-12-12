"""Strict architecture reconstruction, including self-contained clinical priors."""
from .MSS_net import MSS_net
from utils.clinical_prior import validate_clinical_prior

PAPER_DEFAULTS = dict(base_dim=64, fusion_dim=128, num_heads=8, kv_stride=1, fusion_stride=1, dropout=0.0, revision=2, prior_mode="raw", fusion_gate_norm="layernorm", dci_input_norm="none", backbone_dropout=0.0, dci_mode="full", fusion_value_norm="none", morphology_residual_scale=1.0)


def _paper_config(config):
    if set(config) - set(PAPER_DEFAULTS):
        raise ValueError("Unknown paper architecture settings")
    revision = config.get("revision", 2)
    if type(revision) is not int or revision not in (1, 2):
        raise ValueError("paper revision must be 1 or 2")
    if config.get("prior_mode", "raw") not in ("raw", "centered"):
        raise ValueError("prior_mode must be raw or centered")
    if config.get("fusion_gate_norm", "layernorm") not in ("none", "layernorm"):
        raise ValueError("fusion_gate_norm must be none or layernorm")
    if config.get("dci_input_norm", "none") not in ("none", "layernorm"):
        raise ValueError("dci_input_norm must be none or layernorm")
    if not 0 <= config.get("backbone_dropout", 0.0) < 1:
        raise ValueError("backbone_dropout must be finite and in [0,1)")
    if config.get("dci_mode", "full") not in ("full", "bypass"):
        raise ValueError("dci_mode must be full or bypass")
    from .mssnet_paper import validate_residual_scale
    validate_residual_scale(config.get("morphology_residual_scale", 1.0))
    if config.get("fusion_value_norm", "none") not in ("none", "layernorm"):
        raise ValueError("fusion_value_norm must be none or layernorm")
    return {**PAPER_DEFAULTS, "kv_stride": 8 if revision == 1 else 1, **config}

def build_model(model_name, *, labels, model_config, prior_payload=None):
    config = dict(model_config)
    if model_name == "legacy":
        if set(config) - {"base_dim"}:
            raise ValueError("Unknown legacy architecture settings")
        config = {"base_dim": 64, **config}
        model = MSS_net(nOUT=len(labels), **config)
    elif model_name == "resnet1d18":
        from .resnet1d import ResNet1D18
        if set(config) - {"base_dim"}:
            raise ValueError("Unknown resnet1d18 architecture settings")
        config = {"base_dim": 64, **config}
        model = ResNet1D18(nOUT=len(labels), **config)
    elif model_name == "paper":
        from .mssnet_paper import MSSNetPaper
        prior = validate_clinical_prior(prior_payload, labels)
        config = _paper_config(config)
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
    if name not in {"legacy", "paper", "resnet1d18"}:
        raise ValueError(f"Unknown checkpoint model: {name}")
    config = checkpoint.get("model_config")
    if config is None:
        if name in {"paper", "resnet1d18"}:
            raise ValueError(f"{name} checkpoint requires complete model_config")
        config = {"base_dim": int(state["inconv.0.weight"].shape[0])}
    if name == "resnet1d18":
        if set(config) != {"base_dim"} or type(config["base_dim"]) is not int or config["base_dim"] <= 0:
            raise ValueError("Invalid resnet1d18 architecture settings")
    if name == "paper":
        config = dict(config)
        # Pre-revision checkpoints used the original unnormalized forward path.
        config.setdefault("revision", 1)
        config.setdefault("prior_mode", "raw")
        # Every checkpoint predating this field used unnormalized descriptors.
        config.setdefault("fusion_gate_norm", "none")
        config.setdefault("dci_input_norm", "none")
        config.setdefault("backbone_dropout", 0.0)
        config.setdefault("dci_mode", "full")
        config.setdefault("fusion_value_norm", "none")
        config.setdefault("morphology_residual_scale", 1.0)
        if set(config) != set(PAPER_DEFAULTS):
            raise ValueError("Paper checkpoint requires complete architecture settings")
        config = _paper_config(config)
        has_norm = any(k.startswith("dci.output_norm.") for k in state)
        if has_norm != (config["revision"] == 2):
            raise ValueError("Paper revision contradicts checkpoint normalization state")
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
