"""Equation (5): class-summed, batch-mean asymmetric calibrated loss."""
import math
import numbers

import torch
from torch import nn
from torch.nn import functional as F

class PaperClassificationLoss(nn.Module):
    def __init__(self, class_frequencies, tau=1.0, gamma_pos=0.0, gamma_neg=4.0, label_smoothing=0.0):
        super().__init__()
        frequencies = torch.as_tensor(class_frequencies, dtype=torch.float32)
        if frequencies.ndim != 1 or not frequencies.numel() or not torch.isfinite(frequencies).all() or ((frequencies < 0) | (frequencies > 1)).any():
            raise ValueError("class_frequencies must be finite probabilities")
        if not all(torch.isfinite(torch.tensor(v)) for v in (tau, gamma_pos, gamma_neg, label_smoothing)) or tau < 0 or gamma_pos < 0 or gamma_neg < 0 or not 0 <= label_smoothing <= 1:
            raise ValueError("Invalid paper loss parameters")
        self.register_buffer("class_frequencies", frequencies)
        self.tau, self.gamma_pos, self.gamma_neg, self.label_smoothing = tau, gamma_pos, gamma_neg, label_smoothing

    def calibrated_logits(self, logits):
        # Epsilon 1e-8 handles classes absent from eligible training metadata.
        return logits - self.tau * self.class_frequencies.clamp_min(1e-8).log()

    def forward(self, logits, targets):
        z = self.calibrated_logits(logits)
        log_positive, log_negative = F.logsigmoid(z), F.logsigmoid(-z)
        # Log-domain factors avoid singular fractional-power derivatives when
        # sigmoid saturates to exactly zero or one in floating point.
        positive_factor = (self.gamma_pos * log_negative).exp() if self.gamma_pos else torch.ones_like(z)
        negative_factor = (self.gamma_neg * log_positive).exp() if self.gamma_neg else torch.ones_like(z)
        y = targets * (1 - self.label_smoothing) + self.label_smoothing / 2
        return (-(y * positive_factor * log_positive + (1-y) * negative_factor * log_negative)).sum(dim=-1).mean()

    def config(self):
        return dict(name="paper", class_frequencies=self.class_frequencies.cpu().tolist(), tau=self.tau, gamma_pos=self.gamma_pos, gamma_neg=self.gamma_neg, label_smoothing=self.label_smoothing)

def validate_bce_power(power):
    if isinstance(power, bool) or not isinstance(power, numbers.Real) or not math.isfinite(power) or not 0 <= power <= 1:
        raise ValueError("bce_positive_weight_power must be finite and in [0,1]")
    return float(power)


def bce_positive_weights(class_frequencies, power):
    power = validate_bce_power(power)
    frequencies = torch.as_tensor(class_frequencies, dtype=torch.float32)
    if frequencies.ndim != 1 or not frequencies.numel() or not torch.isfinite(frequencies).all() or ((frequencies < 0) | (frequencies > 1)).any():
        raise ValueError("class_frequencies must be a nonempty finite probability vector")
    if power == 0:
        return torch.ones_like(frequencies)
    return ((1 - frequencies) / frequencies.clamp_min(torch.finfo(torch.float32).tiny)).pow(power).clamp(1, 3)


def make_bce_loss_config(class_frequencies=None, power=0):
    power = validate_bce_power(power)
    if power == 0:
        return {"name": "bce"}
    weights = bce_positive_weights(class_frequencies, power)
    return dict(name="bce", bce_positive_weight_power=power, pos_weight=weights.tolist(),
                class_frequencies=torch.as_tensor(class_frequencies, dtype=torch.float32).tolist(),
                frequency_source="ptbxl_eligible_train_folds_1_8", positive_weight_cap=3.0)


_BCE_FIELDS = {"bce_positive_weight_power", "pos_weight", "class_frequencies", "frequency_source", "positive_weight_cap"}


def _bce_config_weights(config):
    if not config:
        return None
    if set(config) != _BCE_FIELDS:
        raise ValueError("BCE config requires exactly all weighted fields (unknown or missing keys)")
    power = validate_bce_power(config["bce_positive_weight_power"])
    expected = bce_positive_weights(config["class_frequencies"], power)
    weights = torch.as_tensor(config["pos_weight"], dtype=torch.float32)
    if weights.shape != expected.shape or not torch.isfinite(weights).all() or ((weights < 1) | (weights > 3)).any():
        raise ValueError("pos_weight must match frequency shape with finite weights in [1,3]")
    if config["frequency_source"] != "ptbxl_eligible_train_folds_1_8" or isinstance(config["positive_weight_cap"], bool) or config["positive_weight_cap"] != 3.0:
        raise ValueError("Unsupported BCE frequency_source or positive_weight_cap")
    if not torch.allclose(weights, expected, rtol=1e-6, atol=1e-7):
        raise ValueError("pos_weight is inconsistent with frequencies and power")
    return weights if power else None


def validate_loss_config(config, num_classes=None):
    """Validate persisted schema without modifying the saved numeric vectors."""
    config = dict(config)
    name = config.pop("name", "bce")
    if name == "bce":
        _bce_config_weights(config)
    elif name == "paper":
        if set(config) & (_BCE_FIELDS - {"class_frequencies"}):
            raise ValueError("BCE weighting fields are invalid for paper loss")
        PaperClassificationLoss(**config)
    else:
        raise ValueError(f"Unknown loss: {name}")
    if num_classes is not None and "class_frequencies" in config and len(config["class_frequencies"]) != num_classes:
        raise ValueError(f"Loss config requires {num_classes} class frequencies")


def restore_checkpoint_loss_options(args, loss_config, num_classes=None):
    validate_loss_config(loss_config, num_classes)
    values = dict(loss=loss_config.get("name", "bce"),
                  bce_positive_weight_power=loss_config.get("bce_positive_weight_power", 0.0))
    for key, value in values.items():
        if key in args._explicit and getattr(args, key) != value:
            raise ValueError(f"Explicit --{key.replace('_', '-')} contradicts checkpoint ({value})")
        setattr(args, key, value)


def build_loss(config):
    validate_loss_config(config)
    config = dict(config)
    name = config.pop("name", "bce")
    if name == "bce":
        weights = _bce_config_weights(config)
        return nn.BCEWithLogitsLoss() if weights is None else nn.BCEWithLogitsLoss(pos_weight=weights)
    if name == "paper":
        return PaperClassificationLoss(**config)
    raise ValueError(f"Unknown loss: {name}")

def prediction_logits(logits, criterion):
    return criterion.calibrated_logits(logits) if isinstance(criterion, PaperClassificationLoss) else logits
