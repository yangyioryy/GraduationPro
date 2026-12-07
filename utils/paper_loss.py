"""Equation (5): class-summed, batch-mean asymmetric calibrated loss."""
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

def build_loss(config):
    config = dict(config)
    name = config.pop("name", "bce")
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "paper":
        return PaperClassificationLoss(**config)
    raise ValueError(f"Unknown loss: {name}")

def prediction_logits(logits, criterion):
    return criterion.calibrated_logits(logits) if isinstance(criterion, PaperClassificationLoss) else logits
