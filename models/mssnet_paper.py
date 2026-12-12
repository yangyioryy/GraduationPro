"""Paper-equation MSS-Net reconstruction; see docs/progress/design.md assumptions."""
from __future__ import annotations

import torch
import math
import numbers
from torch import nn
from torch.nn import functional as F


def _positive(name, value):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _heads(dim, num_heads):
    _positive("dim", dim)
    _positive("num_heads", num_heads)
    if dim % num_heads:
        raise ValueError("attention dimension must be divisible by num_heads")


def validate_residual_scale(value):
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) or not 0 < value <= 1):
        raise ValueError("morphology_residual_scale must be finite and in (0,1]")
    return float(value)


class GRN(nn.Module):
    """Global response normalization for channels-last [B, leads, time, C]."""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.eps = eps

    def forward(self, x):
        response = torch.linalg.vector_norm(x, ord=2, dim=(1, 2), keepdim=True)
        normalized = response / (response.mean(dim=-1, keepdim=True) + self.eps)
        return x + self.gamma * (x * normalized) + self.beta


class MorphologyBlock(nn.Module):
    def __init__(self, dim, dropout=0.0, backbone_dropout=0.0, morphology_residual_scale=1.0):
        super().__init__()
        self.morphology_residual_scale = validate_residual_scale(morphology_residual_scale)
        self.depthwise = nn.Conv2d(dim, dim, (1, 31), padding=(0, 15), groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.expand = nn.Linear(dim, 4 * dim)
        self.grn = GRN(4 * dim)
        self.project = nn.Linear(4 * dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.backbone_dropout = nn.Dropout(backbone_dropout)

    def forward(self, x):
        h = self.norm(self.depthwise(x).permute(0, 2, 3, 1))
        h = self.project(self.grn(F.gelu(self.expand(h))))
        residual = self.backbone_dropout(self.dropout(h.permute(0, 3, 1, 2)))
        return x + residual if self.morphology_residual_scale == 1.0 else x + residual * self.morphology_residual_scale


class AdaptiveGatedSpectralInjection(nn.Module):
    """Once-only spectral residual, using normalized mean magnitudes (no window)."""
    def __init__(self, dim):
        super().__init__()
        self.response = nn.Sequential(nn.Linear(dim, max(1, dim // 4)), nn.GELU(),
                                      nn.Linear(max(1, dim // 4), dim))

    def forward(self, x):
        # FFT uses float32 even under mixed precision and preserves odd lengths.
        with torch.autocast(device_type=x.device.type, enabled=False):
            spectrum = torch.fft.rfft(x.float(), dim=-1)
            statistic = spectrum.abs().mean(dim=(2, 3))
            statistic = statistic / (statistic.mean(dim=1, keepdim=True) + 1e-6)
        gamma = self.response(statistic.to(dtype=x.dtype))[:, :, None, None]
        with torch.autocast(device_type=x.device.type, enabled=False):
            residual = torch.fft.irfft(spectrum * gamma.float(), n=x.shape[-1], dim=-1)
        return x + residual.to(dtype=x.dtype)


class DualCrossScaleInteraction(nn.Module):
    """Leadwise cross-attention followed by a token/channel adaptive residual."""
    def __init__(self, dim, num_heads=8, kv_stride=1, dropout=0.0, normalize_output=True,
                 dci_input_norm="none", dci_mode="full"):
        super().__init__()
        _heads(dim, num_heads)
        _positive("kv_stride", kv_stride)
        self.kv_stride = kv_stride
        if dci_input_norm not in ("none", "layernorm"):
            raise ValueError("dci_input_norm must be none or layernorm")
        if dci_mode not in ("full", "bypass"):
            raise ValueError("dci_mode must be full or bypass")
        self.dci_mode = dci_mode
        self.dci_input_norm = dci_input_norm
        self.saliency = nn.Conv2d(2, 1, (1, 7), padding=(0, 3))
        self.attention = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.gate = nn.Sequential(nn.Conv2d(2 * dim, dim, 1), nn.GELU(), nn.Conv2d(dim, dim, 1))
        self.output_norm = nn.LayerNorm(dim, eps=1e-6) if normalize_output else None

    def forward(self, rhythm, morphology, return_diagnostics=False):
        if self.dci_input_norm == "layernorm":
            rhythm, morphology = (
                F.layer_norm(t.permute(0, 2, 3, 1), (t.shape[1],)).permute(0, 3, 1, 2)
                for t in (rhythm, morphology)
            )
        if self.dci_mode == "bypass":
            output = rhythm
            if self.output_norm is not None:
                output = self.output_norm(output.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            if return_diagnostics:
                return output, {"dci_mode": "bypass", "attention_output": None,
                                "alpha": None, "saliency": None}
            return output
        mask = torch.sigmoid(self.saliency(torch.cat((morphology.mean(1, keepdim=True),
                                                       morphology.amax(1, keepdim=True)), dim=1)))
        context = morphology * mask
        if self.kv_stride > 1:
            context = F.avg_pool2d(context, (1, self.kv_stride), ceil_mode=True)
        b, c, leads, time = rhythm.shape
        q = rhythm.permute(0, 2, 3, 1).reshape(b * leads, time, c)
        kv = context.permute(0, 2, 3, 1).reshape(b * leads, context.shape[-1], c)
        h, _ = self.attention(q, kv, kv, need_weights=False)
        h = h.reshape(b, leads, time, c).permute(0, 3, 1, 2)
        alpha = torch.sigmoid(self.gate(torch.cat((rhythm, h), dim=1)))
        output = rhythm + alpha * h
        if self.output_norm is not None:
            output = self.output_norm(output.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        if return_diagnostics:
            return output, {"attention_output": h, "alpha": alpha, "saliency": mask}
        return output


class GatedScaleFusion(nn.Module):
    def __init__(self, dims, out_dim=128, fusion_stride=1, fusion_gate_norm="layernorm",
                 fusion_value_norm="none"):
        super().__init__()
        if fusion_value_norm not in ("none", "layernorm"):
            raise ValueError("fusion_value_norm must be none or layernorm")
        self.fusion_value_norm = fusion_value_norm
        self.diagnostic_sink = None
        if len(dims) != 3:
            raise ValueError("fusion requires exactly three scales")
        _positive("fusion_stride", fusion_stride)
        if fusion_gate_norm not in ("none", "layernorm"):
            raise ValueError("fusion_gate_norm must be none or layernorm")
        self.fusion_gate_norm = fusion_gate_norm
        self.fusion_stride = fusion_stride
        self.projections = nn.ModuleList(nn.Conv2d(dim, out_dim, 1) for dim in dims)
        self.gate = nn.Sequential(nn.Linear(3 * out_dim, out_dim), nn.GELU(), nn.Linear(out_dim, 3))

    def forward(self, features, return_weights=False):
        target_time = features[1].shape[-1]
        aligned = []
        pre_norm_rms = []
        sink = self.diagnostic_sink
        for projection, feature in zip(self.projections, features):
            h = projection(feature)
            if h.shape[-1] != target_time:
                b, c, leads, time = h.shape
                h = F.interpolate(h.reshape(b, c * leads, time), size=target_time,
                                  mode="linear", align_corners=False).reshape(b, c, leads, target_time)
            if self.fusion_stride > 1:
                h = F.avg_pool2d(h, (1, self.fusion_stride), ceil_mode=True)
            if sink is not None:
                pre_norm_rms.append(h.detach().float().square().mean().sqrt())
            if self.fusion_value_norm == "layernorm":
                h = F.layer_norm(h.permute(0, 2, 3, 1), (h.shape[1],)).permute(0, 3, 1, 2)
            aligned.append(h)
        if sink is not None:
            sink({"record_count": features[0].shape[0],
                  "feature_rms": torch.stack([h.detach().float().square().mean().sqrt() for h in features]),
                  "projected_pre_norm_rms": torch.stack(pre_norm_rms),
                  "projected_post_norm_rms": torch.stack([h.detach().float().square().mean().sqrt() for h in aligned])})
        descriptor = torch.cat(aligned, dim=1).mean(dim=(2, 3))
        if self.fusion_gate_norm == "layernorm":
            # Normalize gate descriptors only; preserve projected branch values.
            descriptor = torch.cat([F.layer_norm(h, h.shape[-1:])
                                    for h in descriptor.chunk(3, dim=-1)], dim=-1)
        weights = self.gate(descriptor).softmax(dim=1)
        fused = sum(h * weights[:, i, None, None, None] for i, h in enumerate(aligned))
        return (fused, weights) if return_weights else fused


class PriorGuidedFeatureAggregation(nn.Module):
    def __init__(self, prior_embeddings, dim=128, num_heads=8, dropout=0.0, prior_mode="raw"):
        super().__init__()
        _heads(dim, num_heads)
        if (not isinstance(prior_embeddings, torch.Tensor) or prior_embeddings.ndim != 2
                or min(prior_embeddings.shape) < 1 or not prior_embeddings.is_floating_point()
                or not torch.isfinite(prior_embeddings).all()):
            raise ValueError("prior_embeddings must be a finite nonempty floating [K,E] tensor")
        self.register_buffer("prior_embeddings", prior_embeddings.detach().clone().float(), persistent=True)
        if prior_mode not in ("raw", "centered"):
            raise ValueError("prior_mode must be raw or centered")
        self.prior_mode = prior_mode
        self.effective_prior_embeddings()  # Reject degenerate centered anchors before initialization.
        self.prior_projection = nn.Linear(prior_embeddings.shape[1], dim)
        # Named ECG lead identity; shared temporal encoders alone are equivariant.
        self.lead_embedding = nn.Parameter(torch.empty(1, dim, 12, 1))
        nn.init.trunc_normal_(self.lead_embedding, std=0.02)
        self.attention = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, 1)

    def effective_prior_embeddings(self):
        """Transform frozen raw anchors once per use, retaining their mean row norm."""
        raw = self.prior_embeddings
        if self.prior_mode == "raw":
            return raw
        centered = raw - raw.mean(dim=0, keepdim=True)
        norms = torch.linalg.vector_norm(centered, dim=1, keepdim=True)
        scale = torch.linalg.vector_norm(raw, dim=1).mean()
        tolerance = 1e-6 * scale.clamp_min(1.0)
        if not torch.isfinite(norms).all() or not torch.isfinite(scale) or (norms <= tolerance).any():
            raise ValueError("centered priors contain zero or nearly zero rows")
        return centered / norms * scale

    def forward(self, fused):
        if fused.ndim != 4 or fused.shape[2] != 12:
            raise ValueError("PGFA features must have shape [B,D,12,T]")
        tokens = (fused + self.lead_embedding).flatten(2).transpose(1, 2)
        query = self.prior_projection(self.effective_prior_embeddings()).unsqueeze(0).expand(fused.shape[0], -1, -1)
        h, _ = self.attention(query, tokens, tokens, need_weights=False)
        return self.classifier(self.norm(h + query)).squeeze(-1)


class MSSNetPaper(nn.Module):
    """Raw-logit network with explicit frozen class anchors, independent of file I/O."""
    def __init__(self, nOUT, *, prior_embeddings, base_dim=64, fusion_dim=128,
                 num_heads=8, kv_stride=None, fusion_stride=1, dropout=0.0, revision=2,
                 prior_mode="raw", fusion_gate_norm="layernorm", dci_input_norm="none",
                 backbone_dropout=0.0, dci_mode="full", fusion_value_norm="none",
                 morphology_residual_scale=1.0):
        super().__init__()
        validate_residual_scale(morphology_residual_scale)
        if type(revision) is not int or revision not in (1, 2):
            raise ValueError("paper revision must be 1 or 2")
        self.revision = revision
        if kv_stride is None:
            kv_stride = 8 if revision == 1 else 1
        for name, value in (("nOUT", nOUT), ("base_dim", base_dim), ("fusion_dim", fusion_dim)):
            _positive(name, value)
        _heads(4 * base_dim, num_heads)
        _heads(fusion_dim, num_heads)
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        if not 0 <= backbone_dropout < 1:
            raise ValueError("backbone_dropout must be finite and in [0,1)")
        self.pgfa = PriorGuidedFeatureAggregation(prior_embeddings, fusion_dim, num_heads, dropout, prior_mode)
        if prior_embeddings.shape[0] != nOUT:
            raise ValueError("prior row count must equal nOUT")
        self.stem = nn.Conv2d(1, base_dim, (1, 15), stride=(1, 2), padding=(0, 7))
        self.stages = nn.ModuleList(nn.Sequential(*(MorphologyBlock(d, dropout, backbone_dropout, morphology_residual_scale) for _ in range(2)))
                                    for d in (base_dim, 2 * base_dim, 4 * base_dim))
        self.downsamples = nn.ModuleList(nn.Conv2d(d, 2 * d, (1, 3), stride=(1, 2), padding=(0, 1))
                                         for d in (base_dim, 2 * base_dim))
        self.agsi = AdaptiveGatedSpectralInjection(4 * base_dim)
        self.dci = DualCrossScaleInteraction(4 * base_dim, num_heads, kv_stride, dropout,
                                             normalize_output=revision >= 2,
                                             dci_input_norm=dci_input_norm, dci_mode=dci_mode)
        self.fusion = GatedScaleFusion((base_dim, 4 * base_dim, 4 * base_dim), fusion_dim, fusion_stride, fusion_gate_norm, fusion_value_norm)

    def forward_features(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if x.ndim != 4 or x.shape[1] != 1 or x.shape[2] != 12 or x.shape[3] < 1:
            raise ValueError("input must have shape [B,12,L] or [B,1,12,L] with L>=1")
        f1 = self.stages[0](self.stem(x))
        h = self.stages[1](self.downsamples[0](f1))
        f2 = self.stages[2](self.downsamples[1](h))
        rhythm = self.agsi(f2)
        f3, diagnostics = self.dci(rhythm, f2, return_diagnostics=True)
        fused, weights = self.fusion((f1, f2, f3), return_weights=True)
        return {"F1": f1, "F2": f2, "Frhy": rhythm, "F3": f3, "Vout": fused,
                "scale_weights": weights, **diagnostics}

    def forward(self, x):
        return self.pgfa(self.forward_features(x)["Vout"])
