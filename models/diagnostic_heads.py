"""Isolated classifier ablations; these are not production paper architectures.

The author decoder follows the local MSS-Net Query2Label_Head text-prior branch.
Its Conv1d/Linear modules receive MSS_Net._init_weights (truncated normal .02,
zero bias), including attention out_proj. MHA in_proj keeps PyTorch defaults.
"""
from __future__ import annotations

import torch
from torch import nn


def _positive(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _features(x, dim):
    if (not isinstance(x, torch.Tensor) or x.ndim != 4 or x.shape[1] != dim
            or x.shape[2] != 12 or x.shape[0] < 1 or x.shape[3] < 1
            or not x.is_floating_point() or not torch.isfinite(x).all()):
        raise ValueError("features must be finite floating [B,D,12,T] with B,T >= 1")


class ECGPooledHead(nn.Module):
    """A linear ECG-only control after mean pooling over leads and time."""
    def __init__(self, nOUT, dim):
        super().__init__()
        _positive("nOUT", nOUT)
        _positive("dim", dim)
        self.dim = dim
        self.fc = nn.Linear(dim, nOUT)

    def forward(self, x):
        _features(x, self.dim)
        return self.fc(x.mean(dim=(2, 3)))


class ConditionalPositionalEncoding(nn.Module):
    def __init__(self, dim, kernel_size=15):
        super().__init__()
        self.proj = nn.Conv1d(dim, dim, kernel_size=kernel_size,
                              padding=kernel_size // 2, groups=dim)

    def forward(self, x):
        return x + self.proj(x)


class AuthorDecoderHead(nn.Module):
    """Author text-prior decoder with a lead/time flattening input adapter.

    No fallback queries or prior preprocessing: text_anchors stores a detached
    copy of the supplied raw tensor. State keys match the author's head.
    """
    def __init__(self, nOUT, dim, prior_embeddings, num_heads=2, num_layers=2):
        super().__init__()
        for name, value in (("nOUT", nOUT), ("dim", dim), ("num_heads", num_heads),
                            ("num_layers", num_layers)):
            _positive(name, value)
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        if (not isinstance(prior_embeddings, torch.Tensor) or prior_embeddings.ndim != 2
                or prior_embeddings.shape[0] != nOUT or prior_embeddings.shape[1] < 1
                or not prior_embeddings.is_floating_point() or not torch.isfinite(prior_embeddings).all()):
            raise ValueError("prior_embeddings must be finite floating [nOUT,E] with E >= 1")
        self.dim = dim
        self.use_text_prior = True
        self.query_bias = nn.Parameter(torch.zeros(nOUT, dim))
        self.register_buffer("text_anchors", prior_embeddings.detach().clone())
        self.text_proj = nn.Linear(prior_embeddings.shape[1], dim, bias=False)
        self.text_norm = nn.LayerNorm(dim)
        self.decoder = nn.TransformerDecoder(
            decoder_layer=nn.TransformerDecoderLayer(
                d_model=dim, nhead=num_heads, batch_first=True,
                dim_feedforward=dim * 4, dropout=0.1, norm_first=True),
            num_layers=num_layers)
        self.memory_norm = nn.LayerNorm(dim)
        self.norm_final = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(dim, 1)
        self.pos_cpe = ConditionalPositionalEncoding(dim, kernel_size=15)
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        _features(x, self.dim)
        x = self.pos_cpe(x.flatten(2))
        memory = self.memory_norm(x.permute(0, 2, 1))
        tgt = (self.text_norm(self.text_proj(self.text_anchors)) + self.query_bias).unsqueeze(0).expand(x.shape[0], -1, -1)
        out = self.decoder(tgt=tgt, memory=memory)
        return self.fc(self.dropout(self.norm_final(out))).squeeze(-1)
