"""Runtime attention policy, independent of model architecture/checkpoint weights."""
from contextlib import nullcontext

from torch.nn.attention import SDPBackend, sdpa_kernel


def attention_context(backend="auto"):
    """Select SDPA kernels for this scope and restore prior settings on exit.

    MHA evaluation fastpaths may bypass SDPA; this controls the training graph.
    Math attention can require substantially more memory than fused kernels.
    """
    if backend == "auto":
        return nullcontext()
    if backend == "math":
        return sdpa_kernel([SDPBackend.MATH])
    raise ValueError(f"Unknown attention backend: {backend}")
