"""Regression checks for explicitly represented paper mechanisms."""
import torch

from models.mssnet_paper import MSSNetPaper
from options import build_parser


def test_paper_preset_keeps_optimizer_and_activates_stated_mechanisms():
    args = build_parser().parse_args(["--preset", "paper", "--batch-size", "8"])
    assert (args.optimizer, args.learning_rate, args.weight_decay) == ("adam", .001, 0.)
    assert args.batch_size == 8
    assert args.kv_stride == 1
    assert args.label_smoothing > 0


def test_default_paper_dci_uses_full_context_and_normalizes_residual():
    torch.manual_seed(123)
    model = MSSNetPaper(5, prior_embeddings=torch.randn(5, 12),
                        base_dim=8, fusion_dim=16, num_heads=2).eval()
    context_lengths = []
    handle = model.dci.attention.register_forward_pre_hook(
        lambda module, inputs: context_lengths.append(inputs[1].shape[1]))
    with torch.no_grad():
        features = model.forward_features(torch.randn(2, 12, 129))
    handle.remove()
    assert context_lengths == [features["F2"].shape[-1]]
    # Figure 2 puts NORM after the residual; channel LayerNorm is our stated choice.
    torch.testing.assert_close(features["F3"].mean(dim=1),
                               torch.zeros_like(features["F3"][:, 0]), atol=1e-5, rtol=0)
