"""Frozen prior transformation invariants, independent of training outcomes."""
import pytest
import torch

from models.mssnet_paper import PriorGuidedFeatureAggregation


def test_centered_prior_formula_scale_frozen_and_rng_preservation():
    anchors = torch.tensor([[4., 1., 2.], [2., 3., 1.], [1., 2., 5.]], requires_grad=True)
    original = anchors.detach().clone()
    torch.manual_seed(17)
    raw = PriorGuidedFeatureAggregation(anchors, dim=8, num_heads=2)
    raw_rng = torch.get_rng_state()
    torch.manual_seed(17)
    centered = PriorGuidedFeatureAggregation(anchors, dim=8, num_heads=2, prior_mode="centered")
    assert torch.equal(raw_rng, torch.get_rng_state())
    assert set(raw.state_dict()) == set(centered.state_dict())
    for key, value in raw.state_dict().items():
        torch.testing.assert_close(value, centered.state_dict()[key], rtol=0, atol=0)
    assert raw.effective_prior_embeddings() is raw.prior_embeddings
    offsets = original - original.mean(0, keepdim=True)
    scale = original.norm(dim=1).mean()
    expected = offsets / offsets.norm(dim=1, keepdim=True) * scale
    effective = centered.effective_prior_embeddings()
    torch.testing.assert_close(effective, expected, rtol=0, atol=0)
    torch.testing.assert_close(effective.norm(dim=1), scale.expand(3))
    assert not effective.requires_grad
    assert not centered.prior_embeddings.requires_grad
    torch.testing.assert_close(anchors, original, rtol=0, atol=0)
    x = torch.randn(2, 8, 12, 5)
    raw.eval()
    centered.eval()
    assert not torch.allclose(raw(x), centered(x))
    torch.testing.assert_close(centered(x), centered(x), rtol=0, atol=0)
    centered(x).sum().backward()
    assert anchors.grad is None
    assert centered.prior_projection.weight.grad is not None


@pytest.mark.parametrize("anchors", [torch.ones(3, 4), torch.tensor([[1., 1.], [1., 1.], [1. + 1e-7, 1.]])])
def test_degenerate_centered_prior_rejected(anchors):
    with pytest.raises(ValueError, match="zero or nearly zero"):
        PriorGuidedFeatureAggregation(anchors, dim=8, num_heads=2, prior_mode="centered")


def test_unknown_prior_mode_rejected():
    with pytest.raises(ValueError, match="prior_mode"):
        PriorGuidedFeatureAggregation(torch.randn(3, 4), dim=8, num_heads=2, prior_mode="invalid")
