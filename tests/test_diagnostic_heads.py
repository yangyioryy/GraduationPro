"""Checks for isolated heads; no production architecture changes."""
import pytest
import torch

from models.diagnostic_heads import AuthorDecoderHead, ECGPooledHead


torch.set_num_threads(1)


@pytest.mark.parametrize("kind", ["pooled", "author"])
def test_shapes_gradients_determinism_and_roundtrip(kind):
    torch.manual_seed(23)
    priors = torch.randn(5, 6, requires_grad=True)
    original = priors.detach().clone()
    def make():
        return ECGPooledHead(5, 8) if kind == "pooled" else AuthorDecoderHead(5, 8, priors)
    head = make().eval()
    features = torch.randn(2, 8, 12, 7, requires_grad=True)
    output = head(features)
    assert output.shape == (2, 5)
    assert torch.isfinite(output).all()
    torch.testing.assert_close(head(features), output, rtol=0, atol=0)
    assert not torch.allclose(output, head(torch.zeros_like(features)))
    output.square().sum().backward()
    assert torch.isfinite(features.grad).all() and features.grad.abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in head.parameters())
    clone = make().eval()
    clone.load_state_dict(head.state_dict(), strict=True)
    torch.testing.assert_close(clone(features), output, rtol=0, atol=0)
    torch.testing.assert_close(priors, original, rtol=0, atol=0)
    assert priors.grad is None
    if kind == "author":
        assert not head.text_anchors.requires_grad
        assert "text_anchors" in dict(head.named_buffers())
        assert not any("label_embed" in key for key in head.state_dict())
        torch.testing.assert_close(head.text_anchors, original, rtol=0, atol=0)
        torch.testing.assert_close(clone.text_anchors, original, rtol=0, atol=0)


def test_pooled_head_exact_spatial_mean():
    head = ECGPooledHead(5, 8)
    x = torch.randn(2, 8, 12, 3)
    torch.testing.assert_close(head(x), torch.nn.functional.linear(x.mean((2, 3)), head.fc.weight, head.fc.bias))


def test_author_structure_initialization_and_forward_formula():
    head = AuthorDecoderHead(5, 8, torch.randn(5, 6)).eval()
    assert head.text_proj.bias is None
    assert len(head.decoder.layers) == 2
    assert head.dropout.p == .5
    assert head.pos_cpe.proj.kernel_size == (15,)
    assert head.pos_cpe.proj.groups == 8
    for layer in head.decoder.layers:
        assert layer.norm_first
        assert layer.linear1.out_features == 32
        assert layer.dropout.p == .1
    for module in head.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)) and module.bias is not None:
            assert torch.count_nonzero(module.bias) == 0
    x = torch.randn(2, 8, 12, 7)
    flat = x.flatten(2)
    memory = head.memory_norm((flat + head.pos_cpe.proj(flat)).transpose(1, 2))
    query = (head.text_norm(head.text_proj(head.text_anchors)) + head.query_bias).unsqueeze(0).expand(2, -1, -1)
    expected = head.fc(head.norm_final(head.decoder(query, memory))).squeeze(-1)
    torch.testing.assert_close(head(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("kwargs", [{"dim": 0}, {"nOUT": 0}, {"num_heads": 3}, {"num_layers": 0},
                                     {"prior_embeddings": torch.randn(4, 6)},
                                     {"prior_embeddings": torch.full((5, 6), float("nan"))}])
def test_author_rejects_invalid_configuration(kwargs):
    args = dict(nOUT=5, dim=8, prior_embeddings=torch.randn(5, 6))
    args.update(kwargs)
    with pytest.raises(ValueError):
        AuthorDecoderHead(**args)


@pytest.mark.parametrize("shape", [(2, 8, 7), (2, 7, 12, 4), (2, 8, 11, 4), (2, 8, 12, 0)])
def test_heads_reject_invalid_features(shape):
    for head in (ECGPooledHead(5, 8), AuthorDecoderHead(5, 8, torch.randn(5, 6))):
        with pytest.raises(ValueError, match="features"):
            head(torch.randn(shape))


def test_heads_reject_nonfinite_features():
    for head in (ECGPooledHead(5, 8), AuthorDecoderHead(5, 8, torch.randn(5, 6))):
        with pytest.raises(ValueError, match="finite"):
            head(torch.full((2, 8, 12, 3), float("inf")))
