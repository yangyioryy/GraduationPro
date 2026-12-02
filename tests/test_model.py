import torch

from models import MSS_net


def test_mssnet_forward_backward_and_checkpoint_roundtrip(tmp_path):
    model = MSS_net(nOUT=5, base_dim=8)
    inputs = torch.randn(1, 12, 256)
    logits = model(inputs)
    assert logits.shape == (1, 5)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert any(parameter.grad is not None for parameter in model.parameters())

    checkpoint = tmp_path / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    restored = MSS_net(nOUT=5, base_dim=8)
    restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    restored.eval()
    with torch.no_grad():
        assert restored(inputs).shape == (1, 5)
