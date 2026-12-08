import io
import unittest

import torch
from torch import nn

from models.mssnet_paper import (MSSNetPaper, GRN, AdaptiveGatedSpectralInjection,
                                DualCrossScaleInteraction, GatedScaleFusion,
                                PriorGuidedFeatureAggregation)

torch.set_num_threads(1)


class PaperNetworkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)

    def model(self, **kwargs):
        return MSSNetPaper(5, prior_embeddings=torch.randn(5, 12), base_dim=8,
                           fusion_dim=16, num_heads=2, **kwargs)

    def test_shapes_backward_and_odd_lengths(self):
        model = self.model()
        for length in (128, 129, 1):
            x = torch.randn(2, 12, length, requires_grad=True)
            output = model(x)
            self.assertEqual(output.shape, (2, 5))
            self.assertTrue(torch.isfinite(output).all())
            output.square().sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(), 0)
        model.eval()
        x = torch.randn(2, 12, 129)
        self.assertTrue(torch.equal(model(x), model(x.unsqueeze(1))))
        features = model.forward_features(x)
        self.assertEqual(features['F1'].shape, (2, 8, 12, 65))
        self.assertEqual(features['F2'].shape, (2, 32, 12, 17))

    def test_spectral_zero_response_is_identity(self):
        module = AdaptiveGatedSpectralInjection(8)
        nn.init.zeros_(module.response[-1].weight)
        nn.init.zeros_(module.response[-1].bias)
        for length in (16, 17):
            x = torch.randn(2, 8, 12, length, requires_grad=True)
            self.assertTrue(torch.equal(module(x), x))

    def test_grn_competes_over_channels(self):
        module = GRN(3)
        module.gamma.data.fill_(1)
        x = torch.randn(2, 4, 5, 3)
        g = x.norm(p=2, dim=(1, 2), keepdim=True)
        expected = x + x * g / (g.mean(-1, keepdim=True) + module.eps)
        torch.testing.assert_close(module(x), expected)

    def test_dci_equation_zero_h_and_input_dependent_gate(self):
        module = DualCrossScaleInteraction(8, 2, kv_stride=3, normalize_output=False)
        rhythm, morphology = torch.randn(2, 8, 12, 9), torch.randn(2, 8, 12, 9)
        output, diag = module(rhythm, morphology, True)
        torch.testing.assert_close(output, rhythm + diag['alpha'] * diag['attention_output'])
        self.assertTrue(((diag['alpha'] > 0) & (diag['alpha'] < 1)).all())
        _, changed = module(rhythm + 1, morphology, True)
        self.assertFalse(torch.allclose(diag['alpha'], changed['alpha']))
        nn.init.zeros_(module.attention.out_proj.weight)
        nn.init.zeros_(module.attention.out_proj.bias)
        self.assertTrue(torch.equal(module(rhythm, morphology), rhythm))

    def test_fusion_three_sample_scalars(self):
        module = GatedScaleFusion((4, 8, 8), 6, fusion_stride=2)
        inputs = (torch.randn(2, 4, 12, 17), torch.randn(2, 8, 12, 5), torch.randn(2, 8, 12, 5))
        fused, weights = module(inputs, True)
        self.assertEqual(weights.shape, (2, 3))
        self.assertEqual(fused.shape, (2, 6, 12, 3))
        torch.testing.assert_close(weights.sum(1), torch.ones(2))
        # Constant projected scales expose the exact weighted-sum semantics.
        for index, projection in enumerate(module.projections):
            nn.init.zeros_(projection.weight)
            nn.init.constant_(projection.bias, index + 1)
        fused, weights = module(inputs, True)
        expected = (weights * torch.tensor([1., 2., 3.])).sum(1)
        torch.testing.assert_close(fused, expected[:, None, None, None].expand_as(fused))

    def test_prior_residual_frozen_anchors_and_projection_gradients(self):
        anchors = torch.randn(5, 12, requires_grad=True)
        module = PriorGuidedFeatureAggregation(anchors, 16, 2)
        self.assertFalse(module.prior_embeddings.requires_grad)
        self.assertNotIn('prior_embeddings', dict(module.named_parameters()))
        fused = torch.randn(2, 16, 12, 8)
        output = module(fused)
        memory = (fused + module.lead_embedding).flatten(2).transpose(1, 2)
        query = module.prior_projection(module.prior_embeddings).unsqueeze(0).expand(2, -1, -1)
        attended, _ = module.attention(query, memory, memory, need_weights=False)
        expected = module.classifier(module.norm(attended + query)).squeeze(-1)
        torch.testing.assert_close(output, expected)
        self.assertFalse(torch.allclose(output[:, 0], output[:, 1]))
        output.square().sum().backward()
        self.assertIsNone(anchors.grad)
        self.assertGreater(module.prior_projection.weight.grad.abs().sum().item(), 0)
        nn.init.zeros_(module.attention.out_proj.weight)
        nn.init.zeros_(module.attention.out_proj.bias)
        expected = module.classifier(module.norm(module.prior_projection(module.prior_embeddings))).squeeze(-1)
        torch.testing.assert_close(module(fused), expected.expand(2, -1))

    def test_named_lead_identity_changes_attention_prediction(self):
        module = PriorGuidedFeatureAggregation(torch.tensor([[1., 0., 0., 0.]]), 4, 1).eval()
        with torch.no_grad():
            module.prior_projection.weight.copy_(torch.eye(4))
            module.prior_projection.bias.zero_()
            module.attention.in_proj_weight.copy_(torch.eye(4).repeat(3, 1))
            module.attention.in_proj_bias.zero_()
            module.attention.out_proj.weight.copy_(torch.eye(4))
            module.attention.out_proj.bias.zero_()
            module.lead_embedding.zero_()
            module.lead_embedding[0, 0, 0, 0] = 2.
            module.classifier.weight.copy_(torch.tensor([[0., 1., 0., 0.]]))
            module.classifier.bias.zero_()
        features = torch.zeros(1, 4, 12, 2)
        features[0, 1, 0, :] = 3.
        features[0, 1, 1, :] = -1.
        permutation = [1, 0] + list(range(2, 12))
        swapped = features[:, :, permutation, :]
        self.assertGreater((module(features) - module(swapped)).abs().item(), 0.1)
        # Removing identity restores set-permutation invariance as a control.
        with torch.no_grad():
            module.lead_embedding.zero_()
        torch.testing.assert_close(module(features), module(swapped))
        with self.assertRaises(ValueError):
            module(torch.zeros(1, 4, 11, 2))

    def test_checkpoint_roundtrip(self):
        model = self.model().eval()
        x = torch.randn(2, 12, 129)
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        state = torch.load(stream, weights_only=True)
        self.assertIn('pgfa.prior_embeddings', state)
        self.assertIn('pgfa.lead_embedding', state)
        restored = self.model().eval()
        restored.load_state_dict(state, strict=True)
        torch.testing.assert_close(restored.pgfa.lead_embedding, model.pgfa.lead_embedding, rtol=0, atol=0)
        torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)

    def test_invalid_configuration_and_inputs(self):
        for anchors in (torch.ones(4, 12), torch.full((5, 12), float('nan')), torch.ones(5), torch.ones(5, 0)):
            with self.assertRaises(ValueError):
                MSSNetPaper(5, prior_embeddings=anchors, base_dim=8, fusion_dim=16, num_heads=2)
        for config in ({'base_dim': 0}, {'num_heads': 3}, {'kv_stride': 0}, {'fusion_stride': 0}, {'dropout': 1}):
            with self.assertRaises(ValueError):
                defaults = dict(base_dim=8, fusion_dim=16, num_heads=2)
                defaults.update(config)
                MSSNetPaper(5, prior_embeddings=torch.randn(5, 12), **defaults)
        model = self.model()
        for shape in ((2, 11, 32), (2, 2, 12, 32), (2, 12, 0), (2, 12)):
            with self.assertRaises(ValueError):
                model(torch.randn(shape))


if __name__ == '__main__':
    unittest.main()
