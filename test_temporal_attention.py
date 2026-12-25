"""Run with: python -m unittest -v test_temporal_attention.py"""

import unittest
import torch

from temporal_attention import TemporalWindowAttention, StaticTemporalWeights
from temporal_robustness import (
    channel_std_from_train, add_window_noise, zero_window, shuffle_attention_weights
)


class TestModules(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.x = torch.randn(5, 17, 250)

    def test_identity_at_initialization(self):
        for module in (TemporalWindowAttention(), StaticTemporalWeights()):
            result, weights = module(self.x, return_weights=True)
            self.assertEqual(result.shape, self.x.shape)
            self.assertEqual(weights.shape, (5, 4))
            self.assertTrue(torch.allclose(result, self.x, atol=1e-6))
            self.assertTrue(torch.allclose(weights.sum(1), torch.full((5,), 4.0)))
            self.assertTrue((weights > 0).all().item())

    def test_differentiable(self):
        for module in (TemporalWindowAttention(), StaticTemporalWeights()):
            result = module(self.x)
            result.square().mean().backward()
            grads = [p.grad for p in module.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))

    def test_sample_independence(self):
        module = TemporalWindowAttention()
        with torch.no_grad():
            module.score[-1].weight.fill_(0.1)  # nonuniform scores after 'training'
        changed = self.x.clone()
        changed[0] *= 3
        _, w1 = module(self.x, return_weights=True)
        _, w2 = module(changed, return_weights=True)
        self.assertTrue(torch.allclose(w1[1:], w2[1:]))
        self.assertFalse(torch.allclose(w1[0], w2[0]))

    def test_noise_and_ablation(self):
        channel_std = channel_std_from_train(self.x)
        corrupted = add_window_noise(self.x, 2, 1.0, channel_std, torch.Generator().manual_seed(7))
        chunks_original = torch.tensor_split(self.x, 4, dim=-1)
        chunks_noisy = torch.tensor_split(corrupted, 4, dim=-1)
        for i in [0, 1, 3]:
            self.assertTrue(torch.equal(chunks_original[i], chunks_noisy[i]))
        self.assertFalse(torch.equal(chunks_original[2], chunks_noisy[2]))
        masked = zero_window(self.x, 2)
        self.assertTrue((torch.tensor_split(masked, 4, dim=-1)[2] == 0).all())

    def test_weight_shuffle_interface(self):
        module = TemporalWindowAttention()
        _, weights = module(self.x, return_weights=True)
        y = shuffle_attention_weights(self.x, weights, torch.tensor([1, 2, 3, 4, 0]))
        self.assertEqual(y.shape, self.x.shape)


if __name__ == '__main__':
    unittest.main()
