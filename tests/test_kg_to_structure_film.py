import unittest
import torch
from models.classifier.packed_brics_kg_classifier import KGToStructureFiLM


class KGToStructureFiLMTest(unittest.TestCase):
    def test_identity_then_conditional_formula_and_gradients(self):
        torch.manual_seed(42)
        model = KGToStructureFiLM(8, 6, 10)
        s = torch.randn(2, 3, 8, requires_grad=True)
        k = torch.randn(2, 3, 8, requires_grad=True)
        q = torch.randn(3, 6, requires_grad=True)
        torch.testing.assert_close(model(s, k, q), s, rtol=0, atol=0)
        model(s, k, q).square().sum().backward()
        self.assertGreater(model.conditioner[-1].weight.grad.abs().sum().item(), 0)
        model.zero_grad()
        torch.nn.init.normal_(model.conditioner[-1].weight, std=0.1)
        gamma, beta = model.conditioner(torch.cat([q[None].expand(2,-1,-1), k], -1)).chunk(2,-1)
        out = model(s, k, q)
        torch.testing.assert_close(out, s + gamma*s + beta)
        out.square().sum().backward()
        for x in [s,k,q] + list(model.parameters()):
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
