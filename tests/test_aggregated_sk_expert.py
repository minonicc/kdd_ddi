import unittest
import torch
from models.classifier.packed_brics_kg_classifier import AggregatedSKEvidenceExpert, DirectSKEvidenceExpert

class AggregatedSKTest(unittest.TestCase):
    def test_direct_joint_formula_and_gradients(self):
        m=DirectSKEvidenceExpert(8,6,10,0.0)
        s=torch.randn(2,3,8,requires_grad=True);k=torch.randn(2,3,8,requires_grad=True);q=torch.randn(3,6,requires_grad=True)
        out=m(s,k,q)
        expected=m.network(torch.cat([q[None].expand(2,-1,-1),s,k],-1))
        torch.testing.assert_close(out,expected)
        (out*torch.randn_like(out)).sum().backward()
        for p in [s,k,q]+list(m.parameters()):
            self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all())

    def test_formula_and_gradients(self):
        torch.manual_seed(42)
        m=AggregatedSKEvidenceExpert(8,6,10,0.0)
        s=torch.randn(2,3,8,requires_grad=True);k=torch.randn(2,3,8,requires_grad=True);q=torch.randn(3,6,requires_grad=True)
        out=m(s,k,q)
        joint=m.fusion(torch.cat([s,k,s*k,torch.abs(s-k)],-1))
        expected=m.event_expert(q,joint)
        torch.testing.assert_close(out,expected)
        out.square().sum().backward()
        for p in [s,k,q]+list(m.parameters()):
            self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all())

    def test_shapes(self):
        m=AggregatedSKEvidenceExpert(8,6)
        with self.assertRaises(ValueError):m(torch.randn(2,3,8),torch.randn(2,2,8),torch.randn(3,6))

if __name__=='__main__':unittest.main()
