import unittest
from types import SimpleNamespace
import torch
from torch import nn
from models.classifier.layerwise_edge_routing import LayerwiseEdgeRouter
from models.classifier.packed_brics_kg_classifier import PackedStaticKGReasoner
from models.classifier.optimized_packed_brics_classifier import OptimizedPackedDDIEFragmentReasoner


class LayerwiseRoutingTest(unittest.TestCase):
    def check_gradients(self, reasoner):
        for router in [reasoner, reasoner.layerwise_routers[0]]:
            parts = [router.static_target, router.static_source, router.static_relation] if router is reasoner else [router.target,router.source,router.relation]
            for part in parts:
                self.assertIsNotNone(part.weight.grad)
                self.assertTrue(torch.isfinite(part.weight.grad).all())
                self.assertGreater(part.weight.grad.abs().sum().item(), 0)

    def test_kg_recomputes_on_updated_nodes_and_both_layers_learn(self):
        torch.manual_seed(42)
        r=PackedStaticKGReasoner(8,5,2,4,0.)
        h=torch.randn(4,8,requires_grad=True)
        g=SimpleNamespace(edge_index=torch.tensor([[0,1,2,3],[1,2,3,0]]),edge_relations=torch.tensor([1,2,3,1]))
        baseline=r(h,g)
        router=LayerwiseEdgeRouter(r)
        self.assertNotEqual(router.target.weight.data_ptr(),r.static_target.weight.data_ptr())
        rel=r.relation_embedding(g.edge_relations)
        alpha=r._static_alpha(h,g.edge_index,rel)
        torch.testing.assert_close(router(h,g.edge_index,rel),alpha)
        expected_h1=r.layers[0].finish(h,r._aggregate(h,g.edge_index,rel,alpha,r.layers[0]))
        captured=[]
        router.register_forward_pre_hook(lambda m,args:captured.append(args[0]))
        r.layerwise_routers=nn.ModuleList([router])
        out=r(h,g)
        torch.testing.assert_close(captured[0],expected_h1)
        self.assertFalse(torch.allclose(out,baseline))
        (out*torch.randn_like(out)).sum().backward()
        self.check_gradients(r)

    def test_fragment_intra_and_cross_recompute_and_learn(self):
        torch.manual_seed(43)
        r=OptimizedPackedDDIEFragmentReasoner(hidden_dim=8,event_dim=12,num_layers=2,attention_dim=4,dropout=0.)
        p=SimpleNamespace(h0=torch.randn(4,8,requires_grad=True),batch_size=1,
            pair_ptr=torch.tensor([0,4]),num_a=torch.tensor([2]),num_b=torch.tensor([2]),
            intra_edge_index=torch.tensor([[0,1,2,3],[1,0,3,2]]),intra_edge_features=torch.tensor([[0,1,2],[0,2,1],[1,3,4],[1,4,3]]))
        baseline=r.forward_unguided(p)
        r.layerwise_routers=nn.ModuleList([LayerwiseEdgeRouter(r)])
        captured=[]
        r.layerwise_routers[0].register_forward_pre_hook(lambda m,args:captured.append(args[0]))
        out=r.forward_unguided(p)
        self.assertEqual(len(captured),2)  # intra and cross independently normalized
        self.assertIs(captured[0],captured[1])
        self.assertFalse(torch.allclose(captured[0],p.h0))
        self.assertFalse(torch.allclose(out,baseline))
        (out*torch.randn_like(out)).sum().backward()
        self.check_gradients(r)


if __name__=='__main__':unittest.main()
