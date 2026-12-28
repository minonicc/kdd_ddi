import unittest

import torch

from models.classifier.brics_ddie_classifier import (
    DDIEFragmentReasoner,
    DDIEReadout,
    StructureToEventSemantic,
)
from models.left.graph.brics_fragment_graph import EncodedPair, smiles_to_brics_graph


class BricsGraphTest(unittest.TestCase):
    def test_brics_keeps_fragment_membership_and_cut_edges(self):
        graph = smiles_to_brics_graph("CCOC(=O)NCC")
        self.assertEqual(graph.atom_features.size(1), 7)
        self.assertEqual(graph.bond_features.size(1), 4)
        self.assertEqual(graph.atom_to_fragment.size(0), graph.num_atoms)
        self.assertGreaterEqual(graph.num_fragments, 2)
        self.assertEqual(graph.fragment_edge_index.size(1) % 2, 0)
        self.assertEqual(graph.fragment_edge_features.size(1), 3)

    def _pair(self):
        hidden = 16
        return EncodedPair(
            h0=torch.randn(7, hidden, requires_grad=True),
            side=torch.tensor([0, 0, 0, 1, 1, 1, 1]),
            intra_edge_index=torch.tensor([[0, 1, 3, 4, 5, 6], [1, 0, 4, 3, 6, 5]]),
            intra_edge_features=torch.tensor(
                [[0, 1, 2], [0, 2, 1], [1, 3, 4], [1, 4, 3], [0, 5, 6], [0, 6, 5]]
            ),
            atom_a=torch.randn(5, hidden),
            atom_b=torch.randn(6, hidden),
            global_pair=torch.randn(32),
            num_a=3,
            num_b=4,
        )

    def test_all_graph_and_readout_ablations_have_gradients(self):
        event = torch.randn(5, 32)
        for guided in [False, True]:
            for attentive in [False, True]:
                pair = self._pair()
                reasoner = DDIEFragmentReasoner(
                    hidden_dim=16,
                    event_dim=32,
                    num_layers=2,
                    topk_per_drug=2,
                    attention_dim=8,
                )
                nodes, relevance = reasoner(pair, event, query_guided=guided)
                if attentive:
                    representation = DDIEReadout(16, 32)(nodes, event)
                elif nodes.dim() == 3:
                    representation = nodes.mean(1)
                else:
                    representation = nodes.mean(0, keepdim=True).expand(event.size(0), -1)
                self.assertEqual(tuple(representation.shape), (5, 16))
                if guided:
                    self.assertEqual(tuple(relevance.shape), (5, 7))
                else:
                    self.assertIsNone(relevance)
                representation.sum().backward()
                self.assertIsNotNone(pair.h0.grad)

    def test_guided_intra_and_semantic_attention(self):
        pair = self._pair()
        event = torch.randn(5, 32)
        reasoner = DDIEFragmentReasoner(
            hidden_dim=16,
            event_dim=32,
            num_layers=2,
            topk_per_drug=2,
            attention_dim=8,
        )
        nodes, _ = reasoner(pair, event, query_guided=True, guide_intra=True)
        self.assertEqual(tuple(nodes.shape), (5, 7, 16))
        conditioned = StructureToEventSemantic(16, 32)(
            [torch.randn(4, 16), torch.randn(7, 16)],
            torch.randn(5, 9, 32),
        )
        self.assertEqual(tuple(conditioned.shape), (2, 5, 32))


if __name__ == "__main__":
    unittest.main()

