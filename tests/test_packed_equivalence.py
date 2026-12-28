import unittest

import torch

from models.classifier.brics_ddie_classifier import DDIEFragmentReasoner, DDIEReadout
from models.classifier.packed_brics_ddie_classifier import (
    PackedDDIEFragmentReasoner,
    PackedDDIEReadout,
)
from models.left.graph.brics_fragment_graph import EncodedPair
from models.left.graph.brics_packed import PackedPairs


def make_pair(num_a, num_b, hidden, seed):
    generator = torch.Generator().manual_seed(seed)
    edges = []
    features = []
    for start, count in [(0, num_a), (num_a, num_b)]:
        for index in range(count - 1):
            source, target = start + index, start + index + 1
            edges.extend([(source, target), (target, source)])
            features.extend([[0, 1, 2], [0, 2, 1]])
    return EncodedPair(
        h0=torch.randn(num_a + num_b, hidden, generator=generator),
        side=torch.cat([torch.zeros(num_a), torch.ones(num_b)]).long(),
        intra_edge_index=torch.tensor(edges).t().long(),
        intra_edge_features=torch.tensor(features).long(),
        atom_a=torch.randn(4, hidden, generator=generator),
        atom_b=torch.randn(5, hidden, generator=generator),
        global_pair=torch.randn(hidden * 2, generator=generator),
        num_a=num_a,
        num_b=num_b,
    )


def pack_pairs(pairs):
    hidden = pairs[0].h0.size(-1)
    max_a = max(pair.num_a for pair in pairs)
    max_b = max(pair.num_b for pair in pairs)
    ptr = [0]
    edges, features, node_pair = [], [], []
    index_a = torch.zeros(len(pairs), max_a, dtype=torch.long)
    index_b = torch.zeros(len(pairs), max_b, dtype=torch.long)
    mask_a = torch.zeros_like(index_a, dtype=torch.bool)
    mask_b = torch.zeros_like(index_b, dtype=torch.bool)
    offset = 0
    for batch_index, pair in enumerate(pairs):
        count = pair.h0.size(0)
        edges.append(pair.intra_edge_index + offset)
        features.append(pair.intra_edge_features)
        node_pair.append(torch.full((count,), batch_index, dtype=torch.long))
        index_a[batch_index, : pair.num_a] = torch.arange(offset, offset + pair.num_a)
        index_b[batch_index, : pair.num_b] = torch.arange(
            offset + pair.num_a, offset + count
        )
        mask_a[batch_index, : pair.num_a] = True
        mask_b[batch_index, : pair.num_b] = True
        offset += count
        ptr.append(offset)
    return PackedPairs(
        h0=torch.cat([pair.h0 for pair in pairs]),
        node_pair=torch.cat(node_pair),
        node_side=torch.cat([pair.side for pair in pairs]),
        pair_ptr=torch.tensor(ptr),
        num_a=torch.tensor([pair.num_a for pair in pairs]),
        num_b=torch.tensor([pair.num_b for pair in pairs]),
        intra_edge_index=torch.cat(edges, dim=1),
        intra_edge_features=torch.cat(features),
        side_a_index=index_a,
        side_a_mask=mask_a,
        side_b_index=index_b,
        side_b_mask=mask_b,
        atom_a=[pair.atom_a for pair in pairs],
        atom_b=[pair.atom_b for pair in pairs],
        global_pair=torch.stack([pair.global_pair for pair in pairs]),
    )


class PackedEquivalenceTest(unittest.TestCase):
    def setUp(self):
        self.hidden = 16
        self.event_dim = 24
        self.pairs = [
            make_pair(3, 4, self.hidden, 1),
            make_pair(5, 2, self.hidden, 2),
        ]
        self.packed = pack_pairs(self.pairs)
        self.event = torch.randn(6, self.event_dim, generator=torch.Generator().manual_seed(3))

    def reasoners(self):
        old = DDIEFragmentReasoner(
            self.hidden, self.event_dim, num_layers=2, topk_per_drug=3,
            attention_dim=8, dropout=0.0,
        ).eval()
        new = PackedDDIEFragmentReasoner(
            self.hidden, self.event_dim, num_layers=2, topk_per_drug=3,
            attention_dim=8, dropout=0.0,
        ).eval()
        new.load_state_dict(old.state_dict())
        return old, new

    def test_no_cross_keeps_each_drug_independent(self):
        reasoner = PackedDDIEFragmentReasoner(
            self.hidden,
            self.event_dim,
            num_layers=2,
            topk_per_drug=3,
            attention_dim=8,
            dropout=0.0,
        ).eval()
        reasoner.use_cross_edges = False
        original = reasoner.forward_unguided(self.packed)

        changed = pack_pairs(self.pairs)
        first_b_start = int(changed.num_a[0])
        first_b_end = first_b_start + int(changed.num_b[0])
        changed.h0[first_b_start:first_b_end] += 100.0
        modified = reasoner.forward_unguided(changed)

        first_a_end = int(changed.num_a[0])
        self.assertTrue(torch.equal(original[:first_a_end], modified[:first_a_end]))

    def test_unguided_reasoning_is_equivalent(self):
        old, new = self.reasoners()
        expected = [old(pair, self.event, False)[0] for pair in self.pairs]
        actual, _ = new(self.packed, self.event, False)
        for index, value in enumerate(expected):
            start, end = self.packed.pair_ptr[index : index + 2]
            torch.testing.assert_close(actual[start:end], value, rtol=1e-5, atol=1e-6)

    def test_guided_reasoning_is_equivalent(self):
        old, new = self.reasoners()
        expected = [old(pair, self.event, True)[0] for pair in self.pairs]
        actual, _ = new(self.packed, self.event, True)
        for index, value in enumerate(expected):
            start, end = self.packed.pair_ptr[index : index + 2]
            torch.testing.assert_close(actual[:, start:end], value, rtol=1e-5, atol=1e-6)

    def test_attentive_readout_is_equivalent(self):
        old_reasoner, new_reasoner = self.reasoners()
        old_readout = DDIEReadout(self.hidden, self.event_dim).eval()
        new_readout = PackedDDIEReadout(self.hidden, self.event_dim).eval()
        new_readout.load_state_dict(old_readout.state_dict())
        expected = []
        for pair in self.pairs:
            nodes, _ = old_reasoner(pair, self.event, True)
            expected.append(old_readout(nodes, self.event))
        packed_nodes, _ = new_reasoner(self.packed, self.event, True)
        actual = new_readout.attentive(
            packed_nodes, self.event, self.packed.node_pair, self.packed.batch_size
        )
        torch.testing.assert_close(actual, torch.stack(expected), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
