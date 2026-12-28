import json
import os
import sqlite3
import tempfile
import unittest
import zlib
from types import SimpleNamespace

import torch

from models.classifier.packed_brics_kg_classifier import (
    EventResidualFusion,
    KGNodeEncoder,
    KGPairGraphStore,
    ModalityEvidenceExpert,
    PackedStaticKGReasoner,
)
from models.classifier.packed_brics_ddie_classifier import PackedDDIEReadout


def create_kg_database(path):
    metadata = {
        "format": "molecbionet_pair_graph_v2",
        "distance_vocab_size": 6,
        "feature_vocab_sizes": {"entity": 16, "type": 7, "relation": 5},
        "feature_vocabs": {
            "entity": {},
            "type": {"Drug": 3, "Protein": 5},
            "relation": {"DPI": 1, "inverse::DPI": 2},
        },
    }
    graph = {
        "node_ids": [1, 2, 3],
        "node_types": [3, 3, 5],
        "distance_to_a": [1, 4, 2],
        "distance_to_b": [4, 1, 2],
        "edge_index": [[0, 2, 1, 2], [2, 0, 2, 1]],
        "edge_relations": [1, 2, 1, 2],
    }
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    connection.execute("CREATE TABLE pairs (pair_key TEXT PRIMARY KEY, graph BLOB NOT NULL)")
    for key, value in metadata.items():
        connection.execute(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            (key, json.dumps(value)),
        )
    connection.execute(
        "INSERT INTO pairs(pair_key, graph) VALUES (?, ?)",
        ("A||B", zlib.compress(json.dumps(graph).encode("utf-8"))),
    )
    connection.commit()
    connection.close()


class BricsKGTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.database = os.path.join(self.temporary.name, "kg.sqlite")
        create_kg_database(self.database)
        self.store = KGPairGraphStore(self.database)

    def tearDown(self):
        if self.store._connection is not None:
            self.store._connection.close()
        self.temporary.cleanup()

    def test_pack_preserves_direction_reverses_roots_and_falls_back(self):
        graph = self.store.pack(
            [["A", "B", "X"], ["B", "A", "Y"]], torch.device("cpu")
        )
        self.assertEqual(graph.batch_size, 3)
        self.assertEqual(graph.graph_present.tolist(), [True, True, False])
        self.assertEqual(graph.node_ids[:3].tolist(), [1, 2, 3])
        self.assertEqual(graph.node_ids[3:6].tolist(), [2, 1, 3])
        self.assertEqual(graph.distance_to_a[3:6].tolist(), [1, 4, 2])
        self.assertEqual(graph.distance_to_b[3:6].tolist(), [4, 1, 2])
        self.assertEqual(graph.node_ids[6:].tolist(), [0, 0])
        self.assertTrue((graph.edge_index[:, :4] < 3).all())
        self.assertTrue(((graph.edge_index[:, 4:8] >= 3) & (graph.edge_index[:, 4:8] < 6)).all())

    def test_static_reasoner_and_both_readouts_backpropagate(self):
        hidden = 8
        event_dim = 12
        graph = self.store.pack([["A"], ["B"]], torch.device("cpu"))
        atom_a = torch.randn(4, hidden, requires_grad=True)
        atom_b = torch.randn(5, hidden, requires_grad=True)
        fragment_batch = SimpleNamespace(atom_a=[atom_a], atom_b=[atom_b])
        encoder = KGNodeEncoder(self.store.feature_vocab_sizes, hidden, dropout=0.0)
        reasoner = PackedStaticKGReasoner(
            hidden_dim=hidden,
            relation_vocab_size=self.store.feature_vocab_sizes["relation"],
            num_layers=2,
            attention_dim=4,
            dropout=0.0,
        )
        h0 = encoder(graph, fragment_batch)
        nodes = reasoner(h0, graph)
        self.assertEqual(tuple(nodes.shape), (3, hidden))

        event = torch.randn(4, event_dim)
        readout = PackedDDIEReadout(hidden, event_dim)
        attentive = readout.attentive(nodes, event, graph.node_pair, graph.batch_size)
        mean = readout.mean(nodes, graph.node_pair, graph.batch_size)
        self.assertEqual(tuple(attentive.shape), (1, 4, hidden))
        self.assertEqual(tuple(mean.shape), (1, hidden))
        (attentive.sum() + mean.sum()).backward()
        self.assertIsNotNone(atom_a.grad)
        self.assertIsNotNone(atom_b.grad)

    def test_entity_molecule_roots_add_both_sources_only_at_drug_roots(self):
        hidden = 8
        graph = self.store.pack([["A"], ["B"]], torch.device("cpu"))
        atom_a = torch.randn(4, hidden, requires_grad=True)
        atom_b = torch.randn(5, hidden, requires_grad=True)
        fragment_batch = SimpleNamespace(atom_a=[atom_a], atom_b=[atom_b])
        encoder = KGNodeEncoder(
            self.store.feature_vocab_sizes,
            hidden,
            dropout=0.0,
            root_mode="entity_molecule",
        )
        encoded = encoder(graph, fragment_batch)

        type_value = encoder.node_type(graph.node_types)
        distance_value = (
            encoder.distance_a(graph.distance_to_a)
            + encoder.distance_b(graph.distance_to_b)
        )
        expected = encoder.entity(graph.node_ids) + type_value + distance_value
        expected = expected.clone()
        expected[graph.root_a_index] += encoder.root_molecule(
            atom_a.mean(dim=0, keepdim=True)
        )
        expected[graph.root_b_index] += encoder.root_molecule(
            atom_b.mean(dim=0, keepdim=True)
        )
        expected = encoder.norm(expected)
        self.assertTrue(torch.allclose(encoded, expected))
        encoded.sum().backward()
        self.assertIsNotNone(atom_a.grad)
        self.assertIsNotNone(atom_b.grad)

    def test_entity_molecule_projection_does_not_shift_reasoner_initialization(self):
        hidden = 8
        vocabulary = self.store.feature_vocab_sizes
        torch.manual_seed(42)
        KGNodeEncoder(vocabulary, hidden, 0.0, root_mode="entity")
        entity_reasoner = PackedStaticKGReasoner(
            hidden, vocabulary["relation"], 2, 4, 0.0
        )
        torch.manual_seed(42)
        KGNodeEncoder(vocabulary, hidden, 0.0, root_mode="entity_molecule")
        fused_reasoner = PackedStaticKGReasoner(
            hidden, vocabulary["relation"], 2, 4, 0.0
        )
        for entity_parameter, fused_parameter in zip(
            entity_reasoner.parameters(), fused_reasoner.parameters()
        ):
            self.assertTrue(torch.equal(entity_parameter, fused_parameter))

    def test_no_message_keeps_real_incoming_weight_below_one(self):
        hidden = 8
        graph = self.store.pack([["A"], ["B"]], torch.device("cpu"))
        reasoner = PackedStaticKGReasoner(
            hidden_dim=hidden,
            relation_vocab_size=self.store.feature_vocab_sizes["relation"],
            num_layers=2,
            attention_dim=4,
            dropout=0.0,
        )
        h0 = torch.randn(3, hidden)
        relation = reasoner.relation_embedding(graph.edge_relations)
        alpha = reasoner._static_alpha(h0, graph.edge_index, relation)
        for target in graph.edge_index[1].unique():
            incoming = alpha[graph.edge_index[1] == target].sum()
            self.assertGreaterEqual(float(incoming), 0.0)
            self.assertLess(float(incoming), 1.0)

    def test_event_residual_fusion_starts_as_text_and_routes_by_ablation(self):
        text_event = torch.randn(5, 7)
        routes = (
            (True, False, False),
            (False, True, False),
            (False, False, True),
            (True, True, True),
        )
        for use_attention, use_kg, use_scorer in routes:
            fusion = EventResidualFusion(
                num_events=5,
                event_dim=7,
                use_for_fragment_attention=use_attention,
                use_for_scorer=use_scorer,
                use_for_kg_attention=use_kg,
            )
            event_ids = torch.arange(5)
            fragment_event, kg_event, scorer_event = fusion(text_event, event_ids)
            self.assertTrue(torch.equal(fragment_event, text_event))
            self.assertTrue(torch.equal(kg_event, text_event))
            self.assertTrue(torch.equal(scorer_event, text_event))

            with torch.no_grad():
                fusion.residual.weight.fill_(0.25)
            hybrid = text_event + 0.25
            fragment_event, kg_event, scorer_event = fusion(text_event, event_ids)
            expected_fragment = hybrid if use_attention else text_event
            expected_kg = hybrid if use_kg else text_event
            expected_scorer = hybrid if use_scorer else text_event
            self.assertTrue(torch.equal(fragment_event, expected_fragment))
            self.assertTrue(torch.equal(kg_event, expected_kg))
            self.assertTrue(torch.equal(scorer_event, expected_scorer))

            (fragment_event.sum() + kg_event.sum() + scorer_event.sum()).backward()
            self.assertIsNotNone(fusion.residual.weight.grad)

    def test_event_residual_rejects_candidate_order_mismatch(self):
        fusion = EventResidualFusion(5, 7, True, True)
        with self.assertRaisesRegex(ValueError, "one true event ID"):
            fusion(torch.randn(4, 7), torch.arange(5))

    def test_event_residual_supports_split_specific_candidate_subsets(self):
        fusion = EventResidualFusion(197, 7, True, True, use_for_kg_attention=True)
        ids = torch.tensor([196, 4, 83, 0])
        text = torch.randn(4, 7)
        with torch.no_grad():
            fusion.residual.weight.copy_(torch.arange(197).float()[:, None].expand(-1, 7))
        fragment, kg, scorer = fusion(text, ids)
        expected = text + ids.float()[:, None]
        for value in [fragment, kg, scorer]:
            self.assertTrue(torch.equal(value, expected))
        scorer.sum().backward()
        self.assertEqual(float(fusion.residual.weight.grad[1].abs().sum()), 0.0)
        self.assertGreater(float(fusion.residual.weight.grad[196].abs().sum()), 0.0)

    def test_learned_attention_preserves_hybrid_scorer_and_initialization(self):
        torch.manual_seed(42)
        base = EventResidualFusion(5, 7, True, True, use_for_kg_attention=True)
        torch.manual_seed(42)
        fusion = EventResidualFusion(
            5, 7, True, True, use_for_kg_attention=True, attention_learned_only=True
        )
        self.assertTrue(torch.equal(base.residual.weight, fusion.residual.weight))
        with torch.no_grad():
            fusion.residual.weight.copy_(torch.randn(5, 7))
        text_a, text_b = torch.randn(3, 7), torch.randn(3, 7)
        ids = torch.tensor([4, 0, 2])
        fragment_a, kg_a, scorer_a = fusion(text_a, ids)
        fragment_b, kg_b, scorer_b = fusion(text_b, ids)
        expected = fusion.residual(ids)
        self.assertTrue(torch.equal(fragment_a, expected))
        self.assertTrue(torch.equal(kg_a, expected))
        self.assertTrue(torch.equal(fragment_a, fragment_b))
        self.assertTrue(torch.equal(kg_a, kg_b))
        self.assertTrue(torch.equal(scorer_a, text_a + expected))
        self.assertTrue(torch.equal(scorer_b, text_b + expected))
        (fragment_a.sum() + kg_a.sum() + scorer_a.sum()).backward()
        self.assertTrue(torch.equal(fusion.residual.weight.grad[ids], torch.full((3, 7), 3.0)))

    def test_learned_only_event_ignores_text_and_has_distinct_rows(self):
        fusion = EventResidualFusion(5, 7, True, True, learned_only=True)
        text_a = torch.randn(5, 7)
        text_b = torch.randn(5, 7)
        event_ids = torch.arange(5)
        fragment_a, _, scorer_a = fusion(text_a, event_ids)
        fragment_b, _, scorer_b = fusion(text_b, event_ids)
        self.assertTrue(torch.equal(fragment_a, fusion.residual.weight))
        self.assertTrue(torch.equal(scorer_a, fusion.residual.weight))
        self.assertTrue(torch.equal(fragment_a, fragment_b))
        self.assertTrue(torch.equal(scorer_a, scorer_b))
        self.assertGreater(float(fusion.residual.weight.std()), 0.0)
        self.assertFalse(
            torch.equal(fusion.residual.weight[0], fusion.residual.weight[1])
        )

        attention_only = EventResidualFusion(
            5, 7, True, False, learned_only=True
        )
        fragment_event, _, scorer_event = attention_only(text_a, event_ids)
        self.assertTrue(
            torch.equal(fragment_event, attention_only.residual.weight)
        )
        self.assertTrue(torch.equal(scorer_event, text_a))

    def test_event_vectors_follow_true_ids_across_candidate_reordering(self):
        fusion = EventResidualFusion(5, 7, True, True)
        with torch.no_grad():
            for event_id in range(5):
                fusion.residual.weight[event_id].fill_(event_id + 0.5)
        canonical_text = torch.randn(5, 7)
        order_a = torch.tensor([4, 1, 3, 0, 2])
        order_b = torch.tensor([2, 0, 4, 3, 1])
        fragment_a, _, _ = fusion(canonical_text[order_a], order_a)
        fragment_b, _, _ = fusion(canonical_text[order_b], order_b)
        restored_a = torch.empty_like(fragment_a)
        restored_b = torch.empty_like(fragment_b)
        restored_a[order_a] = fragment_a
        restored_b[order_b] = fragment_b
        self.assertTrue(torch.equal(restored_a, restored_b))

    def test_modality_expert_conditions_evidence_on_text_event(self):
        expert = ModalityEvidenceExpert(
            evidence_dim=8,
            event_dim=12,
            hidden_dim=16,
            dropout=0.0,
        )
        text_event = torch.randn(5, 12, requires_grad=True)
        evidence = torch.randn(3, 5, 8, requires_grad=True)
        output = expert(text_event, evidence)
        self.assertEqual(tuple(output.shape), (3, 5, 8))
        output.sum().backward()
        self.assertIsNotNone(text_event.grad)
        self.assertIsNotNone(evidence.grad)

    def test_modality_expert_rejects_mismatched_candidate_count(self):
        expert = ModalityEvidenceExpert(8, 12, 16, 0.0)
        with self.assertRaisesRegex(ValueError, "candidates"):
            expert(torch.randn(4, 12), torch.randn(3, 5, 8))

    def test_modality_expert_supports_parameter_matched_evidence_only_input(self):
        expert = ModalityEvidenceExpert(8, 12, 16, 0.0)
        evidence = torch.randn(3, 5, 8, requires_grad=True)
        evidence_only = expert(None, evidence)
        explicit_zero_event = expert(torch.zeros(5, 12), evidence)
        self.assertTrue(torch.equal(evidence_only, explicit_zero_event))
        evidence_only.sum().backward()
        self.assertIsNotNone(evidence.grad)
        self.assertEqual(tuple(expert.network[0].weight.shape), (16, 20))


if __name__ == "__main__":
    unittest.main()
