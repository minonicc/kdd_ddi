import unittest

import torch

from models.classifier.optimized_packed_brics_classifier import (
    OptimizedPackedDDIEFragmentReasoner,
)
from models.classifier.packed_brics_ddie_classifier import PackedDDIEFragmentReasoner
from tests.test_packed_equivalence import make_pair, pack_pairs


class OptimizedEquivalenceTest(unittest.TestCase):
    def test_outputs_and_parameter_gradients_match(self):
        hidden, event_dim = 16, 24
        packed = pack_pairs([make_pair(3, 4, hidden, 11), make_pair(5, 2, hidden, 12)])
        event = torch.randn(6, event_dim, generator=torch.Generator().manual_seed(13))
        reference = PackedDDIEFragmentReasoner(
            hidden, event_dim, num_layers=2, topk_per_drug=3,
            attention_dim=8, dropout=0.0,
        ).double().eval()
        optimized = OptimizedPackedDDIEFragmentReasoner(
            hidden, event_dim, num_layers=2, topk_per_drug=3,
            attention_dim=8, dropout=0.0,
        ).double().eval()
        optimized.load_state_dict(reference.state_dict())
        packed.h0 = packed.h0.double()
        event = event.double()
        expected, _ = reference(packed, event, True)
        actual, _ = optimized(packed, event, True)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
        expected.square().mean().backward()
        actual.square().mean().backward()
        for (name_a, parameter_a), (name_b, parameter_b) in zip(
            reference.named_parameters(), optimized.named_parameters()
        ):
            self.assertEqual(name_a, name_b)
            torch.testing.assert_close(
                parameter_a.grad, parameter_b.grad, rtol=1e-8, atol=1e-9
            )


if __name__ == "__main__":
    unittest.main()

