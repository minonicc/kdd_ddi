import unittest

import torch

from models.classifier.brics_ddie_classifier import DDIEFragmentReasoner
from models.classifier.packed_brics_ddie_classifier import PackedDDIEFragmentReasoner
from tests.test_packed_equivalence import make_pair, pack_pairs


class PackedGradientEquivalenceTest(unittest.TestCase):
    def test_guided_parameter_gradients_match_sequential_pairs(self):
        hidden, event_dim = 12, 20
        pairs = [make_pair(3, 4, hidden, 21), make_pair(5, 2, hidden, 22)]
        packed = pack_pairs(pairs)
        event = torch.randn(5, event_dim, generator=torch.Generator().manual_seed(23))
        sequential = DDIEFragmentReasoner(
            hidden, event_dim, num_layers=2, topk_per_drug=3,
            attention_dim=8, dropout=0.0,
        ).double().eval()
        batched = PackedDDIEFragmentReasoner(
            hidden, event_dim, num_layers=2, topk_per_drug=3,
            attention_dim=8, dropout=0.0,
        ).double().eval()
        batched.load_state_dict(sequential.state_dict())
        event = event.double()
        for pair in pairs:
            pair.h0 = pair.h0.double()
        packed.h0 = packed.h0.double()

        sequential_outputs = [sequential(pair, event, True)[0] for pair in pairs]
        batched_output, _ = batched(packed, event, True)
        sequential_loss = sum(value.square().mean() for value in sequential_outputs)
        batched_loss = sum(
            batched_output[:, packed.pair_ptr[index] : packed.pair_ptr[index + 1]]
            .square().mean()
            for index in range(len(pairs))
        )
        sequential_loss.backward()
        batched_loss.backward()
        for (name_a, parameter_a), (name_b, parameter_b) in zip(
            sequential.named_parameters(), batched.named_parameters()
        ):
            self.assertEqual(name_a, name_b)
            torch.testing.assert_close(
                parameter_a.grad, parameter_b.grad, rtol=1e-8, atol=1e-9
            )


if __name__ == "__main__":
    unittest.main()

