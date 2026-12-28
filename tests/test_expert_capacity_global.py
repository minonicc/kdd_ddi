import unittest
from collections import defaultdict

import torch
from torch import nn

from models.classifier.packed_brics_kg_classifier import build_kg_candidate_scorer
from tools.config import Config
from tools.queue_brics_expert_capacity_global import parse_gpu_rows, update_streaks, VARIANTS


class ExpertCapacityGlobalTest(unittest.TestCase):
    def test_default_scorer_preserves_weights_and_rng(self):
        torch.manual_seed(42)
        old = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))
        old_rng = torch.get_rng_state()
        torch.manual_seed(42)
        new = build_kg_candidate_scorer(768, [256], 0.1)
        self.assertTrue(torch.equal(old_rng, torch.get_rng_state()))
        for key, value in old.state_dict().items():
            self.assertTrue(torch.equal(value, new.state_dict()[key]))
        inputs = torch.randn(2, 3, 768)
        self.assertTrue(torch.equal(old.eval()(inputs), new.eval()(inputs)))

    def test_deep_scorer_structure(self):
        model = build_kg_candidate_scorer(768, [512, 256], 0.1)
        linears = [(m.in_features, m.out_features) for m in model if isinstance(m, nn.Linear)]
        self.assertEqual(linears, [(768, 512), (512, 256), (256, 1)])
        self.assertEqual(sum(isinstance(m, nn.GELU) for m in model), 2)
        self.assertEqual(sum(isinstance(m, nn.Dropout) for m in model), 2)
        self.assertFalse(any(isinstance(m, nn.LayerNorm) for m in model))
        self.assertEqual(tuple(model(torch.randn(2, 3, 768)).shape), (2, 3, 1))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 525313)

    def test_configs_only_change_intended_switches(self):
        base = Config.fromfile('configs/brics_s0_g_kg_r_global_hybrid_all_hybrid_experts.py')
        for filename, experts, global_pair, widths in [
            ('brics_s0_hybrid_experts_e_deep_scorer', False, True, [512, 256]),
            ('brics_s0_hybrid_experts_c_no_global', True, False, None),
            ('brics_s0_hybrid_experts_d_no_experts_no_global', False, False, None),
        ]:
            cfg = Config.fromfile('configs/' + filename + '.py')
            self.assertEqual(cfg.data, base.data)
            self.assertEqual(cfg.model.use_modality_evidence_experts, experts)
            self.assertEqual(cfg.model.include_global_pair, global_pair)
            self.assertEqual(cfg.model.get('scorer_hidden_dims'), widths)
            self.assertEqual(cfg.train_batch_size, base.train_batch_size)
            self.assertEqual(cfg.learning_rate, base.learning_rate)
            for key in base.model:
                if key not in ['use_modality_evidence_experts', 'include_global_pair', 'modality_evidence_expert_use_scorer_event']:
                    self.assertEqual(cfg.model[key], base.model[key], (filename, key))

    def test_gpu_admission_boundaries_reservation_and_reset(self):
        self.assertEqual(VARIANTS, ['E', 'C', 'D'])
        rows = parse_gpu_rows('0, 28000, 40\n1, 27999, 0\n2, 30000, 41\n3, N/A, N/A\n4, 32000, 20')
        streaks = defaultdict(int)
        for count in [1, 2, 3]:
            eligible = update_streaks(rows, streaks, set(), 28000, 40)
            self.assertEqual([r[0] for r in eligible], [4, 0])
            self.assertEqual(streaks[0], count)
            self.assertEqual(streaks[1], 0)
            self.assertEqual(streaks[2], 0)
        eligible = update_streaks(rows, streaks, {4}, 28000, 40)
        self.assertEqual([r[0] for r in eligible], [0])
        self.assertEqual(streaks[4], 0)
        update_streaks([(0, 28000, 41)], streaks, set(), 28000, 40)
        self.assertEqual(streaks[0], 0)


if __name__ == '__main__':
    unittest.main()
