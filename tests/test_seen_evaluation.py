import unittest

import numpy as np

from tools.train import classification_metrics, is_better_checkpoint


class SeenEvaluationTest(unittest.TestCase):
    def test_fixed_metric_set(self):
        logits = np.asarray([[5.0, 0.0], [0.0, 5.0], [0.0, 5.0]])
        labels = np.asarray([0, 1, 0])
        metrics = classification_metrics(logits, labels)
        self.assertEqual(
            set(metrics),
            {
                "ACC",
                "Kappa",
                "Macro-F1",
                "Weighted-F1",
                "Macro-Precision",
                "Macro-Recall",
            },
        )

    def test_validation_selection_prefers_macro_f1_then_kappa_then_acc(self):
        incumbent = {"Macro-F1": 0.6, "Kappa": 0.7, "ACC": 0.8}
        self.assertTrue(
            is_better_checkpoint(
                {"Macro-F1": 0.61, "Kappa": 0.1, "ACC": 0.1}, incumbent
            )
        )
        self.assertTrue(
            is_better_checkpoint(
                {"Macro-F1": 0.6005, "Kappa": 0.71, "ACC": 0.1}, incumbent
            )
        )
        self.assertTrue(
            is_better_checkpoint(
                {"Macro-F1": 0.6005, "Kappa": 0.7, "ACC": 0.81}, incumbent
            )
        )


if __name__ == "__main__":
    unittest.main()

