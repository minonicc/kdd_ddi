import io
import unittest

import torch
import torch.nn.functional as F

from tools.confusion_margin import ConfusionMargin


class ConfusionMarginTest(unittest.TestCase):
    def test_instance_gates_and_unfiltered_statistics(self):
        x = torch.tensor([[1., 1.2, .9], [1., .5, 1.5]], requires_grad=True)
        y = torch.tensor([0, 0])
        for gate, expected in [
            ("zero", [[0., .3, 0.], [0., 0., .2]]),
            ("historical_margin", [[0., .3, .2], [0., 0., .2]])]:
            m = ConfusionMargin(3, "cpu", gate=gate)
            m.matrix[0] = torch.tensor([0., .3, .2])
            loss = F.cross_entropy(x, y) + m.correction(x, y, 10)
            target = F.cross_entropy(x + torch.tensor(expected), y)
            torch.testing.assert_close(loss, target)
            torch.testing.assert_close(torch.autograd.grad(loss, x, retain_graph=True)[0],
                                       torch.autograd.grad(target, x, retain_graph=True)[0])
            m.update(x, y, 10)
            means = x.detach().softmax(1).mean(0); means[0] = 0
            torch.testing.assert_close(m.matrix[0], means)
            restored = ConfusionMargin(3, "cpu", gate=gate)
            restored.load_state_dict(m.state_dict())
            torch.testing.assert_close(restored.correction(x,y,50), m.correction(x,y,50))

    def test_schedule_ema_and_missing_rows(self):
        m = ConfusionMargin(3, "cpu")
        x = torch.tensor([[2., 1., 0.], [0., 2., 1.]])
        y = torch.tensor([0, 0])
        m.update(x, y, 4)
        self.assertEqual(m.updates, 0)
        m.update(x, y, 5)
        expected = x.softmax(1).mean(0)
        expected[0] = 0
        torch.testing.assert_close(m.matrix[0], expected)
        old = m.matrix.clone()
        m.update(x[:1], torch.tensor([1]), 6)
        torch.testing.assert_close(m.matrix[0], old[0])
        m.update(-x, y, 7)
        expected = .9 * old[0] + .1 * (-x).softmax(1).mean(0)
        expected[0] = 0
        torch.testing.assert_close(m.matrix[0], expected)
        self.assertEqual(m.correction(x, y, 9).item(), 0)

    def test_gradient_and_exact_resume(self):
        m = ConfusionMargin(3, "cpu")
        x = torch.tensor([[2., 1., 0.], [0., 2., 1.]], requires_grad=True)
        y = torch.tensor([0, 1])
        m.update(x, y, 5)
        historical = m.matrix.clone()
        loss = F.cross_entropy(x, y) + m.correction(x, y, 10)
        actual = torch.autograd.grad(loss, x)[0]
        expected = torch.autograd.grad(F.cross_entropy(x + historical[y], y), x)[0]
        torch.testing.assert_close(actual, expected)
        self.assertFalse(m.matrix.requires_grad)
        stream = io.BytesIO()
        torch.save(m.state_dict(), stream)
        stream.seek(0)
        resumed = ConfusionMargin(3, "cpu")
        resumed.load_state_dict(torch.load(stream))
        for target in (m, resumed):
            target.update(-x, y, 50)
        torch.testing.assert_close(m.matrix, resumed.matrix)
        torch.testing.assert_close(m.correction(x, y, 50), resumed.correction(x, y, 50))
        self.assertEqual(m.updates, resumed.updates)


if __name__ == "__main__":
    unittest.main()
