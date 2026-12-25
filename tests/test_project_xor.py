import unittest
from projects.xor_neural_net.solve_xor import train_xor


class TestXORProject(unittest.TestCase):
    def test_xor_converges(self):
        preds, final_loss = train_xor()
        self.assertEqual(preds, [0, 1, 1, 0])
        self.assertLess(final_loss, 0.2)
