import unittest
from ai_toolkit.neural.activations import ReLU, Sigmoid, Tanh, softmax


class TestActivations(unittest.TestCase):
    def test_activations(self):
        relu = ReLU()
        self.assertEqual(relu.forward([-1.0, 2.0]), [0.0, 2.0])
        self.assertEqual(relu.backward([1.0, 1.0]), [0.0, 1.0])
        sig = Sigmoid()
        self.assertAlmostEqual(sig.forward([0.0])[0], 0.5)
        tanh = Tanh()
        self.assertAlmostEqual(tanh.forward([0.0])[0], 0.0)
        sm = softmax([1.0, 2.0, 3.0])
        self.assertAlmostEqual(sum(sm), 1.0)


if __name__ == "__main__":
    unittest.main()
