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


from ai_toolkit.neural.losses import MSELoss, BinaryCrossEntropyLoss


class TestLosses(unittest.TestCase):
    def test_losses(self):
        mse = MSELoss()
        self.assertAlmostEqual(mse.forward([2.0], [0.0]), 4.0)
        bce = BinaryCrossEntropyLoss()
        self.assertLess(bce.forward([0.99], [1.0]), 0.05)


from ai_toolkit.neural.optimizers import SGD, Adam


class _DummyLayer:
    def __init__(self):
        self.W = [[1.0]]
        self.b = [0.0]
        self.dW = [[2.0]]
        self.db = [1.0]


class TestOptimizers(unittest.TestCase):
    def test_sgd_and_adam(self):
        l1 = _DummyLayer()
        SGD(lr=0.1).step([l1])
        self.assertAlmostEqual(l1.W[0][0], 0.8)
        l2 = _DummyLayer()
        Adam(lr=0.1).step([l2])
        self.assertLess(l2.W[0][0], 1.0)


from ai_toolkit.neural.layers import Dense


class TestDense(unittest.TestCase):
    def test_dense_shapes(self):
        layer = Dense(3, 2, seed=0)
        out = layer.forward([1.0, 2.0, 3.0])
        self.assertEqual(len(out), 2)
        dx = layer.backward([1.0, -1.0])
        self.assertEqual(len(dx), 3)


from ai_toolkit.neural.model import Sequential


class TestSequential(unittest.TestCase):
    def test_fit_linear_mapping(self):
        net = Sequential([Dense(1, 1, seed=1)])
        X = [[1.0], [2.0], [3.0]]
        y = [[2.0], [4.0], [6.0]]
        hist = net.fit(X, y, MSELoss(), SGD(lr=0.05), epochs=100)
        self.assertLess(hist[-1], hist[0])
