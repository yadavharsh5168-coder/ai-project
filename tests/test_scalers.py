import unittest
from ai_toolkit.preprocessing.scalers import StandardScaler, MinMaxScaler


class TestScalers(unittest.TestCase):
    def test_standard_scaler(self):
        X = [[0.0], [2.0], [4.0]]
        s = StandardScaler().fit_transform(X)
        self.assertAlmostEqual(sum(r[0] for r in s), 0.0, places=6)

    def test_minmax_scaler(self):
        X = [[10.0], [20.0], [30.0]]
        s = MinMaxScaler().fit_transform(X)
        self.assertEqual(s, [[0.0], [0.5], [1.0]])


if __name__ == "__main__":
    unittest.main()
