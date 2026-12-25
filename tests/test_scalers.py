import unittest
from ai_toolkit.preprocessing.scalers import StandardScaler


class TestScalers(unittest.TestCase):
    def test_standard_scaler(self):
        X = [[0.0], [2.0], [4.0]]
        s = StandardScaler().fit_transform(X)
        self.assertAlmostEqual(sum(r[0] for r in s), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
