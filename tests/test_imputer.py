import unittest
from ai_toolkit.preprocessing.imputer import SimpleImputer


class TestImputer(unittest.TestCase):
    def test_mean_imputer(self):
        X = [[1.0], [None], [3.0]]
        imp = SimpleImputer(strategy="mean")
        self.assertEqual(imp.fit_transform(X), [[1.0], [2.0], [3.0]])


if __name__ == "__main__":
    unittest.main()
