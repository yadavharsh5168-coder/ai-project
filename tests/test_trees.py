import unittest
from ai_toolkit.trees.criteria import gini_impurity, entropy


class TestCriteria(unittest.TestCase):
    def test_pure_and_mixed(self):
        self.assertEqual(gini_impurity([1, 1, 1]), 0.0)
        self.assertAlmostEqual(gini_impurity([0, 1]), 0.5)
        self.assertAlmostEqual(entropy([0, 1]), 1.0)


if __name__ == "__main__":
    unittest.main()
