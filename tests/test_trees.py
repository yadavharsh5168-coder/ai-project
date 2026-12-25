import unittest
from ai_toolkit.trees.criteria import gini_impurity, entropy


class TestCriteria(unittest.TestCase):
    def test_pure_and_mixed(self):
        self.assertEqual(gini_impurity([1, 1, 1]), 0.0)
        self.assertAlmostEqual(gini_impurity([0, 1]), 0.5)
        self.assertAlmostEqual(entropy([0, 1]), 1.0)


if __name__ == "__main__":
    unittest.main()


from ai_toolkit.trees.decision_tree import DecisionTreeClassifier


class TestDecisionTree(unittest.TestCase):
    def test_or_gate(self):
        X = [[0, 0], [0, 1], [1, 0], [1, 1]]
        y = [0, 1, 1, 1]
        dt = DecisionTreeClassifier(max_depth=3).fit(X, y)
        self.assertEqual(dt.predict(X), y)
