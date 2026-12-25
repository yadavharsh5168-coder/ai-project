import unittest
from ai_toolkit.linear_models.classification import LogisticRegression


class TestLogisticRegression(unittest.TestCase):
    def test_binary_classification(self):
        X = [[0.0], [1.0], [4.0], [5.0]]
        y = [0, 0, 1, 1]
        clf = LogisticRegression(lr=0.5, epochs=500).fit(X, y)
        self.assertEqual(clf.predict([[0.2], [4.8]]), [0, 1])


if __name__ == "__main__":
    unittest.main()


from ai_toolkit.linear_models.classification import Perceptron


class TestPerceptron(unittest.TestCase):
    def test_and_gate(self):
        X = [[0, 0], [0, 1], [1, 0], [1, 1]]
        y = [0, 0, 0, 1]
        p = Perceptron(lr=0.1, epochs=50).fit(X, y)
        self.assertEqual(p.predict(X), y)
