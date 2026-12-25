import unittest
from ai_toolkit.neighbors.knn import KNeighborsClassifier


class TestKNN(unittest.TestCase):
    def test_classifier(self):
        X = [[0, 0], [0, 1], [5, 5], [5, 6]]
        y = [0, 0, 1, 1]
        clf = KNeighborsClassifier(n_neighbors=2).fit(X, y)
        self.assertEqual(clf.predict([[0.2, 0.2], [4.9, 5.2]]), [0, 1])


if __name__ == "__main__":
    unittest.main()


from ai_toolkit.neighbors.knn import KNeighborsRegressor


class TestKNNReg(unittest.TestCase):
    def test_regressor(self):
        X = [[0.0], [2.0], [4.0]]
        y = [0.0, 2.0, 4.0]
        reg = KNeighborsRegressor(n_neighbors=2).fit(X, y)
        self.assertAlmostEqual(reg.predict([[1.0]])[0], 1.0)
