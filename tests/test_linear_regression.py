import unittest
from ai_toolkit.linear_models.regression import LinearRegression


class TestLinearRegression(unittest.TestCase):
    def test_fit_predict(self):
        X = [[1.0], [2.0], [3.0], [4.0]]
        y = [3.0, 5.0, 7.0, 9.0]
        model = LinearRegression(lr=0.05, epochs=1000).fit(X, y)
        preds = model.predict([[5.0]])
        self.assertAlmostEqual(preds[0], 11.0, places=1)


if __name__ == "__main__":
    unittest.main()


from ai_toolkit.linear_models.regression import Ridge


class TestRidge(unittest.TestCase):
    def test_ridge(self):
        X = [[1.0], [2.0], [3.0]]
        y = [2.0, 4.0, 6.0]
        m = Ridge(alpha=0.01, lr=0.05, epochs=500).fit(X, y)
        self.assertAlmostEqual(m.predict([[4.0]])[0], 8.0, delta=0.5)


from ai_toolkit.linear_models.regression import Lasso


class TestLasso(unittest.TestCase):
    def test_lasso(self):
        X = [[1.0], [2.0], [3.0]]
        y = [2.0, 4.0, 6.0]
        m = Lasso(alpha=0.01, lr=0.05, epochs=500).fit(X, y)
        self.assertAlmostEqual(m.predict([[4.0]])[0], 8.0, delta=0.5)
