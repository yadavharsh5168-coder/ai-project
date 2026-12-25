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
