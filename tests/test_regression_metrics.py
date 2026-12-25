import unittest
from ai_toolkit.metrics.regression import (
    mean_squared_error,
    root_mean_squared_error,
    mean_absolute_error,
    r2_score,
)


class TestRegressionMetrics(unittest.TestCase):
    def test_regression(self):
        y_true = [3.0, -0.5, 2.0, 7.0]
        y_pred = [2.5, 0.0, 2.0, 8.0]
        self.assertAlmostEqual(mean_squared_error(y_true, y_pred), 0.375)
        self.assertAlmostEqual(root_mean_squared_error(y_true, y_pred), 0.375 ** 0.5)
        self.assertAlmostEqual(mean_absolute_error(y_true, y_pred), 0.5)
        self.assertGreater(r2_score(y_true, y_pred), 0.9)


if __name__ == "__main__":
    unittest.main()
