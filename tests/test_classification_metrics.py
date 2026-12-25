import unittest
from ai_toolkit.metrics.classification import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


class TestClassificationMetrics(unittest.TestCase):
    def test_metrics(self):
        y_true = [1, 0, 1, 1, 0]
        y_pred = [1, 0, 0, 1, 1]
        self.assertAlmostEqual(accuracy_score(y_true, y_pred), 0.6)
        self.assertAlmostEqual(precision_score(y_true, y_pred), 2 / 3)
        self.assertAlmostEqual(recall_score(y_true, y_pred), 2 / 3)
        self.assertAlmostEqual(f1_score(y_true, y_pred), 2 / 3)
        self.assertEqual(confusion_matrix(y_true, y_pred), [[1, 1], [1, 2]])


if __name__ == "__main__":
    unittest.main()
