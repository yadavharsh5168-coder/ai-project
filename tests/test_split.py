import unittest
from ai_toolkit.preprocessing.split import train_test_split


class TestSplit(unittest.TestCase):
    def test_split_shapes(self):
        X = [[i] for i in range(10)]
        y = list(range(10))
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        self.assertEqual(len(X_tr), 8)
        self.assertEqual(len(X_te), 2)
        self.assertEqual(len(y_tr), 8)
        self.assertEqual(len(y_te), 2)


if __name__ == "__main__":
    unittest.main()
