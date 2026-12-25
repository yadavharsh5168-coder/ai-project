import unittest
from ai_toolkit.datasets.generators import make_classification, make_regression, make_blobs


class TestDatasets(unittest.TestCase):
    def test_generators(self):
        Xc, yc = make_classification(20, 3)
        self.assertEqual(len(Xc), 20)
        self.assertEqual(len(yc), 20)
        Xr, yr = make_regression(15, 2)
        self.assertEqual(len(Xr), 15)
        Xb, yb = make_blobs(30, centers=3)
        self.assertEqual(len(set(yb)), 3)


if __name__ == "__main__":
    unittest.main()
