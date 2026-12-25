import unittest
from ai_toolkit.neighbors.distances import (
    euclidean_distance,
    manhattan_distance,
    cosine_distance,
)


class TestDistances(unittest.TestCase):
    def test_distances(self):
        self.assertAlmostEqual(euclidean_distance([0, 0], [3, 4]), 5.0)
        self.assertEqual(manhattan_distance([1, 2], [4, 6]), 7)
        self.assertAlmostEqual(cosine_distance([1, 0], [1, 0]), 0.0)


if __name__ == "__main__":
    unittest.main()
