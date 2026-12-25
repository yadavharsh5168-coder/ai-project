import unittest
from ai_toolkit.clustering.kmeans import KMeans


class TestClustering(unittest.TestCase):
    def test_kmeans(self):
        X = [[0, 0], [0.1, 0.1], [10, 10], [10.1, 10.1]]
        km = KMeans(n_clusters=2, random_state=0).fit(X)
        self.assertEqual(km.labels_[0], km.labels_[1])
        self.assertEqual(km.labels_[2], km.labels_[3])
        self.assertNotEqual(km.labels_[0], km.labels_[2])


if __name__ == "__main__":
    unittest.main()
