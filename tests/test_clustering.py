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


from ai_toolkit.clustering.evaluation import silhouette_score


class TestSilhouette(unittest.TestCase):
    def test_silhouette(self):
        X = [[0, 0], [0, 1], [10, 10], [10, 11]]
        labels = [0, 0, 1, 1]
        self.assertGreater(silhouette_score(X, labels), 0.8)


from ai_toolkit.clustering.dbscan import DBSCAN


class TestDBSCAN(unittest.TestCase):
    def test_dbscan(self):
        X = [[0, 0], [0.1, 0], [0, 0.1], [10, 10], [10.1, 10], [10, 10.1], [50, 50]]
        db = DBSCAN(eps=0.5, min_samples=3).fit(X)
        self.assertEqual(db.labels_[-1], -1)
        self.assertEqual(len(set(db.labels_) - {-1}), 2)
