import random
from ai_toolkit.base import BaseEstimator
from ai_toolkit.neighbors.distances import euclidean_distance


class KMeans(BaseEstimator):
    def __init__(self, n_clusters=3, max_iter=100, random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        rng = random.Random(self.random_state)
        indices = rng.sample(range(len(X)), self.n_clusters)
        self.cluster_centers_ = [list(X[i]) for i in indices]
        d = len(X[0])
        for _ in range(self.max_iter):
            labels = self.predict(X)
            new_centers = []
            for k in range(self.n_clusters):
                pts = [X[i] for i, lbl in enumerate(labels) if lbl == k]
                if not pts:
                    new_centers.append(self.cluster_centers_[k])
                else:
                    new_centers.append([sum(p[j] for p in pts) / len(pts) for j in range(d)])
            if new_centers == self.cluster_centers_:
                break
            self.cluster_centers_ = new_centers
        self.labels_ = self.predict(X)
        return self

    def predict(self, X):
        return [
            min(range(self.n_clusters), key=lambda k: euclidean_distance(xi, self.cluster_centers_[k]))
            for xi in X
        ]
