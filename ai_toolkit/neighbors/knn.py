from collections import Counter
from ai_toolkit.base import BaseEstimator
from ai_toolkit.neighbors.distances import euclidean_distance, manhattan_distance


class KNeighborsClassifier(BaseEstimator):
    def __init__(self, n_neighbors=3, metric="euclidean"):
        self.n_neighbors = n_neighbors
        self.metric = metric

    def fit(self, X, y):
        self.X_ = [list(row) for row in X]
        self.y_ = list(y)
        return self

    def _dist(self, a, b):
        if self.metric == "manhattan":
            return manhattan_distance(a, b)
        return euclidean_distance(a, b)

    def predict(self, X):
        preds = []
        for xi in X:
            dists = sorted((self._dist(xi, xj), yj) for xj, yj in zip(self.X_, self.y_))
            k_labels = [lbl for _, lbl in dists[: self.n_neighbors]]
            preds.append(Counter(k_labels).most_common(1)[0][0])
        return preds


class KNeighborsRegressor(BaseEstimator):
    def __init__(self, n_neighbors=3):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        self.X_ = [list(row) for row in X]
        self.y_ = list(y)
        return self

    def predict(self, X):
        preds = []
        for xi in X:
            dists = sorted((euclidean_distance(xi, xj), yj) for xj, yj in zip(self.X_, self.y_))
            vals = [val for _, val in dists[: self.n_neighbors]]
            preds.append(sum(vals) / len(vals))
        return preds
