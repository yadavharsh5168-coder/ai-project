from ai_toolkit.base import BaseEstimator
from ai_toolkit.neighbors.distances import euclidean_distance


class DBSCAN(BaseEstimator):
    def __init__(self, eps=0.5, min_samples=3):
        self.eps = eps
        self.min_samples = min_samples

    def _region_query(self, X, idx):
        return [j for j, xj in enumerate(X) if euclidean_distance(X[idx], xj) <= self.eps]

    def fit(self, X, y=None):
        n = len(X)
        labels = [-2] * n  # -2 unvisited, -1 noise
        cluster_id = 0
        for i in range(n):
            if labels[i] != -2:
                continue
            neighbors = self._region_query(X, i)
            if len(neighbors) < self.min_samples:
                labels[i] = -1
                continue
            labels[i] = cluster_id
            seeds = list(neighbors)
            idx = 0
            while idx < len(seeds):
                pt = seeds[idx]
                if labels[pt] == -1:
                    labels[pt] = cluster_id
                elif labels[pt] == -2:
                    labels[pt] = cluster_id
                    pt_neighbors = self._region_query(X, pt)
                    if len(pt_neighbors) >= self.min_samples:
                        seeds.extend(pt_neighbors)
                idx += 1
            cluster_id += 1
        self.labels_ = labels
        return self
