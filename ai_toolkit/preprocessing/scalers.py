import math
from ai_toolkit.base import BaseEstimator, TransformerMixin


class StandardScaler(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        n = len(X)
        d = len(X[0])
        self.mean_ = [sum(row[j] for row in X) / n for j in range(d)]
        self.scale_ = []
        for j in range(d):
            var = sum((row[j] - self.mean_[j]) ** 2 for row in X) / n
            std = math.sqrt(var)
            self.scale_.append(std if std > 1e-12 else 1.0)
        return self

    def transform(self, X):
        return [
            [(row[j] - self.mean_[j]) / self.scale_[j] for j in range(len(row))]
            for row in X
        ]


class MinMaxScaler(BaseEstimator, TransformerMixin):
    def __init__(self, feature_range=(0.0, 1.0)):
        self.feature_range = feature_range

    def fit(self, X, y=None):
        d = len(X[0])
        self.data_min_ = [min(row[j] for row in X) for j in range(d)]
        self.data_max_ = [max(row[j] for row in X) for j in range(d)]
        return self

    def transform(self, X):
        lo, hi = self.feature_range
        out = []
        for row in X:
            scaled = []
            for j, val in enumerate(row):
                span = self.data_max_[j] - self.data_min_[j]
                norm_val = (val - self.data_min_[j]) / span if span > 1e-12 else 0.0
                scaled.append(lo + norm_val * (hi - lo))
            out.append(scaled)
        return out
