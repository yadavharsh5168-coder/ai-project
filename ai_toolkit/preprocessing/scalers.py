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
