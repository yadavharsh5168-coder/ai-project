from collections import Counter
from ai_toolkit.base import BaseEstimator, TransformerMixin


class SimpleImputer(BaseEstimator, TransformerMixin):
    def __init__(self, strategy="mean"):
        self.strategy = strategy

    def fit(self, X, y=None):
        d = len(X[0])
        self.statistics_ = []
        for j in range(d):
            vals = [row[j] for row in X if row[j] is not None]
            if self.strategy == "mean":
                self.statistics_.append(sum(vals) / len(vals))
            elif self.strategy == "median":
                s = sorted(vals)
                m = len(s) // 2
                self.statistics_.append(s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2)
            elif self.strategy == "most_frequent":
                self.statistics_.append(Counter(vals).most_common(1)[0][0])
            else:
                raise ValueError(f"Unknown strategy: {self.strategy}")
        return self

    def transform(self, X):
        return [
            [self.statistics_[j] if row[j] is None else row[j] for j in range(len(row))]
            for row in X
        ]
