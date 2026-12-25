import math
from collections import Counter
from ai_toolkit.base import BaseEstimator


class MultinomialNB(BaseEstimator):
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.classes_ = sorted(set(y))
        n_features = len(X[0])
        n_samples = len(y)
        self.class_log_prior_ = {}
        self.feature_log_prob_ = {}
        counts = Counter(y)
        for c in self.classes_:
            self.class_log_prior_[c] = math.log(counts[c] / n_samples)
            feat_counts = [0.0] * n_features
            for xi, yi in zip(X, y):
                if yi == c:
                    for j in range(n_features):
                        feat_counts[j] += xi[j]
            total = sum(feat_counts) + self.alpha * n_features
            self.feature_log_prob_[c] = [
                math.log((fc + self.alpha) / total) for fc in feat_counts
            ]
        return self

    def predict(self, X):
        preds = []
        for xi in X:
            best_c = max(
                self.classes_,
                key=lambda c: self.class_log_prior_[c]
                + sum(xi[j] * self.feature_log_prob_[c][j] for j in range(len(xi))),
            )
            preds.append(best_c)
        return preds
