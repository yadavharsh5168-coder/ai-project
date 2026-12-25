import math
from ai_toolkit.base import BaseEstimator
from ai_toolkit.math_utils import dot


def _sigmoid(z):
    z = max(-500.0, min(500.0, z))
    return 1.0 / (1.0 + math.exp(-z))


class LogisticRegression(BaseEstimator):
    def __init__(self, lr=0.1, epochs=1000):
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        n = len(X)
        d = len(X[0])
        self.weights_ = [0.0] * d
        self.bias_ = 0.0
        for _ in range(self.epochs):
            dw = [0.0] * d
            db = 0.0
            for xi, yi in zip(X, y):
                p = _sigmoid(dot(xi, self.weights_) + self.bias_)
                err = p - yi
                for j in range(d):
                    dw[j] += err * xi[j]
                db += err
            for j in range(d):
                self.weights_[j] -= self.lr * (dw[j] / n)
            self.bias_ -= self.lr * (db / n)
        return self

    def predict_proba(self, X):
        return [_sigmoid(dot(xi, self.weights_) + self.bias_) for xi in X]

    def predict(self, X, threshold=0.5):
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]


class Perceptron(BaseEstimator):
    def __init__(self, lr=0.1, epochs=100):
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        d = len(X[0])
        self.weights_ = [0.0] * d
        self.bias_ = 0.0
        for _ in range(self.epochs):
            for xi, yi in zip(X, y):
                pred = 1 if (dot(xi, self.weights_) + self.bias_) >= 0 else 0
                update = self.lr * (yi - pred)
                for j in range(d):
                    self.weights_[j] += update * xi[j]
                self.bias_ += update
        return self

    def predict(self, X):
        return [1 if (dot(xi, self.weights_) + self.bias_) >= 0 else 0 for xi in X]
