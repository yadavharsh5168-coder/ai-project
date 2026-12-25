from ai_toolkit.base import BaseEstimator
from ai_toolkit.math_utils import dot


class LinearRegression(BaseEstimator):
    def __init__(self, lr=0.01, epochs=1000):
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
                pred = dot(xi, self.weights_) + self.bias_
                err = pred - yi
                for j in range(d):
                    dw[j] += err * xi[j]
                db += err
            for j in range(d):
                self.weights_[j] -= self.lr * (2.0 / n) * dw[j]
            self.bias_ -= self.lr * (2.0 / n) * db
        return self

    def predict(self, X):
        return [dot(xi, self.weights_) + self.bias_ for xi in X]


class Ridge(BaseEstimator):
    def __init__(self, alpha=1.0, lr=0.01, epochs=1000):
        self.alpha = alpha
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
                err = (dot(xi, self.weights_) + self.bias_) - yi
                for j in range(d):
                    dw[j] += err * xi[j]
                db += err
            for j in range(d):
                grad = (2.0 / n) * dw[j] + 2.0 * self.alpha * self.weights_[j]
                self.weights_[j] -= self.lr * grad
            self.bias_ -= self.lr * (2.0 / n) * db
        return self

    def predict(self, X):
        return [dot(xi, self.weights_) + self.bias_ for xi in X]


class Lasso(BaseEstimator):
    def __init__(self, alpha=0.1, lr=0.01, epochs=1000):
        self.alpha = alpha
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
                err = (dot(xi, self.weights_) + self.bias_) - yi
                for j in range(d):
                    dw[j] += err * xi[j]
                db += err
            for j in range(d):
                sign = 1.0 if self.weights_[j] > 0 else (-1.0 if self.weights_[j] < 0 else 0.0)
                grad = (2.0 / n) * dw[j] + self.alpha * sign
                self.weights_[j] -= self.lr * grad
            self.bias_ -= self.lr * (2.0 / n) * db
        return self

    def predict(self, X):
        return [dot(xi, self.weights_) + self.bias_ for xi in X]
