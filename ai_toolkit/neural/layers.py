import math
import random


class Dense:
    def __init__(self, in_features, out_features, seed=42):
        rng = random.Random(seed)
        scale = math.sqrt(2.0 / in_features)
        self.W = [
            [rng.gauss(0.0, scale) for _ in range(out_features)]
            for _ in range(in_features)
        ]
        self.b = [0.0] * out_features
        self.dW = [[0.0] * out_features for _ in range(in_features)]
        self.db = [0.0] * out_features

    def forward(self, x):
        self.x = list(x)
        out = []
        for j in range(len(self.b)):
            s = self.b[j] + sum(self.x[i] * self.W[i][j] for i in range(len(self.x)))
            out.append(s)
        return out

    def backward(self, grad):
        for i in range(len(self.x)):
            for j in range(len(self.b)):
                self.dW[i][j] = self.x[i] * grad[j]
        for j in range(len(self.b)):
            self.db[j] = grad[j]
        dx = [
            sum(grad[j] * self.W[i][j] for j in range(len(self.b)))
            for i in range(len(self.x))
        ]
        return dx
