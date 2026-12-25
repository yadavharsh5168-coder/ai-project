import math


class ReLU:
    def forward(self, x):
        self.out = [max(0.0, v) for v in x]
        return self.out

    def backward(self, grad):
        return [g if v > 0 else 0.0 for g, v in zip(grad, self.out)]


class Sigmoid:
    def forward(self, x):
        self.out = [1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, v)))) for v in x]
        return self.out

    def backward(self, grad):
        return [g * s * (1.0 - s) for g, s in zip(grad, self.out)]


class Tanh:
    def forward(self, x):
        self.out = [math.tanh(v) for v in x]
        return self.out

    def backward(self, grad):
        return [g * (1.0 - t * t) for g, t in zip(grad, self.out)]


def softmax(x):
    m = max(x)
    exps = [math.exp(v - m) for v in x]
    s = sum(exps)
    return [e / s for e in exps]
