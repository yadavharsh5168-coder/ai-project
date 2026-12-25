import math


class MSELoss:
    def forward(self, pred, target):
        return sum((p - t) ** 2 for p, t in zip(pred, target)) / len(pred)

    def backward(self, pred, target):
        n = len(pred)
        return [2.0 * (p - t) / n for p, t in zip(pred, target)]


class BinaryCrossEntropyLoss:
    def forward(self, pred, target):
        eps = 1e-12
        total = 0.0
        for p, t in zip(pred, target):
            pc = max(eps, min(1.0 - eps, p))
            total -= t * math.log(pc) + (1.0 - t) * math.log(1.0 - pc)
        return total / len(pred)

    def backward(self, pred, target):
        eps = 1e-12
        n = len(pred)
        grads = []
        for p, t in zip(pred, target):
            pc = max(eps, min(1.0 - eps, p))
            grads.append((-(t / pc) + (1.0 - t) / (1.0 - pc)) / n)
        return grads
