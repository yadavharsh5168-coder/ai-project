import math


class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, layers):
        for layer in layers:
            if not hasattr(layer, "W"):
                continue
            for i in range(len(layer.W)):
                for j in range(len(layer.W[i])):
                    layer.W[i][j] -= self.lr * layer.dW[i][j]
            for j in range(len(layer.b)):
                layer.b[j] -= self.lr * layer.db[j]


class Adam:
    def __init__(self, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.state = {}

    def step(self, layers):
        self.t += 1
        for idx, layer in enumerate(layers):
            if not hasattr(layer, "W"):
                continue
            if idx not in self.state:
                self.state[idx] = {
                    "mW": [[0.0] * len(r) for r in layer.W],
                    "vW": [[0.0] * len(r) for r in layer.W],
                    "mb": [0.0] * len(layer.b),
                    "vb": [0.0] * len(layer.b),
                }
            st = self.state[idx]
            for i in range(len(layer.W)):
                for j in range(len(layer.W[i])):
                    g = layer.dW[i][j]
                    st["mW"][i][j] = self.beta1 * st["mW"][i][j] + (1 - self.beta1) * g
                    st["vW"][i][j] = self.beta2 * st["vW"][i][j] + (1 - self.beta2) * (g * g)
                    mh = st["mW"][i][j] / (1 - self.beta1 ** self.t)
                    vh = st["vW"][i][j] / (1 - self.beta2 ** self.t)
                    layer.W[i][j] -= self.lr * mh / (math.sqrt(vh) + self.eps)
            for j in range(len(layer.b)):
                g = layer.db[j]
                st["mb"][j] = self.beta1 * st["mb"][j] + (1 - self.beta1) * g
                st["vb"][j] = self.beta2 * st["vb"][j] + (1 - self.beta2) * (g * g)
                mh = st["mb"][j] / (1 - self.beta1 ** self.t)
                vh = st["vb"][j] / (1 - self.beta2 ** self.t)
                layer.b[j] -= self.lr * mh / (math.sqrt(vh) + self.eps)
