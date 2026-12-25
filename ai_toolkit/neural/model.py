class Sequential:
    def __init__(self, layers):
        self.layers = list(layers)

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, grad):
        g = grad
        for layer in reversed(self.layers):
            g = layer.backward(g)
        return g

    def fit(self, X, y, loss_fn, optimizer, epochs=100):
        history = []
        for _ in range(epochs):
            total_loss = 0.0
            for xi, yi in zip(X, y):
                pred = self.forward(xi)
                total_loss += loss_fn.forward(pred, yi)
                grad = loss_fn.backward(pred, yi)
                self.backward(grad)
                optimizer.step(self.layers)
            history.append(total_loss / len(X))
        return history

    def predict(self, X):
        return [self.forward(xi) for xi in X]
