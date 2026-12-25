from ai_toolkit.neural import Adam, BinaryCrossEntropyLoss, Dense, Sequential, Sigmoid, Tanh


def train_xor():
    X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    y = [[0.0], [1.0], [1.0], [0.0]]
    net = Sequential([
        Dense(2, 4, seed=3),
        Tanh(),
        Dense(4, 1, seed=4),
        Sigmoid(),
    ])
    history = net.fit(X, y, BinaryCrossEntropyLoss(), Adam(lr=0.05), epochs=300)
    preds = [1 if p[0] >= 0.5 else 0 for p in net.predict(X)]
    return preds, history[-1]


if __name__ == "__main__":
    print(train_xor())
