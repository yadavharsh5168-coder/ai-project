import random


def train_test_split(X, y=None, test_size=0.2, shuffle=True, random_state=None):
    n = len(X)
    indices = list(range(n))
    if shuffle:
        rng = random.Random(random_state)
        rng.shuffle(indices)
    split_idx = int(n * (1.0 - test_size))
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]
    X_train = [X[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    if y is None:
        return X_train, X_test
    y_train = [y[i] for i in train_idx]
    y_test = [y[i] for i in test_idx]
    return X_train, X_test, y_train, y_test
