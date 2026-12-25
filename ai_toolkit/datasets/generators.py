import random


def make_classification(n_samples=100, n_features=2, random_state=42):
    rng = random.Random(random_state)
    X, y = [], []
    half = n_samples // 2
    for i in range(n_samples):
        label = 0 if i < half else 1
        center = -2.0 if label == 0 else 2.0
        X.append([rng.gauss(center, 0.8) for _ in range(n_features)])
        y.append(label)
    return X, y
