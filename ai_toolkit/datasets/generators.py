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


def make_regression(n_samples=100, n_features=1, noise=0.1, random_state=42):
    rng = random.Random(random_state)
    weights = [rng.uniform(1.0, 5.0) for _ in range(n_features)]
    X, y = [], []
    for _ in range(n_samples):
        row = [rng.uniform(-5.0, 5.0) for _ in range(n_features)]
        target = sum(w * x for w, x in zip(weights, row)) + rng.gauss(0.0, noise)
        X.append(row)
        y.append(target)
    return X, y


def make_blobs(n_samples=90, centers=3, n_features=2, cluster_std=0.5, random_state=42):
    rng = random.Random(random_state)
    centroids = [[rng.uniform(-8, 8) for _ in range(n_features)] for _ in range(centers)]
    X, y = [], []
    for i in range(n_samples):
        c = i % centers
        pt = [rng.gauss(centroids[c][j], cluster_std) for j in range(n_features)]
        X.append(pt)
        y.append(c)
    return X, y
