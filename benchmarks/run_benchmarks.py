import time
from ai_toolkit.datasets import make_classification
from ai_toolkit.linear_models import LogisticRegression
from ai_toolkit.trees import RandomForestClassifier


def main():
    X, y = make_classification(n_samples=200, n_features=4, random_state=1)
    for name, clf in [
        ("LogisticRegression", LogisticRegression(epochs=100)),
        ("RandomForest", RandomForestClassifier(n_estimators=5, max_depth=4)),
    ]:
        t0 = time.perf_counter()
        clf.fit(X, y)
        dt = time.perf_counter() - t0
        print(f"{name}: {dt * 1000:.2f} ms")


if __name__ == "__main__":
    main()
