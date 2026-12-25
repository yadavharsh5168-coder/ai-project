import random
from collections import Counter
from ai_toolkit.base import BaseEstimator
from ai_toolkit.trees.decision_tree import DecisionTreeClassifier


class RandomForestClassifier(BaseEstimator):
    def __init__(self, n_estimators=10, max_depth=5, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        rng = random.Random(self.random_state)
        n = len(X)
        self.trees_ = []
        for _ in range(self.n_estimators):
            idxs = [rng.randrange(n) for _ in range(n)]
            Xb = [X[i] for i in idxs]
            yb = [y[i] for i in idxs]
            tree = DecisionTreeClassifier(max_depth=self.max_depth).fit(Xb, yb)
            self.trees_.append(tree)
        return self

    def predict(self, X):
        all_preds = [tree.predict(X) for tree in self.trees_]
        out = []
        for i in range(len(X)):
            votes = [preds[i] for preds in all_preds]
            out.append(Counter(votes).most_common(1)[0][0])
        return out
