from collections import Counter
from ai_toolkit.base import BaseEstimator
from ai_toolkit.trees.criteria import gini_impurity


class _Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class DecisionTreeClassifier(BaseEstimator):
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

    def fit(self, X, y):
        self.n_features_ = len(X[0])
        self.root_ = self._build(X, y, depth=0)
        return self

    def _best_split(self, X, y):
        best_gain = 0.0
        best_feat, best_thresh = None, None
        parent_imp = gini_impurity(y)
        n = len(y)
        for feat in range(self.n_features_):
            thresholds = sorted({row[feat] for row in X})
            for thresh in thresholds:
                left_y = [y[i] for i in range(n) if X[i][feat] <= thresh]
                right_y = [y[i] for i in range(n) if X[i][feat] > thresh]
                if not left_y or not right_y:
                    continue
                gain = parent_imp - (
                    (len(left_y) / n) * gini_impurity(left_y)
                    + (len(right_y) / n) * gini_impurity(right_y)
                )
                if gain > best_gain:
                    best_gain = gain
                    best_feat, best_thresh = feat, thresh
        return best_feat, best_thresh

    def _build(self, X, y, depth):
        if len(set(y)) == 1 or depth >= self.max_depth or len(y) < self.min_samples_split:
            return _Node(value=Counter(y).most_common(1)[0][0])
        feat, thresh = self._best_split(X, y)
        if feat is None:
            return _Node(value=Counter(y).most_common(1)[0][0])
        left_idx = [i for i in range(len(X)) if X[i][feat] <= thresh]
        right_idx = [i for i in range(len(X)) if X[i][feat] > thresh]
        left = self._build([X[i] for i in left_idx], [y[i] for i in left_idx], depth + 1)
        right = self._build([X[i] for i in right_idx], [y[i] for i in right_idx], depth + 1)
        return _Node(feature=feat, threshold=thresh, left=left, right=right)

    def _predict_one(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)

    def predict(self, X):
        return [self._predict_one(xi, self.root_) for xi in X]
