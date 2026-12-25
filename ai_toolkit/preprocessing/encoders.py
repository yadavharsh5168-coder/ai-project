from ai_toolkit.base import BaseEstimator, TransformerMixin


class LabelEncoder(BaseEstimator, TransformerMixin):
    def fit(self, y, _=None):
        self.classes_ = sorted(set(y))
        self._to_idx = {c: i for i, c in enumerate(self.classes_)}
        return self

    def transform(self, y):
        return [self._to_idx[c] for c in y]

    def inverse_transform(self, y):
        return [self.classes_[i] for i in y]


class OneHotEncoder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        d = len(X[0])
        self.categories_ = [sorted({row[j] for row in X}) for j in range(d)]
        return self

    def transform(self, X):
        out = []
        for row in X:
            vec = []
            for j, val in enumerate(row):
                cats = self.categories_[j]
                vec.extend([1.0 if val == c else 0.0 for c in cats])
            out.append(vec)
        return out
