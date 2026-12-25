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
