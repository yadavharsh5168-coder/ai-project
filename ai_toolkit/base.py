"""Base classes for estimators and transformers."""


class BaseEstimator:
    """Base class for all estimators in ai_toolkit."""

    def get_params(self):
        return {k: v for k, v in self.__dict__.items() if not k.endswith("_")}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self


class TransformerMixin:
    """Mixin class for all transformers."""

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
