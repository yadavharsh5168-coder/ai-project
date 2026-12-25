import unittest
from ai_toolkit.base import BaseEstimator, TransformerMixin


class DummyTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, scale=1):
        self.scale = scale

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        return [x * self.scale for x in X]


class TestBase(unittest.TestCase):
    def test_params_and_fit_transform(self):
        t = DummyTransformer(scale=2)
        self.assertEqual(t.get_params(), {"scale": 2})
        t.set_params(scale=3)
        self.assertEqual(t.fit_transform([1, 2, 3]), [3, 6, 9])
        self.assertTrue(t.fitted_)


if __name__ == "__main__":
    unittest.main()
