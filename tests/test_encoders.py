import unittest
from ai_toolkit.preprocessing.encoders import LabelEncoder, OneHotEncoder


class TestEncoders(unittest.TestCase):
    def test_label_encoder(self):
        le = LabelEncoder()
        y = ["cat", "dog", "cat", "bird"]
        enc = le.fit_transform(y)
        self.assertEqual(le.inverse_transform(enc), y)

    def test_onehot_encoder(self):
        ohe = OneHotEncoder()
        X = [["red"], ["blue"], ["red"]]
        res = ohe.fit_transform(X)
        self.assertEqual(res, [[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])


if __name__ == "__main__":
    unittest.main()
