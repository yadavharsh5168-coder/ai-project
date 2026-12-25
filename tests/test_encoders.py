import unittest
from ai_toolkit.preprocessing.encoders import LabelEncoder


class TestEncoders(unittest.TestCase):
    def test_label_encoder(self):
        le = LabelEncoder()
        y = ["cat", "dog", "cat", "bird"]
        enc = le.fit_transform(y)
        self.assertEqual(le.inverse_transform(enc), y)


if __name__ == "__main__":
    unittest.main()
