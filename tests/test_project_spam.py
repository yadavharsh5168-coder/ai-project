import unittest
from projects.spam_classifier.train import train_and_predict


class TestSpamProject(unittest.TestCase):
    def test_spam_predictions(self):
        preds = train_and_predict(["free cash prize", "project report review"])
        self.assertEqual(preds, [1, 0])
