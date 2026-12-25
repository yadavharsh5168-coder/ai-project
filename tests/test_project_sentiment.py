import unittest
from projects.sentiment_dashboard.analyze import summarize_reviews


class TestSentimentProject(unittest.TestCase):
    def test_summary(self):
        res = summarize_reviews(["Awesome and fast", "Worst experience"])
        self.assertEqual(res["positive"], 1)
        self.assertEqual(res["negative"], 1)
