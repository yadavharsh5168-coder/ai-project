import unittest
from projects.faq_chatbot.bot import FAQBot


class TestFAQBot(unittest.TestCase):
    def test_faq_retrieval(self):
        bot = FAQBot()
        ans = bot.ask("How do I run unit tests?")
        self.assertIn("unittest", ans)
