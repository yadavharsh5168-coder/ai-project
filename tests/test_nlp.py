import unittest
from ai_toolkit.nlp.tokenizer import WordTokenizer, generate_ngrams


class TestNLP(unittest.TestCase):
    def test_tokenizer_and_ngrams(self):
        tok = WordTokenizer()
        tokens = tok.tokenize("Hello, AI World!")
        self.assertEqual(tokens, ["hello", "ai", "world"])
        self.assertEqual(generate_ngrams(tokens, 2), [("hello", "ai"), ("ai", "world")])


if __name__ == "__main__":
    unittest.main()
