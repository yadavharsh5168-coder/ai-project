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


from ai_toolkit.nlp.vectorizer import CountVectorizer


class TestVectorizer(unittest.TestCase):
    def test_count_vectorizer(self):
        cv = CountVectorizer()
        mat = cv.fit_transform(["ai is fun", "ai is fast"])
        self.assertEqual(len(mat), 2)
        self.assertEqual(len(mat[0]), 4)


from ai_toolkit.nlp.vectorizer import TfidfVectorizer


class TestTfidf(unittest.TestCase):
    def test_tfidf(self):
        tv = TfidfVectorizer()
        mat = tv.fit_transform(["machine learning", "deep learning"])
        self.assertAlmostEqual(sum(x * x for x in mat[0]), 1.0)
