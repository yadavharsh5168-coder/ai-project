from collections import Counter
from ai_toolkit.base import BaseEstimator, TransformerMixin
from ai_toolkit.nlp.tokenizer import WordTokenizer


class CountVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.tokenizer = WordTokenizer()

    def fit(self, docs, y=None):
        vocab = sorted({tok for doc in docs for tok in self.tokenizer.tokenize(doc)})
        self.vocabulary_ = {w: i for i, w in enumerate(vocab)}
        return self

    def transform(self, docs):
        rows = []
        for doc in docs:
            vec = [0.0] * len(self.vocabulary_)
            counts = Counter(self.tokenizer.tokenize(doc))
            for w, c in counts.items():
                if w in self.vocabulary_:
                    vec[self.vocabulary_[w]] = float(c)
            rows.append(vec)
        return rows


import math


class TfidfVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.tokenizer = WordTokenizer()

    def fit(self, docs, y=None):
        n_docs = len(docs)
        tokenized = [self.tokenizer.tokenize(d) for d in docs]
        vocab = sorted({tok for toks in tokenized for tok in toks})
        self.vocabulary_ = {w: i for i, w in enumerate(vocab)}
        self.idf_ = []
        for w in vocab:
            df = sum(1 for toks in tokenized if w in toks)
            self.idf_.append(math.log((1 + n_docs) / (1 + df)) + 1.0)
        return self

    def transform(self, docs):
        rows = []
        for doc in docs:
            toks = self.tokenizer.tokenize(doc)
            counts = Counter(toks)
            total = len(toks) or 1
            vec = [0.0] * len(self.vocabulary_)
            for w, c in counts.items():
                if w in self.vocabulary_:
                    idx = self.vocabulary_[w]
                    vec[idx] = (c / total) * self.idf_[idx]
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            rows.append([v / norm for v in vec])
        return rows
