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
