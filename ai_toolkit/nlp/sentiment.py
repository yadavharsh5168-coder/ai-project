from ai_toolkit.nlp.tokenizer import WordTokenizer

POSITIVE_WORDS = {
    "good", "great", "excellent", "amazing", "awesome", "love", "happy",
    "fantastic", "wonderful", "fast", "clean", "helpful", "best", "nice",
}

NEGATIVE_WORDS = {
    "bad", "terrible", "awful", "hate", "sad", "horrible", "slow",
    "broken", "worst", "poor", "ugly", "buggy", "annoying", "fail",
}


class SentimentAnalyzer:
    def __init__(self):
        self.tokenizer = WordTokenizer()

    def score(self, text):
        tokens = self.tokenizer.tokenize(text)
        if not tokens:
            return 0.0
        pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
        neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)
        return (pos - neg) / len(tokens)

    def predict(self, text):
        s = self.score(text)
        if s > 0:
            return "positive"
        if s < 0:
            return "negative"
        return "neutral"
